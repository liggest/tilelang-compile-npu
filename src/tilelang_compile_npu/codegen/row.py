"""Replay pointwise and reduction LoopBodies in order on a single UB row."""

from dataclasses import dataclass, field
from math import prod

import sympy
import torch
from torch._inductor import ir
from torch._inductor.codegen.common import KernelArgs
from torch._inductor.ops_handler import WrapperHandler
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.utils import IndentedBuffer
from torch._inductor.virtualized import V

from .indexing import (
    COLUMN,
    ROW,
    SIMD_DTYPES,
    TILE_DTYPES,
    RowSlice,
    flat_view,
    loop_indices,
    plan_row_slice,
    static_shape,
)
from .ops import TileLangOpsHandler
from .resources import UBAllocation, UBUsage

LANES = 64  # A 256-byte FP32 SIMD register.
MAX_WIDTH = 4 * LANES
REDUCTIONS = {
    "sum": ("0.0", "vadd", "vcadd"),
    "max": ('float("-inf")', "vmax", "vcmax"),
    "min": ('float("inf")', "vmin", "vcmin"),
}


@dataclass(frozen=True)
class RowBuffer:
    tile: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    elements: int
    row_slice: RowSlice

    @property
    def allocation_size(self):
        return ((self.elements + LANES - 1) // LANES) * LANES

    @property
    def start(self):
        return self.row_slice.render_start()


class RowPhase(WrapperHandler):
    """Add reduction protocol to the shared arithmetic handler for one LoopBody."""

    def __init__(self, kernel, elements, reduction_kind=None):
        self.kernel = kernel
        self.elements = elements
        self.reduction_kind = reduction_kind
        self.lines = IndentedBuffer()
        self.loaded = {}
        self.result = None
        self.ops = TileLangOpsHandler(emit=self.emit, load=self.load, store=self.store)
        super().__init__(self.ops)

    def emit(self, expression):
        name = f"value{self.kernel.next_register}"
        self.kernel.next_register += 1
        self.lines.writeline(f"{name} = {expression}")
        return name

    def load(self, name, index):
        buffer = self.kernel.access(name, index, self.elements)
        if name not in self.loaded:
            vector = buffer.elements != 1
            index = "offset" if vector else "0"
            register = self.ops.load_vector(
                f"{buffer.tile}[{index}]",
                buffer.dtype,
                fp32_dist=None if vector else "BRC_B32",
                broadcast=not vector,
            )
            self.loaded[name] = register
        return self.loaded[name]

    def store(self, name, index, value, mode=None):
        if mode is not None:
            raise NotImplementedError("TileLang row maps require direct stores")
        buffer = self.kernel.access(name, index, self.elements, output=True)
        value = self.ops.to_storage(value, buffer.dtype)
        self.lines.writeline(
            self.ops.render_vector_store(f"{buffer.tile}[offset]", value)
        )

    def reduction(self, dtype, src_dtype, reduction_type, value):
        if (
            dtype != torch.float32
            or src_dtype != torch.float32
            or reduction_type != self.reduction_kind
        ):
            raise NotImplementedError(
                "TileLang row reduction requires an FP32 sum, max or min"
            )
        return self.ops.as_fp32(value)

    def store_reduction(self, name, index, value):
        self.result = self.kernel.access(name, index, 1, output=True)
        _, combine, _ = REDUCTIONS[self.reduction_kind]
        valid = self.emit(f"T.simd.vsel({value}, identity, mask)")
        self.lines.writeline(
            f"accumulator = T.simd.{combine}(accumulator, {valid}, full_mask)"
        )

    def freeze(self, output):
        return RowPhasePlan(
            tuple(self.loaded),
            output,
            self.elements,
            self.reduction_kind,
            self.lines.getvalue(),
        )


@dataclass(frozen=True)
class RowPhasePlan:
    inputs: tuple[str, ...]
    output: str
    elements: int
    reduction_kind: str | None
    body: str = field(repr=False)

    def render(self, source, buffers):
        with source.indent():
            if self.reduction_kind:
                identity, _, _ = REDUCTIONS[self.reduction_kind]
                source.writeline("full_mask = T.simd.pset(32)")
                source.writeline(
                    f'identity = T.simd.vdup({identity}, "float32", full_mask)'
                )
                source.writeline('accumulator = T.simd.alloc_var("float32")')
                source.writeline("accumulator = identity")
            chunks = (self.elements + LANES - 1) // LANES
            source.writeline(f"for chunk in T.unroll({chunks}):")
            with source.indent():
                source.writeline(f"offset = chunk * {LANES}")
                source.writeline(
                    f"mask = T.simd.update_mask(T.min({LANES}, {self.elements} - offset), 32)"
                )
                source.splice(self.body)
            if self.reduction_kind:
                _, _, finish = REDUCTIONS[self.reduction_kind]
                source.writeline(f"total = T.simd.{finish}(accumulator, full_mask)")
                source.writeline("out_mask = T.simd.update_mask(1, 32)")
                tile = buffers[self.output].tile
                source.writeline(f"T.simd.vsts({tile}[0], total, out_mask)")


@dataclass(frozen=True)
class RowPlan:
    rows: int
    width: int
    blocks: int
    rounds: int
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    local_values: frozenset[str]
    buffers: tuple[tuple[str, RowBuffer], ...]
    phases: tuple[RowPhasePlan, ...]
    ub: UBUsage

    def has_shared_row_input(self) -> bool:
        """Check two siblings for a common vector load, excluding scalars."""
        if len(self.phases) != 2:
            return False
        left, right = self.phases
        shared = set(self.inputs).intersection(left.inputs, right.inputs)
        # access() already proved that repeated uses select the same row slice.
        return any(
            name in shared and buffer.elements == self.width
            for name, buffer in self.buffers
        )


class TileLangRowKernel:
    """One block at a time owns a row and all intermediate buffers for that row."""

    def __init__(
        self, nodes, *, max_blocks, eliminated_buffers=(), ub_capacity_bytes=None
    ):
        self.nodes = nodes
        self.max_blocks = max_blocks
        self.ub_capacity_bytes = ub_capacity_bytes
        self._plan: RowPlan | None = None
        self.private = set(eliminated_buffers)
        self.removed_buffers = set()
        self.args = KernelArgs()
        self.buffers = {}
        self.inputs = {}
        self.outputs = {}
        self.produced = set()
        self.phases = []
        self.call_args = []
        self.next_register = 0

    def access(self, name, index, elements, *, output=False):
        graph = V.graph
        if graph.graph_input_storage_offsets.get(name, 0) != 0:
            raise NotImplementedError(
                "TileLang row kernels require zero storage offset"
            )
        buffer = self.buffers.get(name)
        ir_buffer = graph.get_buffer(name)
        shape = buffer.shape if buffer else static_shape(ir_buffer, dtypes=SIMD_DTYPES)
        numel = prod(shape)
        row_slice = plan_row_slice(graph.sizevars, index, self.rows, elements, numel)
        if row_slice is None:
            raise NotImplementedError(
                "TileLang row kernel requires same-row dense accesses"
            )
        size = elements if row_slice.stride else 1
        if output and (
            size != elements
            or numel != self.rows * elements
            or row_slice.start != self.row * elements
        ):
            raise NotImplementedError(
                "TileLang row kernel requires dense nonoverlapping stores"
            )
        if buffer is None:
            buffer = self.buffers[name] = RowBuffer(
                f"tile{len(self.buffers)}",
                shape,
                ir_buffer.get_dtype(),
                size,
                row_slice,
            )
        elif (buffer.elements, buffer.row_slice) != (size, row_slice):
            raise NotImplementedError(
                "TileLang row kernel requires the same tile per buffer"
            )
        if output:
            self.produced.add(name)
            if name in self.private:
                self.removed_buffers.add(name)
            else:
                self.outputs[name] = self.args.output(name)
        elif name not in self.produced:
            if name in self.producer_names:
                raise NotImplementedError(
                    "TileLang row kernel requires ordered producers"
                )
            self.inputs[name] = self.args.input(name)
        return buffer

    def replay(self):
        self.plan()

    def plan(self) -> RowPlan:
        if self._plan is None:
            self._replay()
            blocks = min(self.rows, self.max_blocks)
            self._plan = RowPlan(
                rows=self.rows,
                width=self.width,
                blocks=blocks,
                rounds=(self.rows + blocks - 1) // blocks,
                inputs=tuple(self.inputs),
                outputs=tuple(self.outputs),
                local_values=frozenset(self.removed_buffers),
                buffers=tuple(self.buffers.items()),
                phases=tuple(self.phases),
                ub=UBUsage(
                    tuple(
                        UBAllocation(buffer.tile, buffer.allocation_size, buffer.dtype)
                        for buffer in self.buffers.values()
                    )
                ),
            )
        self._plan.ub.check(self.ub_capacity_bytes)
        return self._plan

    def _replay(self):
        if not V.graph.is_inference:
            raise NotImplementedError("TileLang supports inference graphs only")
        if any(
            not isinstance(node, SchedulerNode)
            or not isinstance(node.node, ir.ComputedBuffer)
            or node.has_side_effects()
            or node.has_aliasing_or_mutation()
            or node._body.subblocks
            or node._body.indirect_var_ranges
            for node in self.nodes
        ):
            raise NotImplementedError(
                "TileLang row kernels require direct functional LoopBodies"
            )

        first_reduction = next(node for node in self.nodes if node.is_reduction())
        spatial, reduction = first_reduction.get_ranges()
        if len(reduction) != 1:
            raise NotImplementedError("TileLang row kernel requires one reduction axis")
        rows, width = prod(spatial), reduction[0]
        if (
            not isinstance(rows, (int, sympy.Integer))
            or not isinstance(width, (int, sympy.Integer))
            or rows < 1
            or not 2 <= width <= MAX_WIDTH
        ):
            raise NotImplementedError(
                f"TileLang row reduction requires static rows and width 2..{MAX_WIDTH}"
            )
        self.rows, self.width = int(rows), int(width)
        self.row = ROW if rows > 1 else 0
        self.col = COLUMN
        self.producer_names = {node.node.get_name() for node in self.nodes}

        for node in self.nodes:
            sizes, reduction = node.get_ranges()
            if reduction:
                kind = node.node.data.reduction_type
                if (
                    kind not in REDUCTIONS
                    or tuple(reduction) != (self.width,)
                    or prod(sizes) != rows
                ):
                    raise NotImplementedError(
                        "TileLang requires an independent sum, max or min by row"
                    )
                phase = RowPhase(self, self.width, kind)
                indices, reduce_indices = loop_indices(sizes, self.row), [self.col]
            else:
                elements = prod(sizes)
                if elements == rows:
                    phase = RowPhase(self, 1)
                    indices = loop_indices(sizes, self.row)
                elif elements == rows * width:
                    phase = RowPhase(self, self.width)
                    indices = loop_indices(sizes, self.row * self.width + self.col)
                else:
                    raise NotImplementedError(
                        "TileLang row kernel requires a row or elementwise map"
                    )
                reduce_indices = []
            with V.set_ops_handler(phase):
                node._body(indices, reduce_indices)
            if reduction and phase.result is None:
                raise NotImplementedError(
                    "TileLang row kernel requires a direct reduction result"
                )
            self.phases.append(phase.freeze(node.node.get_name()))

    def has_shared_row_input(self):
        return self.plan().has_shared_row_input()

    def codegen(self):
        plan = self.plan()
        buffers = dict(plan.buffers)
        argdefs, self.call_args, _, _ = self.args.python_argdefs()
        parameters = ", ".join(
            f'{arg.name}: T.Tensor({buffers[name].shape}, "{SIMD_DTYPES[buffers[name].dtype]}")'
            for arg, name in zip(argdefs, self.call_args, strict=True)
        )
        source = IndentedBuffer()
        source.writeline("import tilelang.ascend.language as T")
        source.writeline("")
        source.writeline("@T.prim_func")
        source.writeline(f"def main({parameters}):")
        with source.indent():
            for arg, name in zip(argdefs, self.call_args, strict=True):
                buffer = buffers[name]
                source.writeline(flat_view(arg.name, prod(buffer.shape), buffer.dtype))
            source.writeline(f"with T.Kernel({plan.blocks}) as bx:")
            with source.indent():
                for tile in plan.ub.allocations:
                    source.writeline(
                        f"{tile.name} = T.alloc_shared(({tile.elements},), "
                        f'"{TILE_DTYPES[tile.dtype]}")'
                    )
                source.writeline(f"for iteration in T.serial({plan.rounds}):")
                with source.indent():
                    source.writeline(f"row = iteration * {plan.blocks} + bx")
                    source.writeline(f"if row < {plan.rows}:")
                    with source.indent():
                        self._render_row(source, plan, buffers)
        return source.getvalue()

    def _render_row(self, source, plan, buffers):
        for name in plan.inputs:
            param = self.inputs[name]
            buffer = buffers[name]
            source.writeline(
                f"T.copy({param}_flat[{buffer.start}:{buffer.start} + {buffer.elements}], "
                f"{buffer.tile}[:{buffer.elements}])"
            )
        for phase in plan.phases:
            source.writeline("with T.SimdVF():")
            phase.render(source, buffers)
        for name in plan.outputs:
            param = self.outputs[name]
            buffer = buffers[name]
            source.writeline(
                f"T.copy({buffer.tile}[:{buffer.elements}], "
                f"{param}_flat[{buffer.start}:{buffer.start} + {buffer.elements}])"
            )
