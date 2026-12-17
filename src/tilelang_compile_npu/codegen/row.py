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
from .vf import VFPressure, VFRegisterTrace

LANES = 64  # A 256-byte FP32 SIMD register.
MAX_WIDTH = 4096
MAX_UNROLL = 4
OFFLINE_WIDE_UB_BYTES = 128 * 1024
REDUCTIONS = {
    "sum": ("0.0", "vadd", "vcadd"),
    "max": ('float("-inf")', "vmax", "vcmax"),
    "min": ('float("inf")', "vmin", "vcmin"),
}


@dataclass(frozen=True)
class RowBuffer:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype


@dataclass(frozen=True)
class RowTile:
    buffer: RowBuffer
    name: str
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
        self.trace = VFRegisterTrace()
        self.ops = TileLangOpsHandler(
            emit=self.emit, load=self.load, store=self.store, record=self.trace.record
        )
        super().__init__(self.ops)

    def emit(self, expression):
        name = f"value{self.kernel.next_register}"
        self.kernel.next_register += 1
        self.lines.writeline(f"{name} = {expression}")
        return name

    def load(self, name, index):
        read = self.kernel.access(name, index, self.elements)
        # The tile determines the load form, even when one argument supplies
        # both a row vector and a broadcast scalar in this phase.
        if read not in self.loaded:
            vector = read.elements != 1
            index = "offset" if vector else "0"
            self.loaded[read] = self.ops.load_vector(
                f"{read.name}[{index}]",
                read.buffer.dtype,
                fp32_dist=None if vector else "BRC_B32",
                broadcast=not vector,
            )
        return self.loaded[read]

    def store(self, name, index, value, mode=None):
        if mode is not None:
            raise NotImplementedError("TileLang row maps require direct stores")
        self.result = self.kernel.access(name, index, self.elements, output=True)
        value = self.ops.to_storage(value, self.result.buffer.dtype)
        self.lines.writeline(
            self.ops.render_vector_store(f"{self.result.name}[offset]", value)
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
        self.trace.record(valid, (value,))
        self.lines.writeline(
            f"accumulator = T.simd.{combine}(accumulator, {valid}, full_mask)"
        )

    def freeze(self, wait_for, last_use):
        return RowPhasePlan(
            inputs=tuple(self.loaded),
            output=self.result,
            elements=self.elements,
            reduction_kind=self.reduction_kind,
            body=self.lines.getvalue(),
            wait_for=wait_for,
            last_use=last_use,
            pressure=self.trace.pressure(),
            rounding=tuple(self.trace.rounding),
            force_serial=self.kernel.force_serial,
        )


@dataclass(frozen=True)
class RowPhasePlan:
    inputs: tuple[RowTile, ...]
    output: RowTile
    elements: int
    reduction_kind: str | None
    body: str = field(repr=False)
    wait_for: tuple[int, ...]  # Producer VF scopes that must have completed.
    last_use: int  # Inclusive. The GM writeback follows the final VF scope.
    pressure: VFPressure
    rounding: tuple[tuple[str, torch.dtype], ...]
    force_serial: bool = False

    @property
    def domain(self) -> str:
        if self.reduction_kind:
            return "reduction"
        if self.elements == 1:
            return "scalar"
        if any(tile.elements == 1 for tile in self.inputs):
            return "broadcast"
        return "pointwise"

    @property
    def chunks(self) -> int:
        return (self.elements + LANES - 1) // LANES

    @property
    def tail_elements(self) -> int:
        """Valid lanes in the final chunk, including a full last register."""
        return self.elements - (self.chunks - 1) * LANES

    @property
    def unroll(self) -> bool:
        # Long unrolled VFs can overflow the compiler's spill stack even
        # when all the explicit row allocations fit in UB.
        limit = 1 if self.force_serial else MAX_UNROLL
        return self.chunks <= limit and self.pressure.allows_unroll(
            self.chunks, reduction=self.reduction_kind is not None
        )

    def render(self, source):
        with source.indent():
            if self.reduction_kind:
                identity, _, _ = REDUCTIONS[self.reduction_kind]
                source.writeline("full_mask = T.simd.pset(32)")
                source.writeline(
                    f'identity = T.simd.vdup({identity}, "float32", full_mask)'
                )
                source.writeline('accumulator = T.simd.alloc_var("float32")')
                source.writeline("accumulator = identity")
            loop = "unroll" if self.unroll else "serial"
            source.writeline(f"for chunk in T.{loop}({self.chunks}):")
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
                source.writeline(f"T.simd.vsts({self.output.name}[0], total, out_mask)")


def generate_node_schedule(phases: list[RowPhase], outputs) -> tuple[RowPhasePlan, ...]:
    """Keep the original VF order, including reduction finishes and precision casts."""
    # A phase defines its tile at the end of its VF scope. A visible result
    # remains live through the final copy even when also read by a later VF.
    producers = {phase.result: i for i, phase in enumerate(phases)}
    last_use = [
        len(phases) if phase.result.buffer.name in outputs else i
        for i, phase in enumerate(phases)
    ]
    dependencies = []
    for i, phase in enumerate(phases):
        wait_for = tuple(producers[t] for t in phase.loaded if t in producers)
        for producer in wait_for:
            if producer >= i:
                raise NotImplementedError(
                    "TileLang row kernel requires ordered producers"
                )
            last_use[producer] = max(last_use[producer], i)
        dependencies.append(wait_for)
    return tuple(
        phase.freeze(dependencies[i], last_use[i]) for i, phase in enumerate(phases)
    )


@dataclass(frozen=True)
class RowPlan:
    rows: int
    width: int
    blocks: int
    rounds: int
    inputs: tuple[str, ...]
    local_values: frozenset[str]
    input_tiles: tuple[RowTile, ...]
    phases: tuple[RowPhasePlan, ...]
    ub: UBUsage

    @property
    def output_tiles(self) -> tuple[RowTile, ...]:
        return tuple(p.output for p in self.phases if p.last_use == len(self.phases))

    @property
    def outputs(self) -> tuple[str, ...]:
        return tuple(tile.buffer.name for tile in self.output_tiles)

    def has_shared_row_input(self) -> bool:
        """Check two siblings for a common vector load, excluding scalars."""
        if len(self.phases) != 2:
            return False
        left, right = self.phases
        shared = set(left.inputs).intersection(right.inputs)
        return any(
            tile in shared and tile.elements == self.width for tile in self.input_tiles
        )


class TileLangRowKernel:
    """One block at a time owns a row and all intermediate buffers for that row."""

    def __init__(
        self,
        nodes,
        *,
        max_blocks,
        eliminated_buffers=(),
        ub_capacity_bytes=None,
        force_serial=False,
    ):
        self.nodes = nodes
        self.max_blocks = max_blocks
        self.ub_capacity_bytes = ub_capacity_bytes
        self.force_serial = force_serial
        self._plan: RowPlan | None = None
        self.private = set(eliminated_buffers)
        self.removed_buffers = set()
        self.args = KernelArgs()
        self.buffers: dict[str, RowBuffer] = {}
        self.inputs = {}
        self.outputs = {}
        self.input_tiles: dict[tuple[RowBuffer, RowSlice, int], RowTile] = {}
        self.produced: dict[str, RowTile] = {}
        self.allocations = []
        self.phases: tuple[RowPhasePlan, ...] = ()
        self.call_args = []
        self.next_register = 0

    def access(self, name, index, elements, *, output=False):
        graph = V.graph
        if graph.graph_input_storage_offsets.get(name, 0) != 0:
            raise NotImplementedError(
                "TileLang row kernels require zero storage offset"
            )
        buffer = self.buffers.get(name)
        if buffer is None:
            ir_buffer = graph.get_buffer(name)
            buffer = self.buffers[name] = RowBuffer(
                name, static_shape(ir_buffer, dtypes=SIMD_DTYPES), ir_buffer.get_dtype()
            )
        numel = prod(buffer.shape)
        row_slice = plan_row_slice(graph.sizevars, index, self.rows, elements, numel)
        if row_slice is None:
            raise NotImplementedError(
                "TileLang row kernel requires same-row dense accesses"
            )
        size = elements if row_slice.stride else 1
        key = (buffer, row_slice, size)
        if output:
            if (
                name not in self.producer_names
                or name in self.produced
                or size != elements
                or numel != self.rows * elements
                or row_slice.start != self.row * elements
            ):
                raise NotImplementedError(
                    "TileLang row kernel requires dense nonoverlapping stores"
                )
        elif name in self.producer_names:
            # A group-local value exists only at the slice its producer wrote.
            # A different read cannot be satisfied by a new GM copy.
            written = self.produced.get(name)
            if written is None:
                raise NotImplementedError(
                    "TileLang row kernel requires ordered producers"
                )
            if (written.row_slice, written.elements) != (row_slice, size):
                raise NotImplementedError(
                    "TileLang row read must match the producer tile"
                )
            return written
        elif key in self.input_tiles:
            return self.input_tiles[key]

        tile = RowTile(buffer, f"tile{len(self.allocations)}", size, row_slice)
        self.allocations.append(
            UBAllocation(tile.name, tile.allocation_size, buffer.dtype)
        )
        if output:
            self.produced[name] = tile
            if name in self.private:
                self.removed_buffers.add(name)
            else:
                self.outputs[name] = self.args.output(name)
        else:
            self.input_tiles[key] = tile
            if name not in self.inputs:
                self.inputs[name] = self.args.input(name)
        return tile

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
                local_values=frozenset(self.removed_buffers),
                input_tiles=tuple(self.input_tiles.values()),
                phases=self.phases,
                ub=UBUsage(tuple(self.allocations)),
            )
        capacity = self.ub_capacity_bytes
        # Keep the established short-row path unchanged for offline codegen.
        # A reported capacity already accounts for the device reservations.
        if capacity is None and self._plan.width > 256:
            capacity = OFFLINE_WIDE_UB_BYTES
        self._plan.ub.check(capacity)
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

        phases = []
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
            if phase.result is None or phase.result.buffer.name != node.node.get_name():
                raise NotImplementedError(
                    "TileLang row kernel requires a direct result"
                )
            phases.append(phase)
        self.phases = generate_node_schedule(phases, self.outputs)

    def has_shared_row_input(self):
        return self.plan().has_shared_row_input()

    def codegen(self):
        plan = self.plan()
        buffers = self.buffers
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
                        self._render_row(source, plan)
        return source.getvalue()

    def _render_row(self, source, plan):
        for read in plan.input_tiles:
            param = self.inputs[read.buffer.name]
            source.writeline(
                f"T.copy({param}_flat[{read.start}:{read.start} + {read.elements}], "
                f"{read.name}[:{read.elements}])"
            )
        for phase in plan.phases:
            source.writeline("with T.SimdVF():")
            phase.render(source)
        for write in plan.output_tiles:
            param = self.outputs[write.buffer.name]
            source.writeline(
                f"T.copy({write.name}[:{write.elements}], "
                f"{param}_flat[{write.start}:{write.start} + {write.elements}])"
            )
