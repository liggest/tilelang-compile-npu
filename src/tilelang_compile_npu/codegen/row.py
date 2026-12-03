"""Replay pointwise and reduction LoopBodies in order on a single UB row."""

from dataclasses import dataclass
from math import prod

import sympy
import torch
from torch._inductor import ir
from torch._inductor.codegen.common import KernelArgs
from torch._inductor.ops_handler import WrapperHandler
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.utils import IndentedBuffer
from torch._inductor.virtualized import V

from .indexing import FLOAT_DTYPES, loop_indices, static_shape
from .ops import PackedVector, TileLangOpsHandler

LANES = 64  # A 256-byte FP32 SIMD register.
MAX_WIDTH = 4 * LANES
REDUCTIONS = {
    "sum": ("0.0", "vadd", "vcadd"),
    "max": ('float("-inf")', "vmax", "vcmax"),
}


@dataclass(frozen=True)
class RowBuffer:
    tile: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    elements: int
    row_stride: int

    @property
    def allocation_size(self):
        return ((self.elements + LANES - 1) // LANES) * LANES

    @property
    def start(self):
        if self.row_stride == 0:
            return "0"
        return "row" if self.row_stride == 1 else f"row * {self.row_stride}"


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
            low_precision = buffer.dtype != torch.float32
            if low_precision:
                dist = ', "UNPK_B16"'
            else:
                dist = "" if vector else ', "BRC_B32"'
            register = self.emit(f"T.simd.vld({buffer.tile}[{index}]{dist})")
            if low_precision:
                register = PackedVector(register, buffer.dtype)
                if not vector:
                    wide = self.ops.as_fp32(register)
                    register = self.emit(f"T.simd.vdupv({wide}, mask)")
            self.loaded[name] = register
        return self.loaded[name]

    def store(self, name, index, value, mode=None):
        if mode is not None:
            raise NotImplementedError("TileLang row maps require direct stores")
        buffer = self.kernel.access(name, index, self.elements, output=True)
        value = self.ops.to_storage(value, buffer.dtype)
        dist = ""
        if isinstance(value, PackedVector):
            value, dist = value.name, ', "PK_B32"'
        self.lines.writeline(f"T.simd.vsts({buffer.tile}[offset], {value}, mask{dist})")

    def reduction(self, dtype, src_dtype, reduction_type, value):
        if (
            dtype != torch.float32
            or src_dtype != torch.float32
            or reduction_type != self.reduction_kind
        ):
            raise NotImplementedError(
                "TileLang row reduction requires an FP32 sum or max"
            )
        return self.ops.as_fp32(value)

    def store_reduction(self, name, index, value):
        self.result = self.kernel.access(name, index, 1, output=True)
        _, combine, _ = REDUCTIONS[self.reduction_kind]
        valid = self.emit(f"T.simd.vsel({value}, identity, mask)")
        self.lines.writeline(
            f"accumulator = T.simd.{combine}(accumulator, {valid}, full_mask)"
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
            chunks = (self.elements + LANES - 1) // LANES
            source.writeline(f"for chunk in T.unroll({chunks}):")
            with source.indent():
                source.writeline(f"offset = chunk * {LANES}")
                source.writeline(
                    f"mask = T.simd.update_mask(T.min({LANES}, {self.elements} - offset), 32)"
                )
                source.splice(self.lines)
            if self.reduction_kind:
                _, _, finish = REDUCTIONS[self.reduction_kind]
                source.writeline(f"total = T.simd.{finish}(accumulator, full_mask)")
                source.writeline("out_mask = T.simd.update_mask(1, 32)")
                source.writeline(f"T.simd.vsts({self.result.tile}[0], total, out_mask)")


class TileLangRowKernel:
    """One block at a time owns a row and all intermediate buffers for that row."""

    def __init__(self, nodes, *, max_blocks, eliminated_buffers=()):
        self.nodes = nodes
        self.max_blocks = max_blocks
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
        if name not in self.buffers:
            ir_buffer = graph.get_buffer(name)
            shape = static_shape(ir_buffer)
            size, row_stride = self._row_slice(shape)
            self.buffers[name] = RowBuffer(
                f"tile{len(self.buffers)}",
                shape,
                ir_buffer.get_dtype(),
                size,
                row_stride,
            )
        buffer = self.buffers[name]
        size = buffer.elements
        expected = self.row * buffer.row_stride + (self.col if size != 1 else 0)
        if (size != 1 and size != elements) or (
            output and (size != elements or buffer.row_stride == 0)
        ):
            raise NotImplementedError(
                "TileLang row kernel requires same-row dense accesses"
            )
        ranges = {self.col: self.width}
        if self.rows > 1:
            ranges[self.row] = self.rows
        difference = sympy.expand(index - expected)
        if graph.sizevars.simplify_with_ranges(difference, ranges) != 0:
            raise NotImplementedError(
                "TileLang row kernel requires same-row dense accesses"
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

    def _row_slice(self, shape):
        if shape == (self.rows, self.width):
            return self.width, self.width
        if shape in ((self.rows,), (self.rows, 1)) or (self.rows == 1 and shape == ()):
            return 1, 1
        if shape == (self.width,):
            return self.width, 0
        if prod(shape) == 1:
            return 1, 0
        raise NotImplementedError(
            "TileLang row kernel requires a dense rank-2 input or broadcast"
        )

    def replay(self):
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
        if len(spatial) > 1 or len(reduction) != 1:
            raise NotImplementedError(
                "TileLang row kernel requires a single row and column axis"
            )
        rows, width = prod(spatial), reduction[0]
        if (
            not isinstance(rows, (int, sympy.Integer))
            or not isinstance(width, (int, sympy.Integer))
            or rows < 1
            or not 2 <= width <= MAX_WIDTH
        ):
            raise NotImplementedError(
                f"TileLang sum requires static rows and width 2..{MAX_WIDTH}"
            )
        self.rows, self.width = int(rows), int(width)
        self.row = (
            sympy.Symbol("row", integer=True, nonnegative=True) if rows > 1 else 0
        )
        self.col = sympy.Symbol("col", integer=True, nonnegative=True)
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
                        "TileLang requires an independent sum or max by row"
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
            self.phases.append(phase)

    def codegen(self):
        self.replay()
        argdefs, self.call_args, _, _ = self.args.python_argdefs()
        parameters = ", ".join(
            f'{arg.name}: T.Tensor({self.buffers[name].shape}, "{FLOAT_DTYPES[self.buffers[name].dtype]}")'
            for arg, name in zip(argdefs, self.call_args, strict=True)
        )
        blocks = min(self.rows, self.max_blocks)
        rounds = (self.rows + blocks - 1) // blocks
        source = IndentedBuffer()
        source.writeline("import tilelang.ascend.language as T")
        source.writeline("")
        source.writeline("@T.prim_func")
        source.writeline(f"def main({parameters}):")
        with source.indent():
            for arg, name in zip(argdefs, self.call_args, strict=True):
                source.writeline(
                    f"{arg.name}_flat = T.view({arg.name}, ({prod(self.buffers[name].shape)},))"
                )
            source.writeline(f"with T.Kernel({blocks}) as bx:")
            with source.indent():
                for buffer in self.buffers.values():
                    source.writeline(
                        f"{buffer.tile} = T.alloc_shared(({buffer.allocation_size},), "
                        f'"{FLOAT_DTYPES[buffer.dtype]}")'
                    )
                source.writeline(f"for iteration in T.serial({rounds}):")
                with source.indent():
                    source.writeline(f"row = iteration * {blocks} + bx")
                    source.writeline(f"if row < {self.rows}:")
                    with source.indent():
                        self._render_row(source)
        return source.getvalue()

    def _render_row(self, source):
        for name, param in self.inputs.items():
            buffer = self.buffers[name]
            source.writeline(
                f"T.copy({param}_flat[{buffer.start}:{buffer.start} + {buffer.elements}], "
                f"{buffer.tile}[:{buffer.elements}])"
            )
        for phase in self.phases:
            source.writeline("with T.SimdVF():")
            phase.render(source)
        for name, param in self.outputs.items():
            buffer = self.buffers[name]
            source.writeline(
                f"T.copy({buffer.tile}[:{buffer.elements}], "
                f"{param}_flat[{buffer.start}:{buffer.start} + {buffer.elements}])"
            )
