"""Static layouts and access patterns for native pointwise LoopBody replay."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

import sympy
import torch
from torch._inductor import ir
from torch._prims_common import check_contiguous_sizes_strides
from torch.utils._sympy.functions import FloorDiv, ModularIndexing
from torch.utils._sympy.printers import PythonPrinter
from torch.utils._sympy.value_ranges import ValueRanges, bound_sympy

FLOAT_DTYPES = {
    torch.float32: "float32",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
}
INTEGER_DTYPES = {torch.int32: "int32", torch.int64: "int64"}
ROW_DTYPES = {**FLOAT_DTYPES, torch.bool: "bool"}
SIMD_DTYPES = {**ROW_DTYPES, **INTEGER_DTYPES}
# PyTorch stores each boolean in one byte. SIMD operates on a uint8 view
# of that storage while the function signature keeps the original dtype.
TILE_DTYPES = {**FLOAT_DTYPES, **INTEGER_DTYPES, torch.bool: "uint8"}
SCALE_GROUP_SIZE = 32
ROW = sympy.Symbol("row", integer=True, nonnegative=True)
COLUMN = sympy.Symbol("column", integer=True, nonnegative=True)


@dataclass(frozen=True)
class RowSlice:
    """A statically bounded read of `start(row) + stride * column`."""

    start: sympy.Expr
    stride: int

    def render_start(self):
        return PythonPrinter().doprint(self.start)


@dataclass(frozen=True)
class Access:
    kind: str
    shape: tuple[int, ...]
    numel: int
    dtype: torch.dtype
    row_slice: RowSlice | None = None


def plan_row_slice(sizevars, index, rows, width, numel):
    """Separate a row-dependent origin from a constant in-row stride."""
    ranges = {ROW: rows, COLUMN: width}
    index = sympy.sympify(index).subs(
        {axis: 0 for axis, extent in ranges.items() if extent == 1}
    )
    expr = sizevars.simplify_with_ranges(sympy.expand(index), ranges)
    start = expr.subs(COLUMN, 0)
    stride = expr.subs(COLUMN, 1) - start if width > 1 else sympy.S.Zero
    if expr.free_symbols - {ROW, COLUMN} or not isinstance(stride, sympy.Integer):
        return None
    if stride not in (0, 1) or sympy.expand(expr - start - stride * COLUMN) != 0:
        return None
    origin = bound_sympy(start, {ROW: ValueRanges(0, rows - 1)})
    if origin.lower < 0 or origin.upper + stride * (width - 1) >= numel:
        return None
    return RowSlice(start, int(stride))


def _split_flat_index(index, linear_index, width):
    def divide(base, divisor):
        if base == linear_index and isinstance(divisor, sympy.Integer):
            if divisor % width == 0:
                return FloorDiv(ROW, divisor // width)
            if width % divisor == 0:
                return (width // divisor) * ROW + FloorDiv(COLUMN, divisor)
        return FloorDiv(base, divisor)

    def modulo(base, divisor, modulus):
        if (
            base == linear_index
            and isinstance(divisor, sympy.Integer)
            and isinstance(modulus, sympy.Integer)
            and 0 < divisor <= width
            and width % divisor == 0
        ):
            per_row = width // divisor
            if modulus % per_row == 0:
                # Each row lies entirely inside one modulus interval.
                return per_row * ModularIndexing(ROW, 1, modulus // per_row) + FloorDiv(
                    COLUMN, divisor
                )
        return ModularIndexing(divide(base, divisor), 1, modulus)

    index = index.replace(FloorDiv, divide)
    index = index.replace(ModularIndexing, modulo)
    return index.subs(linear_index, ROW * width + COLUMN)


def static_sizes(sizes) -> tuple[int, ...]:
    sizes = tuple(sizes)
    if not all(isinstance(s, (int, sympy.Integer)) and s >= 0 for s in sizes):
        raise NotImplementedError(
            f"TileLang requires static nonnegative sizes: {sizes}"
        )
    return tuple(int(s) for s in sizes)


def static_shape(buffer, *, dtypes=None) -> tuple[int, ...]:
    """Require a supported dtype, static contiguous strides, and zero offset.

    Torch's contiguous-stride check accepts its max(1, size) strides for empty
    dimensions and ignores the stride of singleton dimensions.
    """
    name = buffer.get_name()
    if dtypes is None:
        dtypes = FLOAT_DTYPES
    if buffer.get_dtype() not in dtypes:
        raise NotImplementedError(
            f"TileLang unsupported dtype: {name} {buffer.get_dtype()}"
        )
    shape = static_sizes(buffer.get_size())
    strides = tuple(buffer.get_stride())
    if len(strides) != len(shape) or not all(
        isinstance(stride, (int, sympy.Integer))
        and (stride > 0 or (size == 1 and stride == 0))
        for size, stride in zip(shape, strides, strict=True)
    ):
        raise NotImplementedError(
            f"TileLang requires static contiguous strides: {name} {strides}"
        )
    if not check_contiguous_sizes_strides(shape, strides):
        raise NotImplementedError(
            f"TileLang requires contiguous buffers: {name} {shape} {strides}"
        )
    if buffer.get_layout().offset != 0:
        raise NotImplementedError(f"TileLang requires zero offset: {name}")
    return shape


def dense_view(name, shape, dtype):
    # Callers have proved contiguous, zero-offset storage and equal element
    # counts. Bind the same pointer directly: TileLang 0.1.16 checks T.view's
    # bit count with an int32 literal, which overflows at 256 MiB.
    return f'T.Tensor({shape}, "{TILE_DTYPES[dtype]}", {name}.data)'


def flat_view(name, size, dtype):
    return f"{name}_flat = {dense_view(name, (size,), dtype)}"


def resolve_non_owning_access(graph, name, index):
    """Rebase an Inductor concat slice's relative address onto its allocation."""
    layout = graph.get_buffer(name).get_layout()
    if not isinstance(layout, ir.NonOwningLayout):
        return name, index
    view = layout.view
    if not isinstance(view, ir.ReinterpretView):
        raise NotImplementedError("TileLang requires a reinterpret view for aliases")
    # NonOwningLayout has the view's strides but does not include its offset
    # when building the producer or consumer's LoopBody address.
    base = view.get_name()
    offset = view.get_layout().offset
    if base == name or view.get_dtype() != graph.get_buffer(base).get_dtype():
        raise NotImplementedError("TileLang requires a same-dtype base for aliases")
    return base, index + offset


def loop_indices(sizes, linear_index) -> list[sympy.Expr]:
    """Unflatten an in-range linear index into the node's original loop ranges.

    An empty iteration domain has no valid index; zero placeholders let callers
    keep the same replay interface without constructing divisions by zero.
    """
    sizes = static_sizes(sizes)
    if 0 in sizes:
        return [sympy.S.Zero for _ in sizes]
    linear_index = sympy.sympify(linear_index)
    indices = []
    divisor = prod(sizes)
    for axis, size in enumerate(sizes):
        divisor //= size
        if size == 1:
            indices.append(sympy.S.Zero)
        elif axis == 0:
            indices.append(FloorDiv(linear_index, divisor))
        else:
            indices.append(ModularIndexing(linear_index, divisor, size))
    return indices


def plan_access(
    graph,
    name,
    index,
    linear_index,
    output_shape,
    *,
    dtypes=None,
    allow_flat_bias=False,
    masked=False,
) -> Access:
    """Recognize flat dense, broadcasts and contiguous reads within each tile row.

    The same dense check applies to stores. Classification uses the actual
    LoopBody expression, with the native simplifier joining flattened ranges.
    """
    # GraphLowering makes input pointer offsets relative to the Tensor and
    # keeps the original storage offset separately from its Buffer layout.
    if graph.graph_input_storage_offsets.get(name, 0) != 0:
        raise NotImplementedError(
            f"TileLang requires zero input storage offset: {name}"
        )
    buffer = graph.get_buffer(name)
    shape = static_shape(buffer, dtypes=dtypes)
    dtype = buffer.get_dtype()
    numel = prod(shape)
    output_shape = static_sizes(output_shape)
    linear_index = sympy.sympify(linear_index)
    index = sympy.sympify(index)
    if index.free_symbols - linear_index.free_symbols:
        raise NotImplementedError(f"TileLang unsupported index: {name}[{index}]")

    output_numel = prod(output_shape)
    ranges = {linear_index: output_numel}

    def simplify(expr):
        # Canonicalize ordinary SymPy modulo to the native LoopBody spelling.
        expr = expr.replace(
            sympy.Mod, lambda base, modulus: ModularIndexing(base, 1, modulus)
        )
        return graph.sizevars.simplify_with_ranges(expr, ranges)

    simplified = simplify(index)
    if numel == 1 and simplified == 0:
        return Access("scalar", shape, numel, dtype)
    if numel == output_numel and simplified == linear_index:
        return Access("dense", shape, numel, dtype)
    if output_numel and output_shape:
        width = output_shape[-1]
        # Flattening a pointwise result can preserve an inlined bias load
        # even though the output no longer exposes its original row width.
        if (
            len(shape) == 1
            and numel > 0
            and (
                numel == width
                or (allow_flat_bias and len(output_shape) == 1 and width % numel == 0)
            )
            and simplified == simplify(ModularIndexing(linear_index, 1, numel))
        ):
            return Access("bias", shape, numel, dtype)
        row = FloorDiv(linear_index, width)
        if numel == output_numel // width and simplified == simplify(row):
            return Access("row_scalar", shape, numel, dtype)
        if width % SCALE_GROUP_SIZE == 0:
            groups = width // SCALE_GROUP_SIZE
            column = ModularIndexing(linear_index, 1, width)
            group = FloorDiv(column, SCALE_GROUP_SIZE)
            flat_group = FloorDiv(linear_index, SCALE_GROUP_SIZE)
            # Repeat-interleave may retain separate row and column terms.
            if numel * SCALE_GROUP_SIZE == output_numel and simplified in (
                simplify(flat_group),
                simplify(groups * row + group),
            ):
                return Access("group_scale", shape, numel, dtype)
            if (
                len(output_shape) == 2
                and output_shape[0] % SCALE_GROUP_SIZE == 0
                and shape == (output_shape[0] // SCALE_GROUP_SIZE, groups)
                and simplified
                == simplify(
                    groups * FloorDiv(linear_index, width * SCALE_GROUP_SIZE) + group
                )
            ):
                return Access("block_scale", shape, numel, dtype)
        split = _split_flat_index(index, linear_index, width)
        row_slice = plan_row_slice(
            graph.sizevars,
            split,
            output_numel // width,
            width,
            numel,
        )
        if row_slice is not None:
            return Access("row_slice", shape, numel, dtype, row_slice)
        if masked and dtype in FLOAT_DTYPES:
            # The mask can exclude part of a row. Keep the unit stride proof
            # but clip the DMA to the allocation before evaluating the VF.
            start = graph.sizevars.simplify_with_ranges(
                split - COLUMN, {ROW: output_numel // width, COLUMN: width}
            )
            if start.free_symbols <= {ROW}:
                bounds = bound_sympy(
                    start, {ROW: ValueRanges(0, output_numel // width - 1)}
                )
                if -(2**31) < bounds.lower and bounds.upper + width < 2**31:
                    return Access("masked", shape, numel, dtype, RowSlice(start, 1))
    raise NotImplementedError(
        f"TileLang unsupported index or broadcast: {name}[{index}], "
        f"shape={shape}, output_shape={output_shape}"
    )
