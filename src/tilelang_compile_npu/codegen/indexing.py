"""Static layouts and access patterns for native pointwise LoopBody replay."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

import sympy
import torch
from torch._prims_common import check_contiguous_sizes_strides
from torch.utils._sympy.functions import FloorDiv, ModularIndexing

FLOAT_DTYPES = {
    torch.float32: "float32",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
}
SCALE_GROUP_SIZE = 32


@dataclass(frozen=True)
class Access:
    kind: str
    shape: tuple[int, ...]
    numel: int
    dtype: torch.dtype


def _static_sizes(sizes) -> tuple[int, ...]:
    sizes = tuple(sizes)
    if not all(isinstance(s, (int, sympy.Integer)) and s >= 0 for s in sizes):
        raise NotImplementedError(
            f"TileLang requires static nonnegative sizes: {sizes}"
        )
    return tuple(int(s) for s in sizes)


def static_shape(buffer) -> tuple[int, ...]:
    """Require a supported dtype, static contiguous strides, and zero offset.

    Torch's contiguous-stride check accepts its max(1, size) strides for empty
    dimensions and ignores the stride of singleton dimensions.
    """
    name = buffer.get_name()
    if buffer.get_dtype() not in FLOAT_DTYPES:
        raise NotImplementedError(
            f"TileLang unsupported dtype: {name} {buffer.get_dtype()}"
        )
    shape = _static_sizes(buffer.get_size())
    strides = tuple(buffer.get_stride())
    if not all(isinstance(s, (int, sympy.Integer)) and s > 0 for s in strides):
        raise NotImplementedError(
            f"TileLang requires static positive contiguous strides: {name} {strides}"
        )
    if not check_contiguous_sizes_strides(shape, strides):
        raise NotImplementedError(
            f"TileLang requires contiguous buffers: {name} {shape} {strides}"
        )
    if buffer.get_layout().offset != 0:
        raise NotImplementedError(f"TileLang requires zero offset: {name}")
    return shape


def loop_indices(sizes, linear_index) -> list[sympy.Expr]:
    """Unflatten an in-range linear index into the node's original loop ranges.

    An empty iteration domain has no valid index; zero placeholders let callers
    keep the same replay interface without constructing divisions by zero.
    """
    sizes = _static_sizes(sizes)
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


def plan_access(graph, name, index, linear_index, output_shape) -> Access:
    """Recognize flat dense, scalar, bias and contiguous scale broadcasts.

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
    shape = static_shape(buffer)
    dtype = buffer.get_dtype()
    numel = prod(shape)
    output_shape = _static_sizes(output_shape)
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
    if output_shape and output_shape[-1] > 0:
        width = output_shape[-1]
        if shape == (width,) and simplified == simplify(
            ModularIndexing(linear_index, 1, width)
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
    raise NotImplementedError(
        f"TileLang unsupported index or broadcast: {name}[{index}], "
        f"shape={shape}, output_shape={output_shape}"
    )
