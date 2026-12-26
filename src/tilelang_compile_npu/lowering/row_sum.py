"""Preserve the eager reduction order for FP32 row sums during fusion."""

from math import prod

import sympy
import torch
from torch._inductor import config, ir, lowering
from torch._inductor.virtualized import V

from ..codegen.indexing import FLOAT_DTYPES, static_sizes
from ..codegen.resources import LANES, vector_ub_capacity
from ..codegen.row import MAX_WIDTH
from ..codegen.row_tree import GroupedSum, SumTree
from ..sum_plan import plan_sum

aten = torch.ops.aten
SUM_OPS = (aten.sum.dim_IntList, aten.mean.dim, aten.sum.default, aten.mean.default)


def last_axis_width(x, dim):
    if not isinstance(dim, (tuple, list)) or len(dim) != 1:
        return None
    shape = x.get_size()
    if not shape or dim[0] not in (-1, len(shape) - 1):
        return None
    width = shape[-1]
    return int(width) if isinstance(width, (int, sympy.Integer)) else None


def sum_tree(shape, device) -> SumTree | None:
    """Translate the device's eager partition into a supported local tree."""
    if shape[-1] > MAX_WIDTH or not 0 < prod(shape) <= torch.iinfo(torch.int32).max:
        return None
    props = torch.npu.get_device_properties(device.index)
    if not props.name.startswith("Ascend950"):
        return None
    capacity = vector_ub_capacity(props.name)
    if not capacity:
        return None
    partition = plan_sum(
        prod(shape[:-1]), shape[-1], cores=props.vector_core_num, ub_bytes=capacity
    )
    if partition is None:
        return None
    tree = SumTree(shape[-1], partition)
    return tree if tree.slots <= LANES else None


def ordered_sum(x, dim, keepdim=False, *, dtype=None):
    """Lower a last-axis sum, or defer to the native implementation."""
    if (
        not isinstance(x, ir.TensorBox)
        or x.get_dtype() != torch.float32
        or dtype not in (None, torch.float32)
        or not V.graph.is_inference
        or torch.are_deterministic_algorithms_enabled()
    ):
        return None
    try:
        shape = static_sizes(x.get_size())
    except NotImplementedError:
        return None
    # Use the eager input layout, without materializing a fused producer.
    arg = V.graph.current_node.args[0]
    value = arg.meta.get("val") if isinstance(arg, torch.fx.Node) else None
    if (
        not isinstance(value, torch.Tensor)
        or not value.is_contiguous()
        or value.storage_offset()
    ):
        return None
    tree = sum_tree(shape, x.get_device())
    if tree is None:
        return None
    # Two vectors already add in the correct order when the row is whole.
    # A short row can still be split, depending on the number of rows.
    if tree.partition.parts == 1 and 24 < tree.width <= 2 * LANES:
        return lowering.sum_(x, dim, keepdim, dtype=torch.float32)

    return grouped_sum(x, dim, keepdim, tree)


def grouped_sum(x, dim, keepdim, tree):
    # Reduction.create can split or unroll a sum before the scheduler sees
    # it. Keep a single reduction node and let normal row fusion handle it.
    args = lowering._make_reduction_inner(
        x,
        axis=dim,
        keepdims=keepdim,
        dtype=None,
        override_return_dtype=None,
        reduction_type="sum",
    )
    total = ir.TensorBox.create(
        GroupedSum(
            dtype=args.pop("dst_dtype"),
            reduction_type="sum",
            reduction_hint=ir.ReductionHint.INNER,
            tree=tree,
            **args,
        )
    )
    total.realize()
    return total


def _from_composite(op):
    # Decompositions such as _softmax also emit aten.sum. Their native
    # kernel owns the reduction order. FX may copy OpOverload metadata.
    node = getattr(V.graph, "current_node", None)
    original = node.meta.get("original_aten") if node is not None else None
    return (
        isinstance(original, torch._ops.OpOverload)
        and original._schema.name != op._schema.name
    )


def row_reduction(op):
    """Share the eager sum tree between ATen sum and mean on the final axis."""
    default = lowering.lowerings[op]
    native = lowering.fallback_handler(op, add_to_fallback_set=False)
    is_mean = op in (aten.mean.dim, aten.mean.default)
    all_axes = op in (aten.sum.default, aten.mean.default)

    def lower(x, dim=None, keepdim=False, *, dtype=None):
        args = (x,) if all_axes else (x, dim, keepdim)
        # Arg reductions produce int64 indices. The default sum of a bool
        # result from any also promotes to int64, which Row cannot reduce.
        if (
            not is_mean
            and isinstance(x, ir.TensorBox)
            and (
                x.get_dtype() == torch.int64
                or (x.get_dtype() == torch.bool and dtype in (None, torch.int64))
            )
        ):
            return native(*args, dtype=dtype)
        # An all-axis reduction is a row reduction only for a vector.
        if not dim and isinstance(x, ir.TensorBox) and len(x.get_size()) == 1:
            dim = [-1]
        width = last_axis_width(x, dim)
        if width is None or width < 2:
            return default(*args, dtype=dtype)

        output_dtype = dtype or x.get_dtype()
        supported = FLOAT_DTYPES if is_mean else (torch.float32,)
        if x.get_dtype() not in supported or output_dtype not in supported:
            return default(*args, dtype=dtype)

        # Only FP32 has a known partition. Keep the existing low-precision
        # mean policy, including its native fallback for unverified widths.
        fp32 = x.get_dtype() == output_dtype == torch.float32
        if config.emulate_precision_casts and (
            9 <= width <= 24 or width > (LANES if fp32 else 2 * LANES)
        ):
            if _from_composite(op):
                return default(*args, dtype=dtype)
            total = ordered_sum(x, dim, keepdim, dtype=dtype)
            if total is None:
                return native(*args, dtype=dtype)
        elif not is_mean:
            return default(*args, dtype=dtype)
        else:
            if dtype is not None:
                x = lowering.to_dtype(x, dtype)
            total = lowering.sum_(x, dim, keepdim, dtype=torch.float32)

        if not is_mean:
            return total
        # ReduceMean multiplies the FP32 sum by a rounded FP32 reciprocal.
        return lowering.to_dtype(lowering.mul(total, 1.0 / width), output_dtype)

    return lower
