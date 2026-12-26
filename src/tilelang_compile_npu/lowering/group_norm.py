"""Lower static NCHW GroupNorm through the same row phases as other reductions."""

from math import isfinite, prod

import torch
from torch._inductor import config, lowering
from torch._inductor.utils import ceildiv
from torch._inductor.virtualized import V

from ..codegen.indexing import static_sizes
from ..codegen.resources import LANES
from ..codegen.row import MAX_WIDTH
from ..codegen.row_tree import SumTree
from ..sum_plan import SumPartition
from .row_reduction import prepare_row_input, suffix_width
from .row_sum import grouped_sum


def _group_norm(x, weight, bias, n, c, hw, groups, eps):
    try:
        shape = static_sizes(x.get_size())
        n, c, hw, groups = static_sizes((n, c, hw, groups))
    except NotImplementedError:
        return None
    if (
        x.get_dtype() != torch.float32
        or shape[:2] != (n, c)
        or prod(shape[2:]) != hw
        or min(n, c, hw, groups) <= 0
        or c % groups
        or not isinstance(eps, (float, int))
        or not isfinite(eps)
        # Zero is invalid on device. Native also handles subnormal eps
        # specially when the variance is zero.
        or not torch.finfo(torch.float32).tiny <= eps <= torch.finfo(torch.float32).max
        or suffix_width(x, None) is None
    ):
        return None
    width = c // groups * hw
    if not 2 <= width <= MAX_WIDTH:
        return None
    for i, param in enumerate((weight, bias), 1):
        if param is None:
            continue
        value = V.graph.current_node.args[i].meta.get("val")
        if (
            param.get_dtype() != torch.float32
            or param.get_device() != x.get_device()
            or tuple(param.get_size()) != (c,)
            or not isinstance(value, torch.Tensor)
            or not value.is_contiguous()
            or value.storage_offset()
        ):
            return None

    # Ascend 950 eager folds the excess vectors onto a power-of-two
    # prefix, then adds horizontal subtotals. Round the sum *before*
    # scaling. A one-ULP change in mean is visible on low-variance rows.
    parts = ceildiv(width, LANES)
    tree = SumTree(width, SumPartition(parts, LANES, parts))

    def average(value):
        dim = [2, 3]
        if parts <= 2:
            total = lowering.sum_(value, dim, True, dtype=torch.float32)
        else:
            total = grouped_sum(value, dim, True, tree)
        return lowering.mul(total, 1.0 / width)

    prepare_row_input(x, width)
    grouped = lowering.view(x, (n, groups, c // groups, hw))
    mean = average(grouped)
    mean.realize()
    centered = lowering.sub(grouped, mean)
    variance = average(lowering.square(centered))
    rstd = lowering.rsqrt(lowering.add(variance, eps))
    rstd.realize()
    # Parameters are constant across the entire spatial suffix. Expose a
    # contiguous channel to the pointwise tiler even for narrow images.
    output = lowering.view(lowering.mul(centered, rstd), (n, c, hw))
    affine = (1, c, 1)
    if weight is not None:
        output = lowering.mul(output, lowering.view(weight, affine))
    if bias is not None:
        output = lowering.add(output, lowering.view(bias, affine))
    return (
        lowering.view(output, shape),
        lowering.view(mean, (n, groups)),
        lowering.view(rstd, (n, groups)),
    )


def register_group_norm_lowering():
    from torch_npu._inductor.lowering_patch import install_device_lowering_dispatch

    op = torch.ops.aten.native_group_norm.default
    native = lowering.fallback_handler(op, add_to_fallback_set=False)

    def lower(*args, **kwargs):
        with config.patch(unroll_reductions_threshold=0):
            result = _group_norm(*args, **kwargs)
        return native(*args, **kwargs) if result is None else result

    lowering.lowerings[op] = lower
    install_device_lowering_dispatch((op,))
