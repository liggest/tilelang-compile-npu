"""Guard native row reductions before the scheduler loses ATen fallbacks."""

from math import prod

import torch
from torch._inductor import config, ir, lowering
from torch._inductor.dependencies import MemoryDep
from torch._inductor.virtualized import V

from ..codegen.indexing import (
    COLUMN,
    FLOAT_DTYPES,
    ROW,
    ROW_DTYPES,
    loop_indices,
    plan_row_slice,
    static_shape,
    static_sizes,
)
from ..codegen.resources import LANES, vector_ub_capacity
from ..codegen.row import MAX_WIDTH, OFFLINE_WIDE_UB_BYTES
from ..sum_plan import plan_sum

aten = torch.ops.aten
ANY_OPS = (aten.any.default, aten.any.dim, aten.any.dims)
PROD_OPS = (aten.prod.default, aten.prod.dim_int)
EXTREMA_OPS = (aten.max.dim, aten.min.dim)
INDEX_OPS = (aten.argmax.default, aten.argmin.default)
REDUCTION_OPS = (
    *ANY_OPS,
    *PROD_OPS,
    *EXTREMA_OPS,
    *INDEX_OPS,
)


def suffix_width(x, dim):
    """Check the static ATen domain without realizing a pointwise producer."""
    if not isinstance(x, ir.TensorBox) or not V.graph.is_inference:
        return None
    try:
        shape = static_sizes(x.get_size())
    except NotImplementedError:
        return None
    rank = len(shape)
    if not rank or not 0 < prod(shape) <= torch.iinfo(torch.int32).max:
        return None
    if dim is None:
        dim = range(rank)
    elif isinstance(dim, int):
        dim = (dim,)
    if not dim or len(dim) > rank:
        return None
    # Only any accepts multiple axes here. Their enumeration order cannot
    # affect the result, but repeats and out-of-range axes must stay invalid.
    axes = sorted(d if d >= 0 else d + rank for d in dim)
    if axes != list(range(rank - len(dim), rank)):
        return None
    arg = V.graph.current_node.args[0]
    value = arg.meta.get("val") if isinstance(arg, torch.fx.Node) else None
    if (
        not isinstance(value, torch.Tensor)
        or not value.is_contiguous()
        or value.storage_offset()
    ):
        return None
    return prod(shape[-len(dim) :])


def prepare_row_input(x, width):
    # FX describes the logical result, but a pointwise expression can still
    # read e.g. int32 storage or a repeating slice inside the reduced row.
    # Split just those producers out, leaving normal row fusion available.
    if width > MAX_WIDTH:
        x.realize()  # Wide scans require a single dense source.
        return
    if isinstance(x.data, ir.StorageBox) and not isinstance(x.data.data, ir.Pointwise):
        return
    shape = static_sizes(x.get_size())
    rows = prod(shape) // width
    # get_reads() omits singleton dimensions and may drop trailing unused
    # variables. Express its indices in the scheduler's flattened domain.
    indices = loop_indices([d for d in shape if d != 1], ROW * width + COLUMN)
    for read in x.get_reads():
        if not isinstance(read, MemoryDep):
            break
        try:
            source = static_shape(V.graph.get_buffer(read.name), dtypes=ROW_DTYPES)
        except NotImplementedError:
            break
        if V.graph.graph_input_storage_offsets.get(read.name, 0):
            break
        index = read.index.xreplace(dict(zip(read.var_names, indices, strict=False)))
        if plan_row_slice(V.graph.sizevars, index, rows, width, prod(source)) is None:
            break
    else:
        return
    x.realize()


def _product_order(x, width):
    # ReduceProd shares the default AR partitioner with ReduceSum. A split
    # reduction or the short, gather-based variant uses a different tree,
    # which can change even an otherwise finite product into Inf or NaN.
    rows = int(prod(x.get_size())) // width
    if 2 < width <= 16 and rows >= 32:
        return False
    if width <= 64:
        return True
    props = torch.npu.get_device_properties(x.get_device().index)
    capacity = vector_ub_capacity(props.name) or OFFLINE_WIDE_UB_BYTES
    if not props.name.startswith("Ascend950"):
        return False
    # The single-part input budget also bounds ProductTree scratch. The
    # partition depends on both axes, including for rows wider than 8192.
    plan = plan_sum(rows, width, cores=props.vector_core_num, ub_bytes=capacity)
    return plan is not None and plan.parts == 1


def _extrema_order(x, width):
    # ArgMaxWithValue/ArgMinWithValue GROUP_REDUCE splits R across all
    # physical vector cores. Equal zeros retain the sign from the earliest
    # winning partition, which need not match either the winning index or
    # the horizontal extremum of the entire row. Long rows can also split
    # within one core. Only index-only reductions are insensitive to this.
    if width > 16384:
        return False
    cores = torch.npu.get_device_properties(x.get_device().index).vector_core_num
    rows = int(prod(x.get_size())) // width
    return not (rows < cores and width >= cores * LANES)


def lower_row_reduction(op):
    default = lowering.lowerings[op]
    native = lowering.fallback_handler(op, add_to_fallback_set=False)

    def lower(x, *args, **kwargs):
        dim = args[0] if args else kwargs.get("dim")
        width = suffix_width(x, dim)
        dtype = x.get_dtype()
        if op in ANY_OPS:
            supported = dtype in (*FLOAT_DTYPES, torch.bool)
        elif op in INDEX_OPS:
            supported = dtype in FLOAT_DTYPES
        else:
            supported = dtype == torch.float32
        if width is None or not supported:
            if op in INDEX_OPS and dim is None:
                keep = args[1] if len(args) > 1 else kwargs.get("keepdim", False)
                if keep:
                    # Device eager drops dimensions inconsistently here.
                    # Request a scalar and restore the ATen metadata shape.
                    scalar = native(x, None, False)
                    return lowering.view(scalar, (1,) * len(x.get_size()))
            return native(x, *args, **kwargs)
        if op in PROD_OPS and (
            kwargs.get("dtype") not in (None, torch.float32)
            or not _product_order(x, width)
        ):
            return native(x, *args, **kwargs)
        if op in EXTREMA_OPS and not _extrema_order(x, width):
            return native(x, *args, **kwargs)
        prepare_row_input(x, width)
        if op in INDEX_OPS and dtype != torch.float32:
            # Widening preserves order, ties and NaNs. Index-only results
            # never need a cast back to the input dtype.
            x = lowering.to_dtype(x, torch.float32, copy=False)
        with config.patch(unroll_reductions_threshold=0):
            if op in EXTREMA_OPS:
                # Use the paired IR even if only one projection is live. Both
                # results therefore have the same tie and NaN semantics.
                both = (
                    lowering.reduce_argmax_with_value
                    if op == aten.max.dim
                    else lowering.reduce_argmin_with_value
                )
                keep = args[1] if len(args) > 1 else kwargs.get("keepdim", False)
                return both(x, axis=dim, keepdims=keep)
            return default(x, *args, **kwargs)

    return lower
