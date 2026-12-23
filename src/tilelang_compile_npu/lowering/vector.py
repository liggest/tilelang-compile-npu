"""NPU lowering choices for row reductions and low-precision scale arithmetic."""

import torch

from ..codegen.indexing import FLOAT_DTYPES
from ..codegen.row import MAX_WIDTH
from .row_sum import SUM_OPS, last_axis_width, row_reduction


def register_vector_lowerings():
    from torch._inductor import config, ir, lowering
    from torch._inductor.virtualized import ops
    from torch_npu._inductor.lowering_patch import install_device_lowering_dispatch

    convert = torch.ops.prims.convert_element_type.default
    default_convert = lowering.lowerings[convert]
    native_copy = lowering.fallback_handler(
        torch.ops.aten._to_copy.default, add_to_fallback_set=False
    )

    def lower_convert(x, dtype):
        source = x.get_dtype()
        if (source, dtype) in (
            (torch.float8_e4m3fn, torch.float32),
            (torch.float32, torch.float8_e4m3fn),
        ):
            return native_copy(x, dtype=dtype)
        # Preserve the unsigned exponent in a raw E8M0 byte view.
        if source == torch.uint8 and dtype == torch.float32:
            view = x.data
            if (
                isinstance(view, (ir.DtypeView, ir.ReinterpretView))
                and view.data.get_dtype() == torch.float8_e8m0fnu
            ):
                return native_copy(x, dtype=dtype)
        return default_convert(x, dtype)

    def lower_fp32_unary(op):
        default = lowering.lowerings[op]
        native = lowering.fallback_handler(op, add_to_fallback_set=False)

        def lower(x):
            if x.get_dtype() == torch.float32:
                return native(x)
            return default(x)

        return lower

    aten = torch.ops.aten
    div_ops = (aten.div.Tensor_mode, aten.div.Scalar_mode)
    native_tensor, native_scalar = (
        lowering.fallback_handler(op, add_to_fallback_set=False) for op in div_ops
    )

    def lower_div(op):
        default = lowering.lowerings[op]

        def lower(x, y, *, rounding_mode=None):
            if (
                rounding_mode in ("trunc", "floor")
                and isinstance(x, ir.TensorBox)
                and x.get_dtype() in (torch.int32, torch.int64)
                and lowering.is_integer_type(y)
            ):
                # No i64 vector divide. FloorDiv by zero has device-specific
                # results, so only inline floor for known nonzero divisors.
                if type(y) is int:
                    power_of_two = y > 0 and y.bit_count() == 1
                    if y == 0 or (x.get_dtype() == torch.int64 and not power_of_two):
                        return native_scalar(x, y, rounding_mode=rounding_mode)
                elif isinstance(y, ir.TensorBox) and (
                    rounding_mode == "floor"
                    or torch.int64 in (x.get_dtype(), y.get_dtype())
                ):
                    return native_tensor(x, y, rounding_mode=rounding_mode)
            return default(x, y, rounding_mode=rounding_mode)

        return lower

    for op in div_ops:
        lowering.lowerings[op] = lower_div(op)

    # Keep the eager implementations for exponent selection near log2/ceil
    # boundaries and for exact powers of two in scale decoding.
    scale_ops = (aten.log2.default, aten.ceil.default, aten.exp2.default)
    lowering.lowerings[convert] = lower_convert
    for op in scale_ops:
        lowering.lowerings[op] = lower_fp32_unary(op)

    def lower_sqrt(op):
        default = lowering.lowerings[op]

        def lower(x):
            dtype = x.get_dtype()
            if dtype not in (torch.float16, torch.bfloat16):
                return default(x)
            # An inlined producer may still be an FP32 register. Preserve the
            # input dtype that selects the NPU sqrt algorithm, even in a fusion.
            return lowering.make_pointwise(
                lambda value: ops.sqrt(
                    ops.to_dtype(value, dtype, use_compute_types=False)
                )
            )(x)

        return lower

    sqrt_ops = (aten.sqrt.default, torch.ops.prims.sqrt.default)
    for op in sqrt_ops:
        lowering.lowerings[op] = lower_sqrt(op)

    for op in SUM_OPS:
        lowering.lowerings[op] = row_reduction(op)

    # Unrolling short rows into pointwise strided loads bypasses the row
    # kernel. Keep the native reduction IR even below Inductor's threshold.
    row_ops = (
        aten.amin.default,
        aten.amax.default,
        *SUM_OPS,
    )
    for op in row_ops:
        lowering.lowerings[op] = config.patch(unroll_reductions_threshold=0)(
            lowering.lowerings[op]
        )

    def lower_variance(op):
        default = lowering.lowerings[op]
        return_mean = op == aten.var_mean.correction

        def lower(x, dim=None, *, correction=None, keepdim=False):
            # Inductor decomposes LayerNorm to var_mean. With a resident row,
            # both passes of its centered variance can share the same UB tile.
            width = last_axis_width(x, dim)
            dtype = x.get_dtype()
            if (
                dtype not in FLOAT_DTYPES
                or width is None
                or not 2 <= width <= MAX_WIDTH
                or correction not in (None, 0, 1)
            ):
                return default(x, dim, correction=correction, keepdim=keepdim)
            with config.patch(unroll_reductions_threshold=0):
                values = lowering.var_mean_sum_(
                    lowering.to_dtype(x, torch.float32, copy=False),
                    dim,
                    correction,
                    keepdim,
                    return_mean,
                )
            results = tuple(lowering.to_dtype(v, dtype, copy=False) for v in values)
            return results if return_mean else results[0]

        return lower

    variance_ops = (aten.var_mean.correction, aten.var.correction)
    for op in variance_ops:
        lowering.lowerings[op] = lower_variance(op)
    install_device_lowering_dispatch(
        (convert, *div_ops, *scale_ops, *sqrt_ops, *row_ops, *variance_ops)
    )
