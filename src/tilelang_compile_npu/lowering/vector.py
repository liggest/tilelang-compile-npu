"""NPU lowering choices for row reductions and low-precision scale arithmetic."""

import torch


def register_vector_lowerings():
    from torch._inductor import config, ir, lowering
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

    # Keep the eager implementations for exponent selection near log2/ceil
    # boundaries and for exact powers of two in scale decoding.
    aten = torch.ops.aten
    scale_ops = (aten.log2.default, aten.ceil.default, aten.exp2.default)
    lowering.lowerings[convert] = lower_convert
    for op in scale_ops:
        lowering.lowerings[op] = lower_fp32_unary(op)

    # Unrolling short rows into pointwise strided loads bypasses the row
    # kernel. Keep the native reduction IR even below Inductor's threshold.
    row_ops = (
        aten.amin.default,
        aten.amax.default,
        aten.sum.dim_IntList,
        aten.mean.dim,
    )
    for op in row_ops:
        lowering.lowerings[op] = config.patch(unroll_reductions_threshold=0)(
            lowering.lowerings[op]
        )
    install_device_lowering_dispatch((convert, *scale_ops, *row_ops))
