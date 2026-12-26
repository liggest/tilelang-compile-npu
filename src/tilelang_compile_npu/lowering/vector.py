"""NPU lowering choices for row reductions and low-precision scale arithmetic."""

import torch

from ..codegen.indexing import FLOAT_DTYPES, SIMD_DTYPES, static_sizes
from ..codegen.row import MAX_WIDTH
from .row_reduction import REDUCTION_OPS, lower_row_reduction
from .row_sum import SUM_OPS, last_axis_width, row_reduction


def _supported_inputs(*tensors):
    """Check input metadata before an unsupported layout reaches a fused VF."""
    from torch._inductor import ir
    from torch._inductor.virtualized import V

    try:
        shapes = [static_sizes(t.get_size()) for t in tensors]
    except NotImplementedError:
        return False
    # select(0, 0) can be contiguous with offset zero while its base
    # buffer still holds a full vector, not a broadcastable scalar.
    for t, shape in zip(tensors, shapes, strict=True):
        if (
            not shape
            and isinstance(t.data, ir.BaseView)
            and t.data.unwrap_view().get_numel() != 1
        ):
            return False
    for arg in V.graph.current_node.args:
        if isinstance(arg, torch.fx.Node):
            value = arg.meta.get("val")
            if isinstance(value, torch.Tensor) and (
                not value.is_contiguous() or value.storage_offset()
            ):
                return False
    # Dense input, scalar, last-dimension bias and per-row broadcast.
    output = torch.broadcast_shapes(*shapes)
    for shape in shapes:
        padded = (1,) * (len(output) - len(shape)) + shape
        if not (
            padded == output
            or all(s == 1 for s in padded)
            or (padded[-1] == output[-1] and all(s == 1 for s in padded[:-1]))
            or (padded[:-1] == output[:-1] and padded[-1] == 1)
        ):
            return False
    return True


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
        # Scale encoding and decoding use unsigned exponent bytes, including
        # raw E8M0 views. There is no uint8 arithmetic in the SIMD handler.
        if (source, dtype) in (
            (torch.float8_e4m3fn, torch.float32),
            (torch.float32, torch.float8_e4m3fn),
            (torch.uint8, torch.float32),
            (torch.float32, torch.uint8),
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

    # Keep the eager implementations for exponent selection near log2
    # boundaries and for exact powers of two in scale decoding.
    scale_ops = (aten.log2.default, aten.exp2.default)
    lowering.lowerings[convert] = lower_convert
    for op in scale_ops:
        lowering.lowerings[op] = lower_fp32_unary(op)

    sqrt_ops = (aten.sqrt.default, torch.ops.prims.sqrt.default)

    def native_math(op):
        from torch._inductor.virtualized import V

        def lower(*args, **kwargs):
            # FakeTensor preserves a transpose here. The native NPU kernels
            # return contiguous storage, except for integer identity copies.
            result = ir.FallbackKernel.create(op, *args, **kwargs)
            layout = result.get_layout()
            if layout.device.type != "npu":
                return result.wrap_for_lowering()
            identity = (
                op in (aten.trunc.default, aten.round.default)
                and not layout.dtype.is_floating_point
            )
            if not identity and not layout.is_contiguous():
                result.layout = ir.FixedLayout(layout.device, layout.dtype, layout.size)
            # A previous fallback can already have corrected this layout,
            # while the user-visible FX stride still describes the transpose.
            node = V.graph.current_node
            if any(user.op == "output" for user in node.users):
                V.graph.user_visible_output_strides[node] = tuple(result.get_stride())
            return result.wrap_for_lowering()

        return lower

    def lower_unary(op):
        default = lowering.lowerings[op]
        native = native_math(op)
        unary = getattr(ops, op.overloadpacket.__name__)

        def lower(x):
            dtype = x.get_dtype()
            if op not in sqrt_ops and isinstance(x, ir.TensorBox):
                if dtype not in SIMD_DTYPES or not _supported_inputs(x):
                    return native(x)
                if dtype == torch.bool and op.overloadpacket.__name__ == "sign":
                    # Preserve sign's fresh output even for a bool input.
                    return lowering.clone(x)
            if dtype not in (torch.float16, torch.bfloat16):
                return default(x)
            # An inlined low-precision producer can still be FP32. Preserve the
            # declared precision at discontinuities and for the sqrt algorithm.
            return lowering.make_pointwise(
                lambda value: unary(ops.to_dtype(value, dtype, use_compute_types=False))
            )(x)

        return lower

    unary_ops = (
        *sqrt_ops,
        aten.floor.default,
        aten.ceil.default,
        aten.round.default,
        aten.trunc.default,
        aten.sign.default,
        torch.ops.prims.ceil.default,
        torch.ops.prims.sign.default,
    )
    for op in unary_ops:
        lowering.lowerings[op] = lower_unary(op)

    def lower_residue(op):
        default = lowering.lowerings[op]
        native = native_math(op)

        def lower(x, y):
            dtype = x.get_dtype()
            scalar = type(y) in (int, float)
            if dtype not in FLOAT_DTYPES or (
                not scalar
                and (
                    not isinstance(y, ir.TensorBox)
                    or y.get_dtype() != dtype
                    or y.get_device() != x.get_device()
                )
            ):
                return native(x, y)
            # NPU fmod.Scalar handles FP32 subnormals differently from
            # fmod.Tensor, even for an exactly representable divisor.
            if (
                op is aten.fmod.Scalar
                and scalar
                and 0 < abs(y) < torch.finfo(torch.float32).tiny
            ):
                return native(x, y)
            tensors = (x,) if scalar else (x, y)
            if not _supported_inputs(*tensors):
                return native(x, y)
            if dtype == torch.float32:
                return default(x, y)
            binary = ops.remainder if op.overloadpacket == aten.remainder else ops.fmod

            def compute(a, b):
                a = ops.to_dtype(a, dtype, use_compute_types=False)
                b = ops.to_dtype(b, dtype, use_compute_types=False)
                return ops.to_dtype(binary(a, b), dtype, use_compute_types=False)

            # Round Python divisors before building IR. A same-dtype cast
            # on a symbolic constant can be removed by Inductor.
            inputs = (
                lowering.promote_constants((x, y), round_scalar_constants=True)
                if scalar
                else lowering.broadcast_tensors(x, y)
            )
            return lowering.make_pointwise(compute)(*inputs)

        return lower

    residue_ops = (
        aten.fmod.Scalar,
        aten.fmod.Tensor,
        torch.ops.prims.fmod.default,
        aten.remainder.Scalar,
        aten.remainder.Tensor,
    )
    for op in residue_ops:
        lowering.lowerings[op] = lower_residue(op)
    native_ops = (aten.round.decimals, aten.remainder.Scalar_Tensor)
    for op in native_ops:
        lowering.lowerings[op] = native_math(op)

    for op in REDUCTION_OPS:
        lowering.lowerings[op] = lower_row_reduction(op)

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

    row_ops = (*row_ops, *REDUCTION_OPS)

    def lower_variance(op):
        default = lowering.lowerings[op]
        return_mean = op == aten.var_mean.correction
        native = lowering.fallback_handler(op, add_to_fallback_set=False)

        def lower(x, dim=None, *, correction=None, keepdim=False):
            # Inductor decomposes LayerNorm to var_mean. With a resident row,
            # both passes of its centered variance can share the same UB tile.
            width = last_axis_width(x, dim)
            dtype = x.get_dtype()
            multi = isinstance(dim, (list, tuple)) and len(dim) > 1
            if (
                dtype not in FLOAT_DTYPES
                or width is None
                or not 2 <= width <= MAX_WIDTH
                or correction not in (None, 0, 1)
            ):
                if (
                    multi
                    and isinstance(x, ir.TensorBox)
                    and not lowering.use_two_step_variance(x, dim, keepdim, dtype)
                ):
                    # A decomposed GroupNorm can reach this point without
                    # the original ATen call. Keep unsupported Welford native.
                    return native(x, dim, correction=correction, keepdim=keepdim)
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
        (
            convert,
            *div_ops,
            *scale_ops,
            *native_ops,
            *unary_ops,
            *residue_ops,
            *row_ops,
            *variance_ops,
        )
    )
