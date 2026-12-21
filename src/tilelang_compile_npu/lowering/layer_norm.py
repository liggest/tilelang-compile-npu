"""Keep the native LayerNorm boundary until the NPU reduction tree is known."""

from math import isfinite, prod

import torch
from torch._inductor import config, ir
from torch._inductor.virtualized import V
from torch._prims_common import check_contiguous_sizes_strides

from ..codegen.indexing import static_sizes
from ..codegen.layer_norm import layer_norm_source
from ..codegen.row import MAX_WIDTH

_DTYPES = (torch.float16, torch.bfloat16)


def _decompose_layer_norm(input, normalized_shape, weight, bias, eps, *, original):
    from torch._inductor import decomposition
    from torch_npu._inductor import _get_backend

    # The decomposition table survives backend switches. Check the active
    # backend and per-compile precision policy at tracing time, not load time.
    if input.device.type == "npu" and _get_backend() == "tilelang":
        if config.emulate_precision_casts and input.dtype in _DTYPES:
            return NotImplemented
        original = decomposition._native_layer_norm
    if original is None:
        return NotImplemented
    return original(input, normalized_shape, weight, bias, eps)


class LayerNormBuffer(ir.ExternKernelAlloc):
    def __init__(self, inputs, shape, normalized_shape, affine, eps):
        self.input_shape = shape
        self.normalized_shape = normalized_shape
        self.affine = affine
        self.eps = eps
        device = inputs[0].get_device()
        super().__init__(ir.MultiOutputLayout(device=device), inputs)
        stats = shape[: -len(normalized_shape)] + (1,) * len(normalized_shape)
        layouts = (
            ir.FixedLayout(device, inputs[0].get_dtype(), list(shape)),
            ir.FixedLayout(device, torch.float32, list(stats)),
            ir.FixedLayout(device, torch.float32, list(stats)),
        )
        self.outputs = [
            ir.AllocatingMultiOutput(layout, self, [(tuple, i)])
            for i, layout in enumerate(layouts)
        ]

    def codegen(self, wrapper):
        device = self.get_device()
        backend = V.graph.scheduler.get_backend(device)
        cores = torch.npu.get_device_properties(device.index).vector_core_num
        # The packed parent is only a dependency edge. No Python tuple is
        # materialized by this caller-allocated TileLang kernel.
        V.graph.removed_buffers.add(self.get_name())
        # Inductor removes unused tuple elements. Allocate only live buffers
        # before emitting the call, like the upstream .out() lowering.
        outputs = {}
        for name, result in zip(("output", "mean", "rstd"), self.outputs, strict=True):
            if result.get_name() not in V.graph.removed_buffers:
                wrapper.codegen_allocation(result)
                outputs[name] = result.get_name()
        source = layer_norm_source(
            self.input_shape,
            self.normalized_shape,
            self.inputs[0].get_dtype(),
            self.affine,
            self.eps,
            outputs,
            cores,
        )
        inputs = self.inputs if "output" in outputs else self.inputs[:1]
        args = [tensor.codegen_reference() for tensor in inputs]
        wrapper.generate_tilelang_call(
            source,
            backend.compile_options,
            self,
            ("layer_norm",),
            [*args, *outputs.values()],
        )


def _try_layer_norm(input, normalized_shape, weight, bias, eps):
    dtype = input.get_dtype()
    device = input.get_device()
    if (
        not config.emulate_precision_casts
        or device.type != "npu"
        or dtype not in _DTYPES
        or not V.graph.is_inference
        or not isinstance(eps, (float, int))
        or not isfinite(eps)
        or not 0 <= eps <= torch.finfo(torch.float32).max
    ):
        return None
    try:
        shape = static_sizes(input.get_size())
        norm = static_sizes(normalized_shape)
    except NotImplementedError:
        return None
    if (
        not norm
        or shape[-len(norm) :] != norm
        or not 1 <= prod(norm) <= MAX_WIDTH
        or not 0 < prod(shape) <= torch.iinfo(torch.int32).max // 2
    ):
        return None
    if (
        weight is not None
        and bias is not None
        and weight.get_dtype() != bias.get_dtype()
    ):
        return None
    affine = {}
    inputs = [input]
    for name, param in (("weight", weight), ("bias", bias)):
        if param is None:
            continue
        if (
            param.get_device() != device
            or param.get_dtype() not in (dtype, torch.float32)
            or tuple(param.get_size()) != norm
        ):
            return None
        inputs.append(param)
        affine[name] = param.get_dtype()
    for value in inputs:
        value.realize()
        try:
            storage, layout = ir.as_storage_and_layout(value)
            sizes = static_sizes(layout.size)
            strides = static_sizes(layout.stride)
        except NotImplementedError:
            return None
        if (
            not isinstance(layout, ir.FixedLayout)
            or layout.offset != 0
            or V.graph.graph_input_storage_offsets.get(storage.get_name(), 0) != 0
            or not check_contiguous_sizes_strides(sizes, strides)
        ):
            return None
    node = LayerNormBuffer(inputs, shape, norm, affine, float(eps))
    return tuple(ir.TensorBox.create(output) for output in node.outputs)


def register_layer_norm_precision():
    from functools import partial

    from torch._inductor import decomposition, lowering
    from torch_npu._inductor.lowering_patch import install_device_lowering_dispatch

    op = torch.ops.aten.native_layer_norm.default
    # Triton removes this decomposition on load. Restore it for TileLang
    # without overriding a user decomposition or changing Triton's behavior.
    original = decomposition.decompositions.get(op)
    if original is None or original is decomposition._native_layer_norm:
        decomposition.decompositions[op] = partial(
            _decompose_layer_norm, original=original
        )
    native = lowering.fallback_handler(op, add_to_fallback_set=False)

    def lower(*args, **kwargs):
        result = _try_layer_norm(*args, **kwargs)
        return native(*args, **kwargs) if result is None else result

    lowering.lowerings[op] = lower
    install_device_lowering_dispatch((op,))
