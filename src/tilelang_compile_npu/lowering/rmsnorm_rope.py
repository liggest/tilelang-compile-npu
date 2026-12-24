"""Recognize per-head RMSNorm immediately feeding native half-mode RoPE."""

from functools import cache, partial

import torch
from torch._inductor import config, ir, lowering
from torch._inductor.pattern_matcher import (
    CallFunction,
    KeywordArg,
    PatternMatcherPass,
    register_lowering_pattern,
)
from torch._inductor.virtualized import V

from ..codegen.indexing import static_shape
from ..codegen.rmsnorm_rope import HEAD_DIMS, MAX_TILE_ROWS, rmsnorm_rope_source
from .row_sum import sum_tree


class RMSNormRopeBuffer(ir.ExternKernelOut):
    def __init__(self, inputs, shape, eps, fused_nodes):
        self.fused_nodes = fused_nodes
        self.input_shape = shape
        self.eps = eps
        x = inputs[0]
        super().__init__(
            ir.FixedLayout(x.get_device(), x.get_dtype(), list(shape)), inputs
        )

    def codegen(self, wrapper):
        device = self.get_device()
        backend = V.graph.scheduler.get_backend(device)
        cores = torch.npu.get_device_properties(device.index).vector_core_num
        source = rmsnorm_rope_source(
            self.input_shape, self.get_dtype(), self.eps, cores
        )
        args = [tensor.codegen_reference() for tensor in self.inputs]
        wrapper.generate_tilelang_call(
            source,
            backend.compile_options,
            self,
            ("rmsnorm", "rope"),
            [*args, self.get_name()],
        )


def _pattern(dtype):
    aten = torch.ops.aten
    cast = torch.ops.prims.convert_element_type.default
    wide = KeywordArg("x")
    if dtype == torch.bfloat16:
        wide = CallFunction(cast, wide, torch.float32, _users=2)
    square = CallFunction(aten.pow.Tensor_Scalar, wide, 2)
    mean = CallFunction(aten.mean.dim, square, [-1], True)
    shifted = CallFunction(aten.add.Tensor, mean, KeywordArg("eps"))
    inv = CallFunction(aten.rsqrt.default, shifted)
    norm = CallFunction(aten.mul.Tensor, wide, inv)
    if dtype == torch.bfloat16:
        norm = CallFunction(cast, norm, dtype)
    weighted = CallFunction(aten.mul.Tensor, norm, KeywordArg("weight"))
    return CallFunction(
        torch.ops.npu.npu_rotary_mul.default,
        weighted,
        KeywordArg("cos"),
        KeywordArg("sin"),
    )


def _supported(match, dtype):
    # CallFunction checks positional arguments and internal user counts, but
    # ignores extra kwargs (e.g. alpha on add or a non-default rotary mode).
    if any(node.kwargs for node in match.nodes):
        return False
    if dtype == torch.bfloat16 and not config.emulate_precision_casts:
        return False
    eps = match.kwargs["eps"]
    if type(eps) not in (float, int) or not 0 < eps <= torch.finfo(torch.float32).max:
        return False
    values = []
    for name in ("x", "weight", "cos", "sin"):
        node = match.kwargs[name]
        if not isinstance(node, torch.fx.Node):
            return False
        val = node.meta.get("val")
        if (
            not isinstance(val, torch.Tensor)
            or val.device.type != "npu"
            or val.dtype != dtype
            or not all(isinstance(d, int) and d > 0 for d in val.shape)
            or not val.is_contiguous()
            or val.storage_offset() != 0
        ):
            return False
        values.append(val)
    x, weight, cos, sin = values
    if x.ndim != 4 or any(v.device != x.device for v in values):
        return False
    batch, length, heads, width = x.shape
    if (
        width not in HEAD_DIMS
        or heads > MAX_TILE_ROWS
        or x.numel() > torch.iinfo(torch.int32).max // 2
        or weight.shape != (width,)
        or cos.shape != sin.shape
        or cos.shape != (batch, length, 1, width)
    ):
        return False
    # Keep the original expression available until the actual storage layouts
    # are known. On success, Inductor eliminates its unused reduction and map.
    match.kwargs["normalized"] = match.output_node().args[0]
    return True


def lower_rmsnorm_rope(match, *, x, weight, cos, sin, eps, normalized):
    def fallback():
        op = torch.ops.npu.npu_rotary_mul.default
        return lowering.fallback_handler(op, add_to_fallback_set=False)(
            normalized, cos, sin
        )

    if not V.graph.is_inference or torch.are_deterministic_algorithms_enabled():
        return fallback()
    inputs = [x, weight, cos, sin]
    try:
        for value in inputs:
            storage, layout = ir.as_storage_and_layout(value, freeze=False)
            if (
                not isinstance(layout, ir.FixedLayout)
                or V.graph.graph_input_storage_offsets.get(storage.get_name(), 0) != 0
            ):
                return fallback()
            static_shape(value)
    except NotImplementedError:
        return fallback()
    shape = tuple(map(int, x.get_size()))
    # Eager can partition even a 128-wide row. Only a whole-row reduction
    # has the same addition order as our register fold followed by vcadd.
    tree = sum_tree(shape, x.get_device())
    if tree is None or tree.partition.parts != 1:
        return fallback()
    return ir.TensorBox.create(
        RMSNormRopeBuffer(inputs, shape, eps, tuple(match.nodes))
    )


@cache
def rmsnorm_rope_patterns():
    patterns = PatternMatcherPass()
    for dtype in (torch.float32, torch.bfloat16):
        register_lowering_pattern(
            _pattern(dtype),
            extra_check=partial(_supported, dtype=dtype),
            pass_dict=patterns,
        )(lower_rmsnorm_rope)
    return patterns
