"""Lower supported NPU matrix multiplies to TileLang templates."""

import math
from ctypes import c_float
from dataclasses import replace
from functools import cached_property

import sympy
import torch
from torch._inductor import config, ir
from torch._inductor.virtualized import V
from torch._prims_common import check_contiguous_sizes_strides, is_expandable_to
from torch.utils._ordered_set import OrderedSet

from ..codegen.indexing import FLOAT_DTYPES
from ..codegen.matmul_tiling import plan_matmul
from ..codegen.resources import cube_capacity, vector_ub_capacity

_FLOAT32_EPS = torch.finfo(torch.float32).eps


def register_matmul_lowerings():
    from torch._inductor import lowering
    from torch_npu._inductor.lowering_patch import install_device_lowering_dispatch

    mm = torch.ops.aten.mm.default
    bmm = torch.ops.aten.bmm.default
    addmm = torch.ops.aten.addmm.default
    native_mm = lowering.fallback_handler(mm, add_to_fallback_set=False)
    native_bmm = lowering.fallback_handler(bmm, add_to_fallback_set=False)
    native_addmm = lowering.fallback_handler(addmm, add_to_fallback_set=False)

    def lower_mm(a, b):
        template = matmul_template(a, b)
        return native_mm(a, b) if template is None else template

    def lower_bmm(a, b):
        template = matmul_template(a, b)
        return native_bmm(a, b) if template is None else template

    def lower_addmm(bias, a, b, *, alpha=1, beta=1):
        template = matmul_template(a, b, bias=bias, alpha=alpha, beta=beta)
        if template is None:
            return native_addmm(bias, a, b, alpha=alpha, beta=beta)
        return template

    lowering.lowerings[mm] = lower_mm
    lowering.lowerings[bmm] = lower_bmm
    lowering.lowerings[addmm] = lower_addmm
    # torch_npu's dispatch keeps the CPU lowering while TileLang is active.
    install_device_lowering_dispatch((mm, bmm, addmm))


class TileLangMatmulBuffer(ir.TemplateBuffer):
    def __init__(
        self, plan, device, inputs, *, properties, prologue_inputs, addmm_scales
    ):
        super().__init__(
            layout=ir.FixedLayout(device, plan.dtype, list(plan.output_shape)),
            inputs=inputs,
            make_kernel_render=None,
            allowed_prologue_inps=prologue_inputs or None,
        )
        self.soc = getattr(properties, "name", "")
        # Fusion probes and final emission share the same device limits.
        self.plan = replace(plan, cube=cube_capacity(self.soc))
        self.l2_bytes = getattr(properties, "L2_cache_size", 0) or 0
        self.addmm_scales = addmm_scales
        if not prologue_inputs:
            self.allow_prologue_fusion = False

    @cached_property
    def ub_capacity_bytes(self) -> int | None:
        # Share the query across fusion probes and skip it for pure Cube.
        return vector_ub_capacity(self.soc)


def _fixed_storage_and_layout(value):
    value.realize()
    # A reshape or permutation over a lazy producer can become a
    # stride-only view once its underlying storage has been materialized.
    if isinstance(value.data, ir.PermuteView):
        view = value.data
        value = ir.PermuteView.create(view.data, view.dims)
    elif type(value.data) is ir.View:  # Exclude SliceView and other reindexings.
        view = value.data
        value = ir.View.create(view.data, view.get_size())
    storage, layout = ir.as_storage_and_layout(value, freeze=False)
    if isinstance(storage.get_layout(), ir.FlexibleLayout):
        storage.freeze_layout()
        storage, layout = ir.as_storage_and_layout(value, freeze=False)
    return storage, layout


def _has_zero_offset_storage(storage, dtype):
    layout = storage.get_layout()
    return (
        isinstance(layout, ir.FixedLayout)
        and layout.dtype == dtype
        and layout.offset == 0
        and V.graph.graph_input_storage_offsets.get(storage.get_name(), 0) == 0
    )


def _addmm_bias_view(bias, shape, dtype, device, m, n):
    if shape not in ((n,), (1, n), (m, n)):
        return None
    try:
        storage, layout = ir.as_storage_and_layout(bias, freeze=False)
    except NotImplementedError:
        return None
    if (
        not _has_zero_offset_storage(storage, dtype)
        or layout.offset != 0
        or not all(isinstance(value, (int, sympy.Integer)) for value in layout.stride)
    ):
        return None
    sizes = tuple(map(int, shape))
    strides = tuple(map(int, layout.stride))
    if not check_contiguous_sizes_strides(sizes, strides):
        return None
    shape = [n] if shape in ((n,), (1, n)) else [m, n]
    return ir.ReinterpretView(data=storage, layout=ir.FixedLayout(device, dtype, shape))


def matmul_template(a, b, *, bias=None, alpha=1, beta=1):
    device, dtype = a.get_device(), a.get_dtype()
    if (
        device != b.get_device()
        or dtype != b.get_dtype()
        or dtype not in FLOAT_DTYPES
        or not V.graph.is_inference
    ):
        return None

    addmm = bias is not None
    addmm_scales = None
    if addmm:
        if (
            bias.get_device() != device
            or bias.get_dtype() != dtype
            or type(alpha) not in (int, float)
            or type(beta) not in (int, float)
            or alpha == 0
        ):
            return None
        addmm_scales = (c_float(alpha).value, c_float(beta).value)
        # CANN's zero and one fast paths also match nearby coefficients.
        if any(
            not math.isfinite(narrow)
            or (
                original not in (0, 1)
                and min(abs(narrow), abs(narrow - 1)) <= _FLOAT32_EPS
            )
            for original, narrow in zip((alpha, beta), addmm_scales, strict=True)
        ):
            return None

    try:
        a_storage, a_layout = _fixed_storage_and_layout(a)
        b_storage, b_layout = _fixed_storage_and_layout(b)
    except NotImplementedError:
        return None

    if not all(
        _has_zero_offset_storage(storage, dtype) for storage in (a_storage, b_storage)
    ):
        return None

    properties = torch.npu.get_device_properties(device.index)
    plan = plan_matmul(
        a_layout.size,
        b_layout.size,
        lhs_stride=a_layout.stride,
        rhs_stride=b_layout.stride,
        dtype=dtype,
        max_blocks=properties.cube_core_num,
        max_vector_blocks=properties.vector_core_num if len(a_layout.size) == 3 else 0,
        lhs_offset=a_layout.offset,
        rhs_offset=b_layout.offset,
        same_storage=a_storage.get_name() == b_storage.get_name(),
    )
    if plan is None:
        return None
    if addmm and not plan.supports_epilogue:
        return None

    # Keep both physical views in the kernel ABI even when they share L1.
    rhs_layout = ir.FixedLayout(device, dtype, list(plan.rhs_storage_shape))
    inputs = [
        ir.ReinterpretView(data=a_storage, layout=a_layout),
        ir.ReinterpretView(data=b_storage, layout=rhs_layout),
    ]
    bias_view = None
    if addmm:
        shape = tuple(bias.get_size())
        if not all(isinstance(size, (int, sympy.Integer)) for size in shape):
            return None
        if not is_expandable_to(shape, (plan.m, plan.n)):
            return None
        if beta != 0:
            bias_view = _addmm_bias_view(bias, shape, dtype, device, plan.m, plan.n)
            if bias_view is None:
                return None
            inputs.append(bias_view)
            # Native unit-scale row bias behaves like the initial FP32 accumulator.
            # Even an FP32 add after the K reduction can round differently on
            # cancellation. Matrix residuals and scaled addmm have other semantics.
            if (
                config.emulate_precision_casts
                and dtype in (torch.float16, torch.bfloat16)
                and addmm_scales == (1, 1)
                and len(bias_view.get_size()) == 1
            ):
                plan = replace(plan, initialize_bias=True)
    prologue_inputs = OrderedSet()
    if a_storage.get_name() != b_storage.get_name():
        for slot, storage in enumerate((a_storage, b_storage)):
            if not plan.supports_prologue(slot):
                continue
            buffer = storage.data
            if (
                (bias_view is None or bias_view.get_name() != storage.get_name())
                and isinstance(buffer, ir.ComputedBuffer)
                and isinstance(buffer.data, ir.Pointwise)
            ):
                prologue_inputs.add(storage.get_name())
    return ir.TensorBox.create(
        TileLangMatmulBuffer(
            plan,
            device,
            inputs,
            properties=properties,
            prologue_inputs=prologue_inputs,
            addmm_scales=addmm_scales,
        )
    )
