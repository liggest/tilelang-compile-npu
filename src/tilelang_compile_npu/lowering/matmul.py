"""Lower supported NPU matrix multiplies to a standalone Cube template."""

import torch
from torch._inductor import ir
from torch._inductor.virtualized import V

from ..codegen.matmul import plan_matmul


class TileLangMatmulBuffer(ir.TemplateBuffer):
    def __init__(self, plan, device, inputs):
        super().__init__(
            layout=ir.FixedLayout(device, plan.dtype, [plan.m, plan.n]),
            inputs=inputs,
            make_kernel_render=None,
        )
        self.plan = plan
        self.allow_epilogue_fusion = False
        self.allow_prologue_fusion = False


def _fixed_storage_and_layout(value):
    value.realize()
    if isinstance(value.data, ir.PermuteView):
        # A permutation of a lazy producer can become a stride-only view
        # after its underlying storage is materialized.
        view = value.data
        value = ir.PermuteView.create(view.data, view.dims)
    storage, layout = ir.as_storage_and_layout(value, freeze=False)
    if isinstance(storage.get_layout(), ir.FlexibleLayout):
        storage.freeze_layout()
        storage, layout = ir.as_storage_and_layout(value, freeze=False)
    return storage, layout


def matmul_template(a, b):
    device, dtype = a.get_device(), a.get_dtype()
    if (
        device != b.get_device()
        or dtype != b.get_dtype()
        or dtype not in (torch.float16, torch.bfloat16)
        or not V.graph.is_inference
    ):
        return None

    try:
        a_storage, a_layout = _fixed_storage_and_layout(a)
        b_storage, b_layout = _fixed_storage_and_layout(b)
    except NotImplementedError:
        return None

    for storage in (a_storage, b_storage):
        storage_layout = storage.get_layout()
        if (
            not isinstance(storage_layout, ir.FixedLayout)
            or storage_layout.dtype != dtype
            or storage_layout.offset != 0
            or V.graph.graph_input_storage_offsets.get(storage.get_name(), 0) != 0
        ):
            return None

    plan = plan_matmul(
        a_layout.size,
        b_layout.size,
        lhs_stride=a_layout.stride,
        rhs_stride=b_layout.stride,
        dtype=dtype,
        max_blocks=torch.npu.get_device_properties(device.index).cube_core_num,
        lhs_offset=a_layout.offset,
        rhs_offset=b_layout.offset,
    )
    if plan is None:
        return None

    # Both admitted RHS layouts occupy the same dense physical range the
    # template reads. Build the physical view without introducing an IR copy.
    rhs_layout = ir.FixedLayout(device, dtype, list(plan.rhs_storage_shape))
    inputs = [
        ir.ReinterpretView(data=a_storage, layout=a_layout),
        ir.ReinterpretView(data=b_storage, layout=rhs_layout),
    ]
    return ir.TensorBox.create(TileLangMatmulBuffer(plan, device, inputs))
