"""Register TileLang lowering functions for Inductor's NPU device dispatch."""

import torch

from .matmul import matmul_template
from .vector import register_vector_lowerings


def register_lowerings():
    from torch._inductor import lowering
    from torch_npu._inductor.lowering_patch import install_device_lowering_dispatch

    mm = torch.ops.aten.mm.default
    native_mm = lowering.fallback_handler(mm, add_to_fallback_set=False)

    def lower_mm(a, b):
        template = matmul_template(a, b)
        return native_mm(a, b) if template is None else template

    lowering.lowerings[mm] = lower_mm
    # torch_npu's dispatch keeps the CPU lowering while TileLang is active.
    install_device_lowering_dispatch((mm,))
    register_vector_lowerings()
