"""Keep concatenations at a native NPU layout boundary."""

import torch


def register_concat_lowering():
    from torch._inductor import lowering
    from torch_npu._inductor.lowering_patch import install_device_lowering_dispatch

    cat = torch.ops.aten.cat.default
    # Inductor's concat strategies require masked reads or writes to aliased
    # slices. Materialize with the native NPU operator before TileLang codegen.
    lowering.lowerings[cat] = lowering.fallback_handler(cat, add_to_fallback_set=False)
    install_device_lowering_dispatch((cat,))
