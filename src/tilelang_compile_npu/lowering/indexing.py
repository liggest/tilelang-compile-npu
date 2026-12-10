"""Keep indirect tensor reads at the native NPU operator boundary."""

import torch


def register_index_lowerings():
    from torch._inductor import lowering
    from torch_npu._inductor.lowering_patch import install_device_lowering_dispatch

    index = torch.ops.aten.index.Tensor
    # The upstream lowering uses value-dependent addresses in its pointwise
    # loop. Keep the checked ATen operator so native NPU indexing retains its
    # broadcast, negative index and boolean mask semantics.
    lowering.lowerings[index] = lowering.fallback_handler(
        index, add_to_fallback_set=False
    )
    install_device_lowering_dispatch((index,))
