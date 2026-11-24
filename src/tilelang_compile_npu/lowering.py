"""Keep the demo's matrix multiply on Inductor's native extern path."""


def register_extern_lowerings():
    import torch
    from torch._inductor import lowering
    from torch_npu._inductor.lowering_patch import install_device_lowering_dispatch

    # The native NPU loader restores its lowering baseline before each backend
    # switch. Device dispatch also preserves CPU lowering while TileLang is active.
    # Avoid Torch's tuned_mm: with Triton installed, torch_npu's autotune selector
    # currently lacks its best_config_future argument. MM is an extern here.
    mm = torch.ops.aten.mm.default
    lowering.lowerings[mm] = lowering.fallback_handler(mm, add_to_fallback_set=False)
    install_device_lowering_dispatch((mm,))
