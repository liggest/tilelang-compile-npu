"""Register TileLang code generation with Inductor's NPU backend."""


def load_tilelang_backend() -> None:
    from torch._inductor import scheduler
    from torch._inductor.codegen.common import register_backend_for_device
    from torch_npu._compat.inductor import patch_device_to_aten

    from .lowering import register_extern_lowerings
    from .scheduling import TileLangScheduling
    from .wrapper import TileLangWrapperCodeGen

    # torch_npu registers device interfaces/overrides during _inductor import.
    # Reuse its PyTorch 2.14 NPU -> PrivateUse1 mapping as well.
    patch_device_to_aten()
    register_extern_lowerings()

    # torch_npu adds NPU to GPU_TYPES. Scheduler.create_backend then requires
    # has_triton() even for a non-Triton scheduling backend (scheduler.py:9305).
    # Only the active TileLang backend bypasses this gate; other backends
    # still use the native Triton availability probe.
    scheduler.has_triton = _has_triton_or_tilelang
    register_backend_for_device(
        "npu",
        TileLangScheduling,
        TileLangWrapperCodeGen,
    )


def _has_triton_or_tilelang():
    from torch.utils._triton import has_triton
    from torch_npu._inductor import _get_backend

    return _get_backend() == "tilelang" or has_triton()
