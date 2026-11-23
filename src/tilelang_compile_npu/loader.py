"""Register TileLang code generation with Inductor's NPU backend."""


def load_tilelang_backend() -> None:
    from torch._inductor import scheduler
    from torch._inductor.codegen.common import register_backend_for_device
    from torch_npu._compat.inductor import patch_device_to_aten

    from .scheduling import TileLangScheduling
    from .wrapper import TileLangWrapperCodeGen

    # torch_npu registers device interfaces/overrides during _inductor import.
    # Reuse its PyTorch 2.14 NPU -> PrivateUse1 mapping as well.
    patch_device_to_aten()

    # torch_npu adds NPU to GPU_TYPES. Scheduler.create_backend then requires
    # has_triton() even for a non-Triton scheduling backend (scheduler.py:9305).
    # This is an availability gate; TileLang does not need the Triton package.
    scheduler.has_triton = lambda: True
    register_backend_for_device(
        "npu",
        TileLangScheduling,
        TileLangWrapperCodeGen,
    )
