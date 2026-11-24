"""Explicit registration and Inductor-scoped TileLang compile options."""

import importlib

import torch
from torch._inductor import config

import tilelang_compile_npu as tlcn


def test_install_is_explicit_and_idempotent(monkeypatch):
    import torch_npu._inductor as npu_inductor
    from torch._inductor.codegen import common

    loaders = {
        k: v for k, v in npu_inductor._BACKEND_LOADERS.items() if k != "tilelang"
    }
    monkeypatch.setattr(npu_inductor, "_BACKEND_LOADERS", loaders)
    sentinel = object()
    monkeypatch.setattr(common, "device_codegens", {"npu": sentinel})
    importlib.reload(tlcn)
    assert "tilelang" not in loaders

    from torch._inductor import config

    original_options = set(config.get_config_copy())
    tlcn.install()
    first = loaders.copy()
    tlcn.install()
    from tilelang_compile_npu.loader import load_tilelang_backend

    assert set(config.get_config_copy()) - original_options <= {"tilelang_options"}
    assert loaders == first
    assert loaders["tilelang"] is load_tilelang_backend
    assert "tilelang_pto" not in loaders
    assert common.device_codegens["npu"] is sentinel


def test_native_loader_registers_codegen(monkeypatch):
    import torch._inductor.scheduler as scheduler
    import torch_npu._inductor as npu_inductor
    from torch._inductor.codegen import common, cpp_utils
    from torch.utils import _triton
    from torch_npu.utils._dynamo import _InductorNpuRegistry

    from tilelang_compile_npu.scheduling import TileLangScheduling
    from tilelang_compile_npu.wrapper import TileLangWrapperCodeGen

    tlcn.install()
    monkeypatch.setattr(common, "device_codegens", common.device_codegens.copy())
    monkeypatch.setattr(
        common, "custom_backend_passes", common.custom_backend_passes.copy()
    )
    monkeypatch.setattr(cpp_utils, "DEVICE_TO_ATEN", cpp_utils.DEVICE_TO_ATEN.copy())
    monkeypatch.setattr(scheduler, "has_triton", lambda: False)
    monkeypatch.setattr(_triton, "has_triton", lambda: False)
    monkeypatch.setattr(
        _InductorNpuRegistry, "_loaded_backend", _InductorNpuRegistry._loaded_backend
    )
    monkeypatch.setenv("TORCHINDUCTOR_NPU_BACKEND", "tilelang")

    npu_inductor._load_backend()
    assert common.get_scheduling_for_device("npu") is TileLangScheduling
    assert common.get_wrapper_codegen_for_device("npu", False) is TileLangWrapperCodeGen
    assert cpp_utils.DEVICE_TO_ATEN["npu"] == "at::kPrivateUse1"
    assert scheduler.has_triton()
    monkeypatch.setenv("TORCHINDUCTOR_NPU_BACKEND", "default")
    assert not scheduler.has_triton()
    monkeypatch.setattr(_triton, "has_triton", lambda: True)
    assert scheduler.has_triton()


def test_options_are_per_compile_and_restore_after_scope():
    from tilelang_compile_npu.scheduling import TileLangScheduling

    tlcn.install()
    default = config.get_config_copy()
    requested = {
        "npu_backend": "tilelang",
        "tilelang_options": {
            "target": "pto",
            "execution_backend": "tvm_ffi",
            "pass_configs": {"custom.pass": True},
            "compile_flags": ["-O2"],
        },
    }
    wrapper = torch._TorchCompileInductorWrapper(None, requested, False)
    with config.patch(wrapper.config):
        pto = TileLangScheduling(None)
    ascend = TileLangScheduling(None)

    assert pto.compile_options == requested["tilelang_options"]
    assert ascend.compile_options == {
        "target": "ascend",
        "execution_backend": "tvm_ffi",
    }
    assert config.tilelang_options == default["tilelang_options"]

    other = torch._TorchCompileInductorWrapper(
        None,
        {"npu_backend": "tilelang", "tilelang_options": {"target": "ascend"}},
        False,
    )
    assert other != wrapper  # Dynamo's compiler identity includes the options.
