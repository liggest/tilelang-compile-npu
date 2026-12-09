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

    assert set(config.get_config_copy()) - original_options <= {
        "tilelang_options",
        "tilelang_dump_dir",
    }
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
    monkeypatch.setattr(
        common,
        "custom_backend_codegen_configs",
        common.custom_backend_codegen_configs.copy(),
    )
    native_config = common.get_custom_backend_config_for_device("npu")
    if hasattr(cpp_utils, "DEVICE_TO_ATEN"):
        monkeypatch.setattr(
            cpp_utils, "DEVICE_TO_ATEN", cpp_utils.DEVICE_TO_ATEN.copy()
        )
    monkeypatch.setattr(scheduler, "has_triton", lambda: False)
    monkeypatch.setattr(_triton, "has_triton", lambda: False)
    monkeypatch.setattr(
        _InductorNpuRegistry, "_loaded_backend", _InductorNpuRegistry._loaded_backend
    )
    monkeypatch.setenv("TORCHINDUCTOR_NPU_BACKEND", "tilelang")

    npu_inductor._load_backend()
    assert common.get_scheduling_for_device("npu") is TileLangScheduling
    assert common.get_wrapper_codegen_for_device("npu", False) is TileLangWrapperCodeGen
    if hasattr(cpp_utils, "DEVICE_TO_ATEN"):
        assert cpp_utils.DEVICE_TO_ATEN["npu"] == "at::kPrivateUse1"
    if native_config is not None:
        assert common.get_custom_backend_config_for_device("npu") is native_config
    assert scheduler.has_triton()
    monkeypatch.setenv("TORCHINDUCTOR_NPU_BACKEND", "default")
    assert not scheduler.has_triton()
    monkeypatch.setattr(_triton, "has_triton", lambda: True)
    assert scheduler.has_triton()


def test_triton_reload_replaces_only_its_own_erfc_decomposition(monkeypatch):
    import torch_npu._inductor as npu_inductor
    from torch._inductor import decomposition

    from tilelang_compile_npu.loader import install_triton_reload_workaround

    erfc = torch.ops.aten.erfc.default
    erfc_out = torch.ops.aten.erfc.out

    def stale(x):
        return x

    stale.__module__ = "torch_npu._inductor.decomposition"
    stale.__qualname__ = "_register_triton_decompositions.<locals>.erfc"

    def user_decomposition(x):
        return x

    def replacement(x):
        return x

    seen = []
    table = {erfc: stale, erfc_out: stale}
    monkeypatch.setattr(decomposition, "decompositions", table)

    def native_loader():
        seen.append((table.get(erfc), table.get(erfc_out)))
        table.setdefault(erfc, replacement)
        table.setdefault(erfc_out, replacement)

    loaders = {"default": native_loader}
    monkeypatch.setattr(npu_inductor, "_load_triton_backend", native_loader)
    monkeypatch.setattr(npu_inductor, "_BACKEND_LOADERS", loaders)
    install_triton_reload_workaround(npu_inductor)
    loaders["default"]()
    assert seen == [(None, None)]
    assert table[erfc] is table[erfc_out] is replacement

    table[erfc_out] = user_decomposition
    loaders["default"]()
    assert seen[-1] == (replacement, user_decomposition)
    assert table[erfc_out] is user_decomposition


def test_install_leaves_newer_native_loader_intact(monkeypatch):
    import torch_npu
    from torch_npu import _inductor as npu_inductor

    native = npu_inductor._load_triton_backend
    loaders = {"default": native}
    monkeypatch.setattr(torch_npu, "__version__", "2.15.0")
    monkeypatch.setattr(npu_inductor, "_BACKEND_LOADERS", loaders)

    tlcn.install()

    assert loaders["default"] is native
    assert "tilelang" in loaders


def test_options_are_per_compile_and_restore_after_scope():
    from torch._inductor.codegen import common

    from tilelang_compile_npu.scheduling import TileLangScheduling

    tlcn.install()
    default = config.get_config_copy()
    requested = {
        "npu_backend": "tilelang",
        "tilelang_dump_dir": "codegen",
        "tilelang_options": {
            "target": "pto",
            "execution_backend": "tvm_ffi",
            "pass_configs": {"custom.pass": True},
            "compile_flags": ["-O2"],
        },
    }
    wrapper = torch._TorchCompileInductorWrapper(None, requested, False)
    patch_options = getattr(common, "patch_compile_options", config.patch)
    with patch_options(wrapper.config):
        pto = TileLangScheduling(None)
        assert config.tilelang_dump_dir == "codegen"
    ascend = TileLangScheduling(None)

    assert pto.compile_options == requested["tilelang_options"]
    assert ascend.compile_options == {
        "target": "ascend",
        "execution_backend": "tvm_ffi",
    }
    assert config.tilelang_options == default["tilelang_options"]
    assert config.tilelang_dump_dir == default["tilelang_dump_dir"]

    other = torch._TorchCompileInductorWrapper(
        None,
        {"npu_backend": "tilelang", "tilelang_options": {"target": "ascend"}},
        False,
    )
    assert other != wrapper  # Dynamo's compiler identity includes the options.
