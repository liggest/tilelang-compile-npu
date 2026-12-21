"""Explicit registration and Inductor-scoped TileLang compile options."""

import importlib

import pytest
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


@pytest.mark.parametrize(
    "backend,emulate,device,marked,expected",
    [
        ("tilelang", True, "npu:0", True, True),
        ("tilelang", True, "npu:0", False, False),
        ("tilelang", True, "cpu", True, False),
        ("tilelang", False, "npu:0", True, False),
        ("default", True, "npu:0", True, False),
    ],
)
def test_view_folding_precision(
    monkeypatch, backend, emulate, device, marked, expected
):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx
    from torch_npu._inductor.fx_passes import ascend_custom_passes as passes

    from tilelang_compile_npu.loader import _patch_view_folding

    original = passes.ascend_graph_pass.fold_sink_view
    group = [original]
    monkeypatch.setitem(
        passes.ASCEND_CUSTOME_PASS_REGISTER, passes.PassType.POST, {0: group}
    )
    _patch_view_folding()
    (fold,) = group
    _patch_view_folding()
    assert group == [fold]
    monkeypatch.setenv("TORCHINDUCTOR_NPU_BACKEND", backend)
    barrier = "low_precision_pointwise_barrier"
    with FakeTensorMode(), config.patch(emulate_precision_casts=emulate):
        x = torch.empty(2, 3, 4, device=device, dtype=torch.bfloat16)
        # Exercise both rewrites in torch_npu on the same graph.
        gm = make_fx(lambda a: (a.view(6, 4) + 2.0, a.view(3, 8).relu()))(x)
        output = next(node for node in gm.graph.nodes if node.op == "output")
        old_nodes = output.args[0]
        for node in old_nodes:
            if marked:
                node.meta[barrier] = True
            else:
                node.meta.pop(barrier, None)
        fold(gm.graph)
        gm.graph.lint()
        for old, view in zip(old_nodes, output.args[0], strict=True):
            assert view.target == torch.ops.aten.view.default
            assert barrier not in view.meta
            replacement = view.args[0]
            assert replacement.target == old.target
            assert replacement.meta["val"].shape == x.shape
            assert replacement.meta.get(barrier, False) is expected
        assert not gm._replace_hooks
        assert not gm._create_node_hooks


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
