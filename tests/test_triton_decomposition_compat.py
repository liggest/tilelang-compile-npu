"""Inductor decomposition ownership across TileLang and Triton backend loads."""

import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch._inductor import config, decomposition

from tilelang_compile_npu.loader import register_backends
from tilelang_compile_npu.triton_decomposition_compat import (
    load_triton_backend,
    register_tilelang_decompositions,
)

aten = torch.ops.aten


@pytest.mark.parametrize("missing", [False, True])
def test_layer_norm_precision_policy_survives_backend_switches(monkeypatch, missing):
    import torch_npu._inductor  # noqa: F401

    def upstream(*args):
        return "upstream"

    op = aten.native_layer_norm.default
    monkeypatch.setattr(decomposition, "_native_layer_norm", upstream)
    monkeypatch.setattr(
        decomposition, "decompositions", {} if missing else {op: upstream}
    )
    register_tilelang_decompositions()
    registered = decomposition.decompositions[op]
    register_tilelang_decompositions()
    assert decomposition.decompositions[op] is registered

    def call(device, dtype):
        x = SimpleNamespace(device=torch.device(device), dtype=dtype)
        return registered(x, [768], None, None, 1e-5)

    original = NotImplemented if missing else "upstream"
    monkeypatch.setenv("TORCHINDUCTOR_NPU_BACKEND", "tilelang")
    with config.patch(emulate_precision_casts=False):
        assert call("npu", torch.float16) == "upstream"
    with config.patch(emulate_precision_casts=True):
        assert call("npu", torch.float16) is NotImplemented
        assert call("npu", torch.bfloat16) is NotImplemented
        assert call("npu", torch.float32) == "upstream"
        assert call("cpu", torch.float16) == original
        monkeypatch.setenv("TORCHINDUCTOR_NPU_BACKEND", "default")
        assert call("npu", torch.float16) == original


def test_triton_reload_replaces_only_its_own_erfc_decomposition(monkeypatch):
    import torch_npu._inductor as npu_inductor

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
    register_backends()
    loaders["default"]()
    assert seen == [(None, None)]
    assert table[erfc] is table[erfc_out] is replacement

    table[erfc_out] = user_decomposition
    loaders["default"]()
    assert seen[-1] == (replacement, user_decomposition)
    assert table[erfc_out] is user_decomposition


@pytest.mark.parametrize("fail", [False, True])
def test_switch_removes_only_tilelang_entries(monkeypatch, fail):
    import torch_npu._inductor as npu_inductor

    def triton(x):
        return "triton"

    triton.__module__ = "torch_npu._inductor.decomposition"
    triton.__qualname__ = "_register_triton_decompositions.<locals>.expm1"
    user = object()
    gelu, expm1, matmul = aten.gelu.default, aten.expm1.default, aten.matmul.default
    table = {expm1: triton, matmul: user}
    monkeypatch.setattr(decomposition, "decompositions", table)
    monkeypatch.setenv("TORCHINDUCTOR_NPU_BACKEND", "tilelang")
    register_tilelang_decompositions()
    assert table[matmul] is user
    cpu = SimpleNamespace(device=torch.device("cpu"))
    npu = SimpleNamespace(device=torch.device("npu"))
    assert table[gelu](cpu) is NotImplemented
    assert table[expm1](cpu) == "triton"
    assert table[expm1](npu) is NotImplemented

    # A later registration must survive removal of the TileLang dispatchers.
    table[aten.addmm.default] = user
    installed = table.copy()
    assert decomposition.select_decomp_table()[expm1] is installed[expm1]

    def reload():
        assert table == {expm1: triton, matmul: user, aten.addmm.default: user}
        assert decomposition.select_decomp_table().get(expm1) is triton
        if fail:
            raise RuntimeError("reload failed")

    monkeypatch.setattr(npu_inductor, "_load_triton_backend", reload)
    monkeypatch.setenv("TORCHINDUCTOR_NPU_BACKEND", "default")
    assert installed[expm1](npu) == "triton"
    if fail:
        with pytest.raises(RuntimeError, match="reload failed"):
            load_triton_backend()
        assert table == installed
    else:
        load_triton_backend()
        assert gelu not in table and table[expm1] is triton


@pytest.mark.skipif(find_spec("triton") is None, reason="requires Triton-Ascend")
@pytest.mark.parametrize("fast_gelu", ["0", "1"])
def test_real_triton_graph_restored_after_switch(fast_gelu):
    # Use a clean interpreter so the first graph predates even tlcn.install().
    env = os.environ.copy()
    env.pop("TORCHINDUCTOR_NPU_BACKEND", None)
    env["TORCHINDUCTOR_ENABLE_FAST_GELU"] = fast_gelu
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve())],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout


def _check_switch():
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx
    from torch_npu.utils._dynamo import _NpuBackendScope

    import tilelang_compile_npu as tlcn

    def model(x):
        return (
            torch.nn.functional.gelu(x),
            torch.expm1(x),
            torch.nn.functional.layer_norm(x, [64]),
            torch.addmm(x, x[:, :1], x[:1, :]),
        )

    def trace(backend):
        mode = FakeTensorMode()
        x = FakeTensor(mode, torch.empty(32, 64, device="meta"), torch.device("npu:0"))
        with _NpuBackendScope(backend), mode, torch.inference_mode():
            table = decomposition.select_decomp_table()
            gm = make_fx(model, decomposition_table=table, tracing_mode="fake")(x)
            return gm.code, {
                n.target for n in gm.graph.nodes if n.op == "call_function"
            }

    original, original_ops = trace("default")
    assert aten.exp.default in original_ops and aten.expm1.default not in original_ops
    native_matmul = decomposition.decompositions[aten.matmul.default]
    for _ in range(2):
        tlcn.install()
        _, ops = trace("tilelang")
        assert {aten.erf.default, aten.expm1.default, aten.var_mean.correction} <= ops
        assert ops.isdisjoint(
            {aten.gelu.default, aten.native_layer_norm.default, aten.addmm.default}
        )
        assert decomposition.decompositions[aten.matmul.default] is not native_matmul
        restored, _ = trace("default")
        assert restored == original
        assert decomposition.decompositions[aten.matmul.default] is native_matmul


if __name__ == "__main__":
    _check_switch()
