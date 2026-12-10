"""Exercise native concat and its boundary with generated TileLang kernels."""

from types import SimpleNamespace

import pytest
import torch
from torch._inductor import config, lowering
from torch._inductor.utils import run_and_get_code

import tilelang_compile_npu as tlcn
from tilelang_compile_npu.lowering.concat import register_concat_lowering


def test_concat_dispatch_preserves_cpu_lowering(monkeypatch):
    from torch_npu._inductor.lowering_patch import capture_lowering_baseline

    cat = torch.ops.aten.cat.default
    baseline = capture_lowering_baseline()
    active = lowering.lowerings.copy()
    monkeypatch.setattr(lowering, "lowerings", active)
    monkeypatch.setitem(
        baseline.lowerings_copy, cat, lambda inputs, dim=0: ("upstream", inputs, dim)
    )

    def fallback(op, add_to_fallback_set):
        assert op is cat
        assert not add_to_fallback_set
        return lambda inputs, dim=0: ("native", inputs, dim)

    monkeypatch.setattr(lowering, "fallback_handler", fallback)
    register_concat_lowering()

    cpu = [SimpleNamespace(get_device=lambda: torch.device("cpu"))]
    npu = [SimpleNamespace(get_device=lambda: torch.device("npu"))]
    assert active[cat](cpu, dim=-1) == ("upstream", cpu, -1)
    assert active[cat](npu, dim=-1) == ("native", npu, -1)


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("reuse_producer", [False, True])
def test_concat_between_tilelang_kernels(target, reuse_producer):
    def model(a, b):
        left = a.relu()
        joined = torch.cat((left, b.relu()), dim=-1).relu()
        return (joined, left + 1) if reuse_producer else joined

    tlcn.install()
    a = torch.randn(17, 65, dtype=torch.float16, device="npu")
    b = torch.randn(17, 33, dtype=torch.float32, device="npu")
    with config.patch(force_disable_caches=True), torch.inference_mode():
        expected = model(a, b)
        compiled = torch.compile(
            model,
            backend="inductor",
            fullgraph=True,
            dynamic=False,
            options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
        )
        actual, wrappers = run_and_get_code(compiled, a, b)
    torch.npu.synchronize()
    torch.testing.assert_close(actual, expected)
    joined = actual[0] if reuse_producer else actual
    assert joined.shape == (17, 98)
    assert joined.dtype == torch.float32
    assert any("torch.ops.aten.cat.default(" in code for code in wrappers), wrappers
    assert any("_tlcn_compile_kernel" in code for code in wrappers), wrappers
