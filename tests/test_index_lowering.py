"""Exercise the native NPU boundary for advanced reads in TileLang graphs."""

from types import SimpleNamespace

import pytest
import torch
from torch._inductor import config, lowering
from torch._inductor.utils import run_and_get_code

import tilelang_compile_npu as tlcn
from tilelang_compile_npu.lowering.indexing import register_index_lowerings


def test_index_dispatch_preserves_upstream_and_native_arguments(monkeypatch):
    from torch_npu._inductor.lowering_patch import capture_lowering_baseline

    index = torch.ops.aten.index.Tensor
    baseline = capture_lowering_baseline()
    active = lowering.lowerings.copy()
    monkeypatch.setattr(lowering, "lowerings", active)

    def upstream(*args):
        return "upstream", args

    def fallback(op, add_to_fallback_set):
        assert op is index
        assert not add_to_fallback_set
        return lambda *args: ("native", args)

    monkeypatch.setitem(baseline.lowerings_copy, index, upstream)
    monkeypatch.setattr(lowering, "fallback_handler", fallback)
    register_index_lowerings()

    def tensor(device, dtype=torch.float32):
        return SimpleNamespace(get_device=lambda: torch.device(device), dtype=dtype)

    cpu_args = (tensor("cpu"), [tensor("cpu", torch.int64)])
    assert active[index](*cpu_args) == ("upstream", cpu_args)
    for indices in (
        [tensor("npu", torch.int64), None, tensor("npu", torch.int64)],
        [None, tensor("npu", torch.bool)],
    ):
        npu_args = (tensor("npu"), indices)
        assert active[index](*npu_args) == ("native", npu_args)


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_tensor_index_with_broadcast_indices_and_pointwise_consumer(target):
    def model(x, first, last):
        return (x[first, :, last] + 0.25).relu()

    tlcn.install()
    inputs = (
        torch.arange(-168, 168, dtype=torch.float32, device="npu").view(6, 7, 8),
        torch.tensor([[-1], [2]], device="npu"),
        torch.tensor([[1, -3, 6]], device="npu"),
    )
    compiled = torch.compile(
        model,
        backend="inductor",
        fullgraph=True,
        dynamic=False,
        options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
    )
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        expected = model(*inputs)
        result, wrappers = run_and_get_code(compiled, *inputs)
        torch.npu.synchronize()
    torch.testing.assert_close(result.cpu(), expected.cpu(), rtol=0, atol=0)
    (wrapper,) = wrappers
    assert "torch.ops.aten.index.Tensor(" in wrapper
    assert "_tlcn_compile_kernel" in wrapper
