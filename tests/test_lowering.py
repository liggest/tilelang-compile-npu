"""The explicit MM extern belongs to NPU TileLang, preserving native switching."""

from types import SimpleNamespace

import torch
from torch._inductor import lowering

from tilelang_compile_npu.lowering import register_extern_lowerings


def test_mm_dispatch_preserves_cpu_lowering(monkeypatch):
    from torch_npu._inductor.lowering_patch import capture_lowering_baseline

    mm = torch.ops.aten.mm.default
    baseline = capture_lowering_baseline()

    def cpu_handler(left, right):
        return "original", left, right

    def extern_handler(left, right):
        return "extern", left, right

    active = lowering.lowerings.copy()
    monkeypatch.setattr(lowering, "lowerings", active)
    monkeypatch.setitem(baseline.lowerings_copy, mm, cpu_handler)
    monkeypatch.setattr(
        lowering,
        "fallback_handler",
        lambda op, add_to_fallback_set: extern_handler,
    )
    register_extern_lowerings()
    cpu = SimpleNamespace(get_device=lambda: torch.device("cpu"))
    npu = SimpleNamespace(get_device=lambda: torch.device("npu:0"))
    assert active[mm](cpu, cpu) == ("original", cpu, cpu)
    assert active[mm](npu, npu) == ("extern", npu, npu)
