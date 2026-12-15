"""Check that native Vector boundaries preserve CPU and other dtype lowerings."""

from types import SimpleNamespace

import torch
from torch._inductor import config, ir, lowering

from tilelang_compile_npu.lowering.vector import register_vector_lowerings


def test_vector_dispatch_preserves_other_lowerings(monkeypatch):
    from torch_npu._inductor.lowering_patch import capture_lowering_baseline

    convert = torch.ops.prims.convert_element_type.default
    aten = torch.ops.aten
    unary_ops = (aten.log2.default, aten.ceil.default, aten.exp2.default)
    baseline = capture_lowering_baseline()
    active = lowering.lowerings.copy()
    monkeypatch.setattr(lowering, "lowerings", active)

    def upstream(*args):
        return "upstream"

    def fallback(op, add_to_fallback_set):
        assert not add_to_fallback_set
        return lambda *args, **kwargs: op

    for op in (convert, *unary_ops):
        monkeypatch.setitem(baseline.lowerings_copy, op, upstream)
        monkeypatch.setitem(active, op, upstream)
    monkeypatch.setattr(lowering, "fallback_handler", fallback)
    register_vector_lowerings()

    def tensor(dtype, device="npu", data=None):
        return SimpleNamespace(
            get_dtype=lambda: dtype, get_device=lambda: torch.device(device), data=data
        )

    fp8, fp32 = torch.float8_e4m3fn, torch.float32
    assert active[convert](tensor(fp8), fp32) == aten._to_copy.default
    assert active[convert](tensor(fp32), fp8) == aten._to_copy.default
    assert active[convert](tensor(fp8, "cpu"), fp32) == "upstream"
    assert active[convert](tensor(torch.uint8), fp32) == "upstream"
    assert active[convert](tensor(torch.float8_e8m0fnu), fp32) == "upstream"
    e8m0 = tensor(torch.float8_e8m0fnu)
    raw_bytes = tensor(
        torch.uint8, data=ir.DtypeView(data=e8m0, target_dtype=torch.uint8)
    )
    assert active[convert](raw_bytes, fp32) == aten._to_copy.default
    for op in unary_ops:
        assert active[op](tensor(fp32)) == op
        assert active[op](tensor(torch.bfloat16)) == "upstream"
        assert active[op](tensor(fp32, "cpu")) == "upstream"


def test_short_row_unrolling_is_disabled_only_in_npu_lowerings(monkeypatch):
    from torch_npu._inductor.lowering_patch import capture_lowering_baseline

    baseline = capture_lowering_baseline()
    active = lowering.lowerings.copy()
    monkeypatch.setattr(lowering, "lowerings", active)
    aten = torch.ops.aten
    ops = (aten.amin.default, aten.amax.default, aten.sum.dim_IntList, aten.mean.dim)

    def upstream(x):
        return config.unroll_reductions_threshold

    for op in ops:
        monkeypatch.setitem(baseline.lowerings_copy, op, upstream)
        active[op] = upstream
    register_vector_lowerings()
    with config.patch(unroll_reductions_threshold=8):
        for op in ops:
            assert (
                active[op](SimpleNamespace(get_device=lambda: torch.device("npu"))) == 0
            )
            assert (
                active[op](SimpleNamespace(get_device=lambda: torch.device("cpu"))) == 8
            )
            assert config.unroll_reductions_threshold == 8
