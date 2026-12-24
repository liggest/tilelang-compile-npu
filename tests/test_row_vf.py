"""Check per-phase SIMD pressure and the loop selected for short rows."""

import re

import pytest
import torch
from test_fusion import tilelang_graph
from test_row_fusion import check_both_targets

from tilelang_compile_npu.codegen.resources import VFPressure
from tilelang_compile_npu.codegen.row import TileLangRowKernel


def emit_phase(fn, *inputs):
    with tilelang_graph(fn, inputs) as (_, scheduler):
        (node,) = scheduler.nodes
        kernel = TileLangRowKernel(node.get_nodes(), max_blocks=8)
        (phase,) = kernel.plan().phases
        return phase, kernel.codegen()


def test_long_chain_releases_temporaries_before_the_next_chunk():
    def model(x):
        for _ in range(12):
            x = torch.relu(x + 0.125)
        return x.sum(-1)

    phase, source = emit_phase(model, torch.empty(13, 256))
    # Only the input and output of one instruction overlap in the chain.
    assert phase.pressure == VFPressure(vectors=2, masks=1)
    assert phase.pressure.peak(4, reduction=True) == (10, 5)
    assert phase.unroll and "for chunk in T.unroll(4)" in source


def test_live_inputs_can_limit_unrolling_before_the_width_limit():
    def model(x, a, b, c, d, e, f, g, h):
        total = a + b + c + d + e + f + g + h
        # Keep each original load live beyond the partial sums.
        return (total * x + a * b + c * d + e * f + g * h).sum(-1)

    phase, source = emit_phase(model, *(torch.empty(13, 256) for _ in range(9)))
    vectors, masks = phase.pressure.peak(4, reduction=True)
    assert vectors > 32 and masks == 5
    assert not phase.unroll and "for chunk in T.serial(4)" in source


def test_fma_reuse_estimate_does_not_relax_the_unroll_limit():
    def model(x, y, z, a, b, c):
        val = x + a + b + c
        f = torch.ops.prims.fma.default(val, y, z)
        return (f * val + a + b + c).sum(-1)

    phase, source = emit_phase(model, *(torch.empty(17, 256) for _ in range(6)))
    assert phase.pressure.protected_copies == 0
    assert phase.pressure.peak(4, reduction=True) == (34, 5)
    assert phase.pressure.peak(4, reduction=True, assume_reuse=True) == (30, 5)
    assert not phase.unroll and "for chunk in T.serial(4)" in source


def masked_sum(x):
    return torch.where(x > 0, x, -x).sum(-1)


@pytest.mark.parametrize("width, unroll", [(192, True), (251, False)])
def test_mask_pressure_includes_comparison_tail_and_reduction_mask(width, unroll):
    phase, _ = emit_phase(masked_sum, torch.empty(13, width))
    assert phase.pressure == VFPressure(vectors=3, masks=2)
    assert phase.pressure.peak(phase.chunks, reduction=True) == (
        3 * phase.chunks + 2,
        2 * phase.chunks + 1,
    )
    assert phase.unroll == unroll


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_rounding_and_widening_registers_are_tracked(dtype):
    def model(x):
        rounded = (x + 0.1).to(dtype)
        return (x * rounded.float()).sum(-1)

    phase, source = emit_phase(model, torch.empty(13, 256))
    storage = str(dtype).removeprefix("torch.")
    (name,) = re.findall(
        rf'(\w+) = T\.simd\.vcvt\(\w+, "{storage}", mask=mask, sat=False\)', source
    )
    assert f'T.simd.vcvt({name}, "float32")' in source
    # The original x remains live through both conversions.
    assert phase.pressure == VFPressure(vectors=3, masks=1)


@pytest.mark.npu
def test_masked_short_row_uses_serial_chunks_on_both_targets(tmp_path, monkeypatch):
    x = (torch.arange(13 * 251, dtype=torch.float32) % 37 - 17).view(13, 251)
    check_both_targets(masked_sum, (x,), tmp_path, monkeypatch)
    for target in ("ascend", "pto"):
        source = (tmp_path / f"{target}_kernel.py").read_text()
        assert "for chunk in T.serial(4)" in source
