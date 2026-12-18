"""Check row batching, invariant inputs and private statistics."""

import pytest
import torch
from test_candidate_codegen import _capture_candidates, _compile_expr
from test_fusion import native_graph
from test_row_fusion import (
    check_both_targets,
    rmsnorm,
    rmsnorm_and_inverse,
    softmax_and_exp,
)

from tilelang_compile_npu.codegen.row import TileLangRowKernel
from tilelang_compile_npu.scheduling import TileLangScheduling


@pytest.mark.npu
def test_private_statistics_reuse_one_physical_tile(tmp_path, monkeypatch):
    # Four phases normally need 3 padded vectors and 2 padded statistics.
    # Retaining only one statistic makes the whole row fit without a rescan.
    monkeypatch.setattr(
        "tilelang_compile_npu.scheduling.vector_ub_capacity",
        lambda _: (3 * 128 + 64) * 4,
    )
    x = torch.linspace(-4.0, 4.0, 65).repeat(13, 1)
    check_both_targets(softmax_and_exp, (x,), tmp_path, monkeypatch)
    source = (tmp_path / "ascend_kernel.py").read_text()
    assert "for segment" not in source
    assert source.count("T.alloc_shared(") == 4
    assert source.count('T.alloc_shared((64,), "float32")') == 1


def emit(fn, shape, weight_shape=None, *, capacity=253952):
    x = torch.randn(shape)
    weight = torch.randn(weight_shape or shape[-1:])
    with native_graph(fn, [x, weight], realize=False) as (graph, scheduler):
        names = {name for n in scheduler.nodes for name in n.get_buffer_names()}
        kernel = TileLangRowKernel(
            scheduler.nodes,
            max_blocks=8,
            ub_capacity_bytes=capacity,
            eliminated_buffers=names - set(graph.get_output_names()),
        )
        return kernel.plan(), kernel.codegen()


def test_ub_limits_rows_and_counts_the_weight_only_once():
    # Per row: two 128-element vectors and one padded FP32 statistic.
    # Per block: one 128-element weight, independent of the row count.
    budget = (2 * (128 + 128 + 64) + 128) * 4
    plan, source = emit(rmsnorm, (37, 128), capacity=budget)
    assert (plan.tile_rows, plan.blocks, plan.rounds) == (2, 8, 3)
    assert plan.ub.total_bytes == budget == 3072
    weight = next(tile for tile in plan.input_tiles if tile.invariant)
    assert sorted(a.elements for a in plan.ub.allocations) == [128, 128, 256, 256]
    for a in plan.ub.allocations:
        assert f"{a.name} = T.alloc_shared(({a.elements},)" in source
    prologue, loop = source.split("for iteration in T.serial(3):")
    assert prologue.count("T.copy(") == 1
    assert f"{weight.name}[:128]" in prologue
    assert loop.count("T.copy(") == 2
    assert "row = (iteration * 8 + bx) * 2" in loop
    assert "if row < 37:" in loop
    assert "valid_rows = T.min(2, 37 - row)" in loop
    assert loop.count("[:128 * valid_rows]") == 2
    assert f"{weight.name}[offset]" in loop
    assert "[local_row * 128 + offset]" in loop
    assert "[local_row * 64]" in loop
    plan, source = emit(rmsnorm, (37, 128), capacity=budget - 1)
    assert plan.tile_rows == 1 and plan.ub.total_bytes == 1792
    assert "local_row" not in source


def test_unknown_capacity_keeps_single_rows_and_balanced_tiling_limits_tail():
    assert emit(rmsnorm, (37, 128), capacity=None)[0].tile_rows == 1
    # Four rows fit, but three rows already cover this shape in two rounds.
    plan, _ = emit(rmsnorm, (37, 128), capacity=4 * 1280 + 512)
    assert (plan.tile_rows, plan.blocks, plan.rounds) == (3, 8, 2)


@pytest.mark.parametrize(
    ("fn", "shape", "weight_shape", "rows"),
    [
        (rmsnorm, (37, 192), None, 5),
        (rmsnorm, (13, 128), None, 1),
        (rmsnorm, (37, 129), None, 1),
        (rmsnorm, (37, 768), None, 1),
        (rmsnorm, (5, 7, 64), (7, 64), 1),
        (rmsnorm_and_inverse, (37, 128), None, 1),
    ],
)
def test_batching_requires_adjacent_aligned_vector_io(fn, shape, weight_shape, rows):
    plan, source = emit(fn, shape, weight_shape)
    assert plan.tile_rows == rows
    if weight_shape is not None:
        assert not any(tile.invariant for tile in plan.input_tiles)
        assert "T.copy(" not in source.split("for iteration")[0]


def weighted_sum(x, b):
    return x * (x + b).sum(-1, keepdim=True) * b[:, None]


def test_only_the_column_weights_of_a_shared_input_are_invariant():
    plan, source = emit(weighted_sum, (128, 128))
    assert plan.tile_rows == 1  # A per-row external scalar prevents packing.
    vector, scalar = sorted(
        (tile for tile in plan.input_tiles if tile.buffer.shape == (128,)),
        key=lambda t: -t.elements,
    )
    assert vector.buffer is scalar.buffer
    assert vector.invariant and not scalar.invariant
    prologue, loop = source.split("for iteration")
    assert prologue.count("T.copy(") == 1
    assert f"{vector.name}[:128]" in prologue
    assert f"{scalar.name}[:1]" in loop


@pytest.mark.npu
@pytest.mark.parametrize("rows", [37, 40])
def test_exact_budget_batch_matches_standalone_candidate(rows, tmp_path, monkeypatch):
    monkeypatch.setattr(
        TileLangScheduling, "_vector_limits", lambda self, device: (8, 3072)
    )
    rng = torch.Generator().manual_seed(117)
    inputs = (torch.randn(rows, 128, generator=rng), torch.randn(128, generator=rng))
    with _capture_candidates() as candidates:
        check_both_targets(rmsnorm, inputs, tmp_path, monkeypatch)
    for target, candidate in zip(("ascend", "pto"), candidates, strict=True):
        wrapper = (tmp_path / f"{target}_wrapper.py").read_text()
        assert _compile_expr(wrapper) == _compile_expr(candidate)
        assert "row = (iteration * 8 + bx) * 2" in candidate
        valid = "T.min(2, 37 - row)" if rows == 37 else "2"
        assert f"valid_rows = {valid}" in candidate


@pytest.mark.npu
@pytest.mark.parametrize(
    ("fn", "width", "dtype"),
    [
        (rmsnorm, 128, torch.bfloat16),
        (rmsnorm, 192, torch.float32),
        (softmax_and_exp, 64, torch.float16),
    ],
)
def test_batched_rows_with_tail_and_multiple_rounds(
    fn, width, dtype, tmp_path, monkeypatch
):
    # Force several batches per block and a final tile with fewer live rows.
    monkeypatch.setattr(
        "tilelang_compile_npu.scheduling.vector_ub_capacity", lambda _: 5 * 1024
    )
    rng = torch.Generator().manual_seed(35)
    x = torch.randn(521, width, generator=rng).to(dtype)
    inputs = (x,)
    if fn is rmsnorm:
        inputs += (torch.randn(width, generator=rng).to(dtype),)
    check_both_targets(fn, inputs, tmp_path, monkeypatch)
    source = (tmp_path / "ascend_kernel.py").read_text()
    assert "for local_row in T.serial(valid_rows):" in source
    assert "valid_rows = T.min(" in source


@pytest.mark.npu
def test_column_and_row_loads_are_distinct_on_device(tmp_path, monkeypatch):
    x = torch.ones(128, 128)
    weights = torch.arange(1, 129, dtype=torch.float32)
    check_both_targets(weighted_sum, (x, weights), tmp_path, monkeypatch)
