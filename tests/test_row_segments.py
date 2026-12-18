"""Verify aligned single-core scans, reduction order and multi-pass writeback."""

import pytest
import torch
from test_fusion import tilelang_graph
from test_reduction import emit, execute, sum_rows
from test_row_fusion import check_both_targets, softmax_and_exp, stable_softmax
from torch._subclasses.fake_tensor import FakeTensorMode

from tilelang_compile_npu.codegen.fusion import private_buffers
from tilelang_compile_npu.codegen.resources import UBBudgetExceeded, vector_ub_capacity
from tilelang_compile_npu.codegen.row import TileLangRowKernel


def test_segmented_sum_preserves_accumulation_order_and_minimum_capacity():
    x = torch.zeros(7, 257)
    # A horizontal sum per segment would cancel away the small second lane.
    x[:, 0] = 1e20
    x[:, 1] = torch.arange(7) + 1
    x[:, 64] = -1e20
    x[:, -1] = 0.5
    with tilelang_graph(sum_rows, [x]) as (_, scheduler):
        whole = TileLangRowKernel(scheduler.nodes, max_blocks=2)
        reference = execute(whole.codegen(), x, torch.Size((7,)))
        assert torch.equal(reference, x[:, 1] + 0.5)
        split = TileLangRowKernel(scheduler.nodes, max_blocks=2, ub_capacity_bytes=512)
        plan = split.plan()
        assert plan.segments.width == 64 and plan.ub.total_bytes == 512
        source = split.codegen()
        assert source.count("T.simd.vcadd(") == 1
        assert torch.equal(execute(source, x, reference.shape), reference)
        assert split.plan() is plan
        rejected = TileLangRowKernel(
            scheduler.nodes, max_blocks=2, ub_capacity_bytes=511
        )
        with pytest.raises(UBBudgetExceeded, match="512 UB bytes.*511 bytes"):
            rejected.codegen()


@pytest.mark.parametrize("op", [torch.sum, torch.amax, torch.amin])
def test_segmented_reductions_mask_partial_last_register(op):
    x = torch.arange(7 * 8193, dtype=torch.float32).view(7, 8193) % 31 + 1
    if op is torch.amax:
        x.neg_()
    x[0, -1] = torch.nan
    x[1, -1] = torch.inf
    x[2, -1] = -torch.inf
    x[3].fill_(torch.inf)
    x[4].fill_(-torch.inf)
    x[5, -1] = 0.0
    with tilelang_graph(lambda t: op(t, -1), [x]) as (_, scheduler):
        kernel = TileLangRowKernel(
            scheduler.nodes, max_blocks=2, ub_capacity_bytes=(4096 + 64) * 4
        )
        plan = kernel.plan()
        assert plan.segments.width == 4096 and plan.segments.passes == ((0,),)
        result = op(x, -1)
        torch.testing.assert_close(
            execute(kernel.codegen(), x, result.shape),
            result,
            rtol=0,
            atol=0,
            equal_nan=True,
        )


def test_exported_softmax_exp_is_replayed_and_stored_once():
    # Keep CPU Inductor from padding the exported intermediate's row stride.
    x = torch.empty(5, 4128)
    with tilelang_graph(softmax_and_exp, [x]) as (graph, scheduler):
        graph.scheduler = scheduler
        (group,) = scheduler.nodes
        kernel = TileLangRowKernel(
            group.get_nodes(),
            max_blocks=2,
            eliminated_buffers=private_buffers(group),
            ub_capacity_bytes=(3 * 4096 + 2 * 64) * 4,
        )
        plan = kernel.plan()
        assert plan.segments.passes == ((0,), (1, 2), (1, 3))
        assert plan.ub.total_bytes == (3 * 4096 + 2 * 64) * 4
        source = kernel.codegen()
        assert source.count("T.simd.vexp(") == 2
        assert source.count("T.copy(in_ptr") == 3
        assert source.count("T.copy(tile") == 2
        assert not graph.removed_buffers and not graph.wrapper_code.lines


def test_independent_reductions_do_not_trigger_a_second_scan():
    def grouped(x):
        return x.sum(-1), x.exp().amax(-1)

    with tilelang_graph(grouped, [torch.empty(13, 4128)], fuse=False, realize=True) as (
        graph,
        scheduler,
    ):
        with pytest.raises(NotImplementedError, match="two dependent reductions"):
            TileLangRowKernel(scheduler.nodes, max_blocks=2).plan()
        assert not graph.removed_buffers and not graph.wrapper_code.lines


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_segmented_rows_reject_mixed_intermediate_storage(dtype):
    def mixed(x):
        narrow = x.to(dtype)
        return narrow.float().sum(-1), narrow

    with tilelang_graph(mixed, [torch.empty(5, 4160)], fuse=False, realize=True) as (
        _,
        scheduler,
    ):
        with pytest.raises(NotImplementedError, match="single dense FP32 row"):
            TileLangRowKernel(scheduler.nodes, max_blocks=2).codegen()


def test_segmented_single_row_requires_the_expected_origin():
    x = torch.arange(4097, dtype=torch.float32).remainder(17).view(1, -1)
    source, _, _ = emit(sum_rows, x, capacity=(4096 + 64) * 4)
    assert "for segment in T.serial(2):" in source
    assert "with T.Kernel(1)" in source
    assert torch.equal(execute(source, x, torch.Size((1,))), x.sum(-1))
    with pytest.raises(NotImplementedError, match="single dense FP32 row"):
        emit(lambda t: t[:, 1:].sum(-1), torch.empty(1, 4098))


def test_segmented_indices_fit_int32_including_flat_input_view():
    # Check the largest legal start + valid without allocating an 8 GiB input.
    limit = torch.iinfo(torch.int32).max
    with FakeTensorMode():
        largest = torch.empty(1, limit)
        wide = torch.empty(1, limit + 1)
        tall = torch.empty(1 << 18, 1 << 13)
    source, _, _ = emit(sum_rows, largest)
    assert "for segment in T.serial(524288):" in source
    for fn, tensor in [
        (sum_rows, wide),
        (sum_rows, tall),
        (lambda t: t[:, :4097].sum(-1), wide),
    ]:
        with pytest.raises(NotImplementedError, match="int32 indices"):
            emit(fn, tensor)


def softmax_and_statistics(x):
    maximum = x.amax(-1, keepdim=True)
    exp = (x - maximum).exp()
    total = exp.sum(-1, keepdim=True)
    return exp / total, exp, maximum, total


@pytest.mark.npu
@pytest.mark.parametrize("op", [torch.sum, torch.amin, torch.amax])
def test_segmented_reduction_on_device(op, tmp_path, monkeypatch):
    x = (torch.arange(7 * 4097, dtype=torch.float32) % 31 + 1).view(7, 4097)
    if op is torch.amax:
        x.neg_()
    x[0, -1] = torch.nan
    x[1, -1] = torch.inf
    x[2, -1] = -torch.inf
    x[3, -1] = 0.0
    monkeypatch.setattr(
        "tilelang_compile_npu.scheduling.vector_ub_capacity", lambda _: (4096 + 64) * 4
    )
    check_both_targets(lambda t: op(t, -1), (x,), tmp_path, monkeypatch, equal_nan=True)
    assert "for segment in T.serial(2):" in (tmp_path / "ascend_kernel.py").read_text()


@pytest.mark.npu
@pytest.mark.parametrize(
    "fn,width,capacity,segments",
    [
        (softmax_and_exp, 4097, (3 * 4096 + 2 * 64) * 4, 2),
        (softmax_and_statistics, 4097, (3 * 4096 + 2 * 64) * 4, 2),
        (stable_softmax, 768, 2048, 4),
        (stable_softmax, 4097, None, 0),
        (stable_softmax, 16384, None, 0),
        (stable_softmax, 32769, None, 9),
    ],
)
def test_softmax_selects_whole_rows_or_three_scans(
    fn, width, capacity, segments, tmp_path, monkeypatch
):
    x = torch.linspace(-4.0, 4.0, width).repeat(112 if capacity is None else 7, 1)
    x[0, -1] = torch.nan
    x[1, -1] = torch.inf
    x[2].fill_(-torch.inf)
    x[3, -1] = -torch.inf
    x[4, -1] = 8.0
    if capacity is not None:
        monkeypatch.setattr(
            "tilelang_compile_npu.scheduling.vector_ub_capacity", lambda _: capacity
        )
    check_both_targets(fn, (x,), tmp_path, monkeypatch, equal_nan=True)
    source = (tmp_path / "ascend_kernel.py").read_text()
    if segments:
        assert source.count(f"for segment in T.serial({segments}):") == 3
    else:
        assert "for segment in T.serial(" not in source
    assert source.count("T.simd.vcmax(") == source.count("T.simd.vcadd(") == 1


@pytest.mark.parametrize(
    ("width", "capacity", "count"),
    [
        (4097, 253952, 0),
        (16384, 253952, 0),
        (63424, 253952, 0),
        (63424, 253951, 16),
        (63425, 253952, 16),
        (65537, 253952, 17),
    ],
)
def test_wide_sum_segments_only_after_the_padded_row_exceeds_ub(width, capacity, count):
    x = (torch.arange(width, dtype=torch.float32) % 31).view(1, -1)
    source, _, _ = emit(sum_rows, x, capacity=capacity)
    if count:
        assert f"for segment in T.serial({count}):" in source
    else:
        assert "for segment" not in source
        assert f"for chunk in T.serial({(width + 63) // 64}):" in source
    assert torch.equal(execute(source, x, torch.Size((1,))), x.sum(-1))


@pytest.mark.npu
@pytest.mark.parametrize("extra", [0, 1])
def test_sum_on_both_sides_of_the_actual_device_ub_limit(extra, tmp_path, monkeypatch):
    # Reserve one full register for the statistic. One additional input
    # element needs another padded register and must trigger a segment scan.
    capacity = vector_ub_capacity(torch.npu.get_device_properties(0).name)
    if capacity is None:
        pytest.skip("No capacity reported for this device")
    width = (capacity // (64 * 4) - 1) * 64 + extra
    x = (torch.arange(width, dtype=torch.float32) % 31).repeat(112, 1)
    x[0, -1] = torch.nan
    x[1, -1] = torch.inf
    x[2, -1] = -torch.inf
    x[3, -1] = 2.0
    check_both_targets(sum_rows, (x,), tmp_path, monkeypatch, equal_nan=True)
    source = (tmp_path / "ascend_kernel.py").read_text()
    assert ("for segment in T.serial(" in source) == bool(extra)
    assert source.count("T.simd.vcadd(") == 1
