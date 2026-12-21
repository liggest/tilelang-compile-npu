"""Check the Row dry run and emitted storage on real CPU SchedulerNodes."""

from contextlib import contextmanager
from dataclasses import FrozenInstanceError
from functools import partial

import pytest
import torch
from test_fusion import tilelang_graph

from tilelang_compile_npu.codegen.fusion import private_buffers
from tilelang_compile_npu.codegen.indexing import ROW, RowSlice
from tilelang_compile_npu.codegen.resources import UBAllocation, UBBudgetExceeded
from tilelang_compile_npu.codegen.row import TileLangRowKernel


@contextmanager
def row_kernels(fn, *, dtype=torch.float32, realize=False):
    x = torch.empty(13, 65, dtype=dtype)
    with tilelang_graph(fn, [x], realize=realize) as (graph, scheduler):
        graph.scheduler = scheduler
        (group,) = scheduler.nodes
        yield (
            graph,
            partial(
                TileLangRowKernel,
                group.get_nodes(),
                max_blocks=8,
                eliminated_buffers=private_buffers(group),
            ),
        )


def test_shared_row_plan_is_immutable_and_replayed_only_once():
    with row_kernels(lambda x: (x.sum(-1), x.amax(-1))) as (graph, make_kernel):
        kernel = make_kernel()
        plan = kernel.plan()
        assert plan == make_kernel().plan()
        with pytest.raises(FrozenInstanceError):
            plan.width = 1
        assert (plan.rows, plan.width, plan.blocks, plan.rounds) == (13, 65, 8, 2)
        assert plan.has_shared_row_input(1)
        assert len(plan.inputs) == 1
        assert all(phase.inputs == plan.input_tiles for phase in plan.phases)
        assert plan.outputs == tuple(graph.get_output_names())
        assert not plan.local_values
        assert plan.ub.allocations == (
            UBAllocation("tile0", 128, torch.float32),
            UBAllocation("tile1", 64, torch.float32),
            UBAllocation("tile2", 64, torch.float32),
        )
        assert plan.ub.total_bytes == 1024
        source = kernel.codegen()
        assert kernel.plan() is plan
        assert source == kernel.codegen() == make_kernel().codegen()
        assert source.count("T.copy(in_ptr") == 1
        assert source.count("with T.SimdVF():") == len(kernel.phases) == 2
        assert source.count("T.alloc_shared") == 3
        assert "with T.Kernel(8)" in source and "T.serial(2)" in source
        assert not graph.removed_buffers and not graph.wrapper_code.lines


def test_shared_row_scalar_does_not_count_as_a_shared_vector():
    def siblings(x, y, bias):
        return (x + bias).sum(-1), (y * bias).amax(-1)

    args = [torch.empty(13, 65), torch.empty(13, 65), torch.empty(13, 1)]
    with tilelang_graph(siblings, args, fuse=False) as (_, scheduler):
        plan = TileLangRowKernel(scheduler.nodes, max_blocks=8).plan()
        left, right = plan.phases
        (shared,) = set(left.inputs).intersection(right.inputs)
        assert shared.elements == 1
        assert not plan.has_shared_row_input(1)


@pytest.mark.parametrize("scalar_first", [False, True])
def test_inlined_row_reuses_registers_by_slice_in_either_load_order(scalar_first):
    def model(x, b):
        first, second = (b[:, None], b) if scalar_first else (b, b[:, None])
        return ((x + first) * second + first).sum(-1)

    args = [torch.randn(65, 65), torch.randn(65)]
    with tilelang_graph(model, args) as (graph, scheduler):
        assert scheduler.num_orig_nodes == 1
        (node,) = scheduler.nodes
        kernel = TileLangRowKernel([node], max_blocks=8, ub_capacity_bytes=1536)
        plan = kernel.plan()
        (phase,) = plan.phases
        assert phase.inputs == plan.input_tiles
        _, first, second = phase.inputs
        assert first.buffer is second.buffer
        assert first.name != second.name
        vector, scalar = (second, first) if scalar_first else (first, second)
        assert (vector.row_slice, vector.elements) == (RowSlice(0, 1), 65)
        assert (scalar.row_slice, scalar.elements) == (RowSlice(ROW, 0), 1)
        assert plan.ub.total_bytes == (128 + 128 + 64 + 64) * 4
        source = kernel.codegen()
        assert source.count("T.simd.vld(") == 3
        assert f"T.simd.vld({vector.name}[offset])" in source
        assert f'T.simd.vld({scalar.name}[0], "BRC_B32")' in source
        assert source.count("T.copy(in_ptr") == 3
        assert kernel.call_args == [*graph.graph_input_names, *plan.outputs]
        with pytest.raises(UBBudgetExceeded, match="1536 UB bytes"):
            TileLangRowKernel([node], max_blocks=8, ub_capacity_bytes=1535).plan()


def test_equal_length_reads_with_different_origins_are_distinct_tiles():
    def model(x):
        return x[:, :65].sum(-1), x[:, 65:].amax(-1)

    with tilelang_graph(model, [torch.randn(13, 130)], fuse=False) as (_, scheduler):
        left, right = scheduler.nodes
        kernel = TileLangRowKernel([left, right], max_blocks=8)
        plan = kernel.plan()
        a, b = plan.input_tiles
        assert a.buffer is b.buffer and a.elements == b.elements == 65
        assert {a.row_slice.start, b.row_slice.start} == {130 * ROW, 130 * ROW + 65}
        assert not plan.has_shared_row_input(1)
        assert not scheduler.get_backend(left.get_device()).can_fuse_horizontal(
            left, right
        )


def test_group_local_row_result_cannot_be_reloaded_as_an_external_input():
    def model(x):
        # The consumer needs all rows' sums, but only this row's sum is local.
        return (x + x.sum(-1)).sum(-1)

    with tilelang_graph(model, [torch.randn(65, 65)], fuse=False) as (graph, scheduler):
        producer, consumer = scheduler.nodes
        assert not scheduler.get_backend(producer.get_device()).can_fuse_vertical(
            producer, consumer
        )
        with pytest.raises(NotImplementedError, match="match the producer tile"):
            TileLangRowKernel([producer, consumer], max_blocks=8).plan()
        with pytest.raises(NotImplementedError, match="ordered producers"):
            TileLangRowKernel([consumer, producer], max_blocks=8).plan()
        assert not graph.removed_buffers and not graph.wrapper_code.lines


@pytest.mark.parametrize("visible", [False, True])
def test_row_intermediate_visibility_only_changes_writeback(visible):
    def model(x):
        value = x.sum(-1, keepdim=True)
        return (value, x * value) if visible else x * value

    with row_kernels(model, realize=True) as (graph, make_kernel):
        kernel = make_kernel()
        plan = kernel.plan()
        reduction, consumer = plan.phases
        assert consumer.inputs == (*plan.input_tiles, reduction.output)
        assert plan.local_values == (
            set() if visible else {reduction.output.buffer.name}
        )
        assert plan.outputs == tuple(graph.get_output_names())
        # Even when kept private, the reduced scalar owns a full SIMD tile.
        assert plan.ub.total_bytes == (128 + 64 + 128) * 4
        source = kernel.codegen()
        assert kernel.call_args == [*plan.inputs, *plan.outputs]
        assert source.count("T.copy(tile") == len(plan.outputs)
        assert not graph.removed_buffers and not graph.wrapper_code.lines


def test_multiphase_row_rejects_over_budget_without_publishing_private_values():
    def softmax(x):
        e = (x - x.amax(-1, keepdim=True)).exp()
        return e / e.sum(-1, keepdim=True)

    with row_kernels(softmax, realize=True) as (graph, make_kernel):
        expected = (4 * 128 + 2 * 64) * 4
        minimum = 6 * 64 * 4  # One register per logical tile in a segment scan.
        for budget in (1, minimum - 1):
            rejected = make_kernel(ub_capacity_bytes=budget)
            with pytest.raises(UBBudgetExceeded):
                rejected.plan()
            with pytest.raises(UBBudgetExceeded):
                rejected.codegen()
            assert not rejected.call_args
            assert not graph.removed_buffers and not graph.wrapper_code.lines

        kernel = make_kernel(ub_capacity_bytes=expected)
        plan = kernel.plan()
        assert plan.ub.total_bytes == expected
        assert [p.reduction_kind for p in plan.phases] == [
            "max",
            None,
            None,
            "sum",
            None,
        ]
        assert plan.local_values == {p.output.buffer.name for p in plan.phases[:-1]}
        assert plan.outputs == (plan.phases[-1].output.buffer.name,)
        assert kernel.codegen() == make_kernel().codegen()

        # The private maximum dies before the sum. The two vector producers
        # overlap within a VF, and the final GM output stays live to writeback.
        tight = make_kernel(ub_capacity_bytes=expected - 1)
        reused = tight.plan()
        maximum, _, _, total, _ = reused.phases
        assert reused.bindings == ((total.output.name, maximum.output.name),)
        assert reused.segments is None
        assert reused.ub.total_bytes == expected - 64 * 4
        source = tight.codegen()
        assert source.count("T.alloc_shared(") == 5
        assert total.output.name not in source
        assert source.count(f"T.simd.vsts({maximum.output.name}[0], total,") == 2
        assert make_kernel(ub_capacity_bytes=minimum).plan().segments.width == 64


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_row_ub_uses_aligned_storage_dtype_per_tile(dtype):
    with row_kernels(lambda x: x.float().sum(-1), dtype=dtype) as (_, make_kernel):
        kernel = make_kernel()
        plan = kernel.plan()
        assert plan.ub.allocations == (
            UBAllocation("tile0", 128, dtype),
            UBAllocation("tile1", 64, torch.float32),
        )
        assert plan.ub.total_bytes == 128 * dtype.itemsize + 64 * 4
        source = kernel.codegen()
        assert source.count("T.alloc_shared") == 2
        for tile in plan.ub.allocations:
            storage_type = str(tile.dtype).removeprefix("torch.")
            assert (
                f'{tile.name} = T.alloc_shared(({tile.elements},), "{storage_type}")'
                in source
            )


def test_wide_row_charges_aligned_input_and_scalar_output():
    with tilelang_graph(lambda x: x.sum(-1), [torch.empty(13, 257)]) as (_, scheduler):
        kernel = TileLangRowKernel(
            scheduler.nodes, max_blocks=8, ub_capacity_bytes=1536
        )
        plan = kernel.plan()
        assert plan.ub.allocations == (
            UBAllocation("tile0", 320, torch.float32),
            UBAllocation("tile1", 64, torch.float32),
        )
        source = kernel.codegen()
        assert 'tile0 = T.alloc_shared((320,), "float32")' in source
        assert 'tile1 = T.alloc_shared((64,), "float32")' in source
        assert plan.segments is None
        with pytest.raises(UBBudgetExceeded, match="1536 UB bytes.*1535 bytes"):
            plan.ub.check(1535)
        segmented = TileLangRowKernel(
            scheduler.nodes, max_blocks=8, ub_capacity_bytes=1535
        ).plan()
        assert segmented.segments.width == 256
        assert segmented.ub.total_bytes == 1280


def test_unknown_capacity_limits_only_new_wide_rows(monkeypatch):
    from tilelang_compile_npu.codegen import row

    # Eight full-width inputs fill 128 KiB before allocating the row result.
    inputs = [torch.empty(7, 4096) for _ in range(8)]
    with tilelang_graph(lambda *xs: sum(xs).sum(-1), inputs) as (_, scheduler):
        with pytest.raises(UBBudgetExceeded, match="131328 UB bytes.*131072 bytes"):
            TileLangRowKernel(scheduler.nodes, max_blocks=8).plan()
        kernel = TileLangRowKernel(
            scheduler.nodes, max_blocks=8, ub_capacity_bytes=131328
        )
        assert kernel.plan().ub.total_bytes == 131328

    monkeypatch.setattr(row, "OFFLINE_WIDE_UB_BYTES", 1)
    with tilelang_graph(lambda x: x.sum(-1), [torch.empty(13, 256)]) as (_, scheduler):
        assert TileLangRowKernel(scheduler.nodes, max_blocks=8).plan().width == 256


@pytest.mark.parametrize("width,chunks", [(257, 5), (4096, 64)])
def test_wide_row_uses_each_phases_own_loop_extent(width, chunks):
    def normalize(x):
        scale = x.sum(-1, keepdim=True).rsqrt()
        return x * scale

    with tilelang_graph(
        normalize, [torch.empty(13, width)], fuse=False, realize=True
    ) as (_, scheduler):
        kernel = TileLangRowKernel(scheduler.nodes, max_blocks=8)
        reduction, scalar, broadcast = kernel.plan().phases
        for phase in (reduction, broadcast):
            assert phase.chunks == chunks
            assert not phase.unroll
        assert scalar.chunks == 1
        assert scalar.unroll
        source = kernel.codegen()
        assert source.count(f"for chunk in T.serial({chunks}):") == 2
        assert source.count(f"T.min(64, {width} - offset)") == 2
        assert source.count("for chunk in T.unroll(1):") == 1
