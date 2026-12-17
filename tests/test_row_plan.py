"""Check the Row dry run and emitted storage on real CPU SchedulerNodes."""

from contextlib import contextmanager
from dataclasses import FrozenInstanceError
from functools import partial

import pytest
import torch
from test_fusion import tilelang_graph

from tilelang_compile_npu.codegen.fusion import private_buffers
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
        kernel.replay()
        plan = kernel.plan()
        assert plan == make_kernel().plan()
        with pytest.raises(FrozenInstanceError):
            plan.width = 1
        assert (plan.rows, plan.width, plan.blocks, plan.rounds) == (13, 65, 8, 2)
        assert plan.has_shared_row_input() and kernel.has_shared_row_input()
        assert len(plan.inputs) == 1
        assert all(phase.inputs == plan.inputs for phase in plan.phases)
        assert plan.outputs == tuple(graph.get_output_names())
        assert not plan.local_values
        assert plan.ub.allocations == (
            UBAllocation("tile0", 128, torch.float32),
            UBAllocation("tile1", 64, torch.float32),
            UBAllocation("tile2", 64, torch.float32),
        )
        assert plan.ub.total_bytes == 1024
        kernel.replay()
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
        assert dict(plan.buffers)[shared].elements == 1
        assert not plan.has_shared_row_input()


@pytest.mark.parametrize("visible", [False, True])
def test_row_intermediate_visibility_only_changes_writeback(visible):
    def model(x):
        value = x.sum(-1, keepdim=True)
        return (value, x * value) if visible else x * value

    with row_kernels(model, realize=True) as (graph, make_kernel):
        kernel = make_kernel()
        plan = kernel.plan()
        reduction, consumer = plan.phases
        assert consumer.inputs == (*plan.inputs, reduction.output)
        assert plan.local_values == (set() if visible else {reduction.output})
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
        for budget in (1, expected - 1):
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
        assert plan.local_values == {p.output for p in plan.phases[:-1]}
        assert plan.outputs == (plan.phases[-1].output,)
        assert kernel.codegen() == make_kernel().codegen()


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
