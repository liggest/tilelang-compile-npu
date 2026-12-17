"""CPU checks for pointwise replay, UB footprints and budgeted tiling."""

from dataclasses import FrozenInstanceError
from unittest.mock import patch

import pytest
import torch
from test_codegen import execute, make_kernel
from test_fusion import chain, inputs, native_graph
from torch._inductor import config
from torch._inductor.scheduler import FusedSchedulerNode
from torch._inductor.virtualized import V

from tilelang_compile_npu.codegen.fusion import private_buffers
from tilelang_compile_npu.codegen.kernel import TileLangKernel
from tilelang_compile_npu.codegen.resources import UBBudgetExceeded


def test_plan_is_read_only_and_replayed_once():
    kernel, graph = make_kernel((1024,))
    with (
        V.set_graph_handler(graph),
        patch.object(kernel, "replay", wraps=kernel.replay) as replay,
    ):
        plan = kernel.plan()
        assert plan is kernel.plan()
        assert (plan.grid, plan.rounds, plan.tile_size) == (4, 1, 256)
        assert plan.ub.total_bytes == 3 * 256 * 4
        with pytest.raises(FrozenInstanceError):
            plan.tile_size = 64
        exact = TileLangKernel(kernel.node, max_blocks=4, ub_capacity_bytes=3072)
        assert plan == exact.plan()
        assert kernel.codegen() == kernel.codegen() == exact.codegen()
        assert "annotate_buffer_versions" not in kernel.codegen()
        replay.assert_called_once_with()


def test_shrinking_recomputes_pipeline_versions_and_checks_minimum():
    kernel, graph = make_kernel((1024,))
    with V.set_graph_handler(graph):
        # Going below 256 adds a second round and doubles the UB cost per
        # element, so neither 192 nor 128 can satisfy a 3071-byte budget.
        small = TileLangKernel(kernel.node, max_blocks=4, ub_capacity_bytes=3071)
        plan = small.plan()
        assert (plan.tile_size, plan.grid, plan.rounds) == (64, 4, 4)
        assert plan.ub.total_bytes == 3 * 64 * 4 * 2
        assert all(tile.versions == 2 for tile in plan.ub.allocations)
        with pytest.raises(UBBudgetExceeded, match="1536 UB bytes"):
            TileLangKernel(kernel.node, max_blocks=4, ub_capacity_bytes=1535).plan()
    left, right = torch.randn(1024), torch.randn(1024)
    result = torch.full_like(left, float("nan"))
    execute(small, graph, {"left": left, "right": right, "result": result})
    torch.testing.assert_close(result, left + right)


def test_shrinking_turns_resident_bias_into_a_rotating_input():
    x, bias, scale = torch.randn(8, 256), torch.randn(256), torch.randn(())
    with native_graph(lambda x, b, s: (x + b) * s, (x, bias, scale), realize=False) as (
        graph,
        scheduler,
    ):
        (node,) = scheduler.nodes
        large = TileLangKernel(node, max_blocks=4).plan()
        assert [read.invariant for read in large.inputs] == [False, True, True]
        assert large.ub.total_bytes == (5 * 512 + 64) * 4
        budget = (6 * 192 + 64) * 4
        kernel = TileLangKernel(node, max_blocks=4, ub_capacity_bytes=budget)
        plan = kernel.plan()
        assert (plan.tile_size, plan.tiles_per_row, plan.rounds) == (192, 2, 4)
        assert [read.invariant for read in plan.inputs] == [False, False, True]
        assert [tile.versions for tile in plan.ub.allocations] == [2, 2, 1, 2]
        assert plan.ub.total_bytes == budget
        buffers = dict(zip(graph.graph_inputs, (x, bias, scale), strict=True))
        result = torch.full_like(x, float("nan"))
        buffers[plan.outputs[0]] = result
        execute(kernel, graph, buffers)
        torch.testing.assert_close(result, (x + bias) * scale)


def test_packed_bias_uses_one_register_even_with_a_larger_tile():
    with native_graph(
        torch.add, (torch.randn(13, 16), torch.randn(16)), realize=False
    ) as (_, scheduler):
        plan = TileLangKernel(scheduler.nodes[0], max_blocks=1).plan()
        assert plan.pack_bias_rows
        assert (plan.tile_size, plan.tile_count) == (256, 1)
        assert plan.ub.total_bytes == (2 * 256 + 64) * 4


def test_group_scale_uses_physical_register_size_for_all_tiles():
    def scaled(x, scale):
        return x * scale.repeat_interleave(32, dim=-1)

    with native_graph(
        scaled, (torch.randn(3, 64), torch.randn(3, 2)), realize=False
    ) as (_, scheduler):
        plan = TileLangKernel(scheduler.nodes[0], max_blocks=2).plan()
        assert (plan.tile_step, plan.tile_size, plan.rounds) == (32, 64, 3)
        assert plan.ub.total_bytes == 3 * 64 * 4 * 2


def test_shared_dense_inputs_are_counted_once_and_bool_uses_one_byte():
    args = [torch.randn(13, 65, dtype=torch.float16) for _ in range(2)]
    with native_graph(lambda x, y: (x + y, x > y), args, realize=False) as (
        _,
        scheduler,
    ):
        pair = FusedSchedulerNode.fuse(*scheduler.nodes)
        kernel = TileLangKernel(pair, max_blocks=4)
        plan = kernel.plan()
        assert plan.has_shared_dense_input()
        assert len(plan.inputs) == len(plan.outputs) == 2
        assert plan.ub.total_bytes == (3 * 2 + 1) * 192 * 2
        source = kernel.codegen()
        assert source.count("T.alloc_shared(") == 4
        assert 'T.alloc_shared((192,), "uint8")' in source
        assert all(f"{tile.name}: 2" in source for tile in plan.ub.allocations)


def test_same_argument_with_distinct_accesses_has_distinct_allocations():
    with native_graph(lambda x: x[:, None] + x, (torch.randn(64),), realize=False) as (
        _,
        scheduler,
    ):
        plan = TileLangKernel(scheduler.nodes[0], max_blocks=1).plan()
        row, bias = plan.inputs
        assert row.name == bias.name and row.tile != bias.tile
        assert plan.ub.total_bytes == (64 * 2 + 1024 + 1024 * 2) * 4


def test_private_intermediates_use_no_ub():
    with native_graph(chain, inputs((3, 65)), fuse=True) as (graph, scheduler):
        (node,) = scheduler.nodes
        private = private_buffers(node)
        kernel = TileLangKernel(
            node, max_blocks=2, eliminated_buffers=private | {"unused"}
        )
        assert not kernel.removed_buffers
        plan = kernel.plan()
        assert len(private) == 2 and set(plan.local_values) == private
        assert kernel.removed_buffers == private
        assert plan.outputs == tuple(graph.get_output_names())
        assert plan.ub.total_bytes == 4 * 64 * 4 * 2
        assert kernel.codegen().count("T.alloc_shared(") == 4
        assert private.isdisjoint(kernel.call_args)


def test_empty_pointwise_plan_has_no_ub_or_launch():
    with config.patch(constant_and_index_propagation=False):
        kernel, graph = make_kernel((0,))
    with V.set_graph_handler(graph):
        plan = kernel.plan()
        assert plan.numel == plan.grid == plan.rounds == plan.ub.total_bytes == 0
        assert plan.ub.allocations == ()
        assert kernel.codegen() is None
