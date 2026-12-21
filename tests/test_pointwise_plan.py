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


@pytest.mark.parametrize(
    "rows,width,size,blocks,rounds",
    [
        (225, 64, 320, 45, 1),  # Five packed rows per core.
        (55, 512, 512, 55, 1),  # A spare core need not force a second round.
        (2, 1024, 64, 32, 1),  # Split long rows when many cores would sit idle.
        (168, 1025, 576, 56, 6),  # Balance two copies per row.
    ],
)
def test_bias_tiles_balance_parallelism_and_rounds(rows, width, size, blocks, rounds):
    args = torch.empty(rows, width), torch.empty(width)
    with (
        config.patch(comprehensive_padding=False),
        native_graph(torch.add, args, realize=False) as (_, scheduler),
    ):
        plan = TileLangKernel(scheduler.nodes[0], max_blocks=56).plan()
        assert (plan.tile_size, plan.grid, plan.rounds) == (size, blocks, rounds)


@pytest.mark.parametrize("width,budget", [(65, None), (128, 2048), (1025, None)])
def test_flat_bias_keeps_output_shape_and_reloads_split_tiles(width, budget):
    def fn(x, b, c):
        return ((x + b) * c).flatten().relu()

    x, b, c = torch.randn(9, width), torch.randn(width), torch.randn(width)
    with native_graph(fn, (x, b, c), realize=False) as (graph, scheduler):
        (node,) = scheduler.nodes
        kernel = TileLangKernel(node, max_blocks=4, ub_capacity_bytes=budget)
        plan = kernel.plan()
        assert plan.output_shape == (x.numel(),)
        assert plan.width == width
        biases = [item for item in plan.inputs if item.access.kind == "bias"]
        assert len(biases) == 2
        assert all(item.invariant == (width <= plan.tile_step) for item in biases)
        result = torch.empty(plan.output_shape)
        buffers = dict(zip(graph.graph_inputs, (x, b, c), strict=True))
        execute(kernel, graph, {**buffers, plan.outputs[0]: result})
        torch.testing.assert_close(result, fn(x, b, c), rtol=0, atol=0)


@pytest.mark.parametrize(
    "other,size",
    [
        (lambda x, y: (x.view(-1, 8) + y).flatten(), 8),
        (lambda x, y: y.repeat_interleave(32), 16),
        (lambda x, y: y[1:], 513),
    ],
)
def test_flat_bias_rejects_conflicting_period_group_or_slice(other, size):
    def fn(x, b, y):
        return (x + b).flatten() + other(x, y)

    args = torch.randn(4, 128), torch.randn(128), torch.randn(size)
    with native_graph(fn, args, realize=False) as (_, scheduler):
        (node,) = scheduler.nodes
        with pytest.raises(NotImplementedError, match="common pointwise row width"):
            TileLangKernel(node, max_blocks=4).plan()


def test_larger_tile_can_fit_by_avoiding_a_second_pipeline_version():
    kernel, graph = make_kernel((769,), max_blocks=4)
    with V.set_graph_handler(graph):
        # 192 elements would need five tiles and two versions (4608 bytes).
        plan = TileLangKernel(kernel.node, max_blocks=4, ub_capacity_bytes=3072).plan()
        assert (plan.tile_size, plan.rounds, plan.ub.total_bytes) == (256, 1, 3072)


def test_smallest_ub_footprint_can_be_a_larger_tile():
    args = torch.empty(2, 128), torch.empty(2, 1)
    with native_graph(torch.mul, args, realize=False) as (_, scheduler):
        # A 64-element tile doubles the number of padded row scalar buffers.
        node = scheduler.nodes[0]
        exact = TileLangKernel(node, max_blocks=2, ub_capacity_bytes=1280).plan()
        assert (exact.tile_size, exact.ub.total_bytes) == (128, 1280)
        with pytest.raises(UBBudgetExceeded, match="1280 UB bytes.*1279 bytes"):
            TileLangKernel(node, max_blocks=2, ub_capacity_bytes=1279).plan()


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
        assert large.tile_size == 256
        assert large.ub.total_bytes == (5 * 256 + 64) * 4
        budget = (6 * 192 + 64) * 4
        kernel = TileLangKernel(node, max_blocks=4, ub_capacity_bytes=budget)
        plan = kernel.plan()
        # Both 192 and 128 fit. The smaller tile avoids a partial second copy.
        assert (plan.tile_size, plan.tiles_per_row, plan.rounds) == (128, 2, 4)
        assert [read.invariant for read in plan.inputs] == [False, False, True]
        assert [tile.versions for tile in plan.ub.allocations] == [2, 2, 1, 2]
        assert plan.ub.total_bytes == (6 * 128 + 64) * 4 < budget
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


@pytest.mark.parametrize("rows,rounds,budget", [(200, 1, 768), (449, 3, 1280)])
def test_packed_bias_at_minimum_capacity(rows, rounds, budget):
    args = torch.empty(rows, 16), torch.empty(16)
    with native_graph(torch.add, args, realize=False) as (_, scheduler):
        node = scheduler.nodes[0]
        plan = TileLangKernel(node, max_blocks=56, ub_capacity_bytes=budget).plan()
        assert plan.pack_bias_rows and plan.tile_size == 64
        assert plan.rounds == rounds and plan.ub.total_bytes == budget
        with pytest.raises(UBBudgetExceeded, match=f"{budget} UB bytes"):
            TileLangKernel(node, max_blocks=56, ub_capacity_bytes=budget - 1).plan()


def test_group_scale_uses_physical_register_size_for_all_tiles():
    def scaled(x, scale):
        return x * scale.repeat_interleave(32, dim=-1)

    with native_graph(
        scaled, (torch.randn(3, 64), torch.randn(3, 2)), realize=False
    ) as (_, scheduler):
        plan = TileLangKernel(scheduler.nodes[0], max_blocks=2).plan()
        assert (plan.tile_step, plan.tile_size, plan.rounds) == (32, 64, 3)
        assert plan.ub.total_bytes == 3 * 64 * 4 * 2


@pytest.mark.parametrize(
    "shape,size,versions", [((13, 65), 256, 1), ((32, 256), 1024, 2)]
)
def test_shared_dense_inputs_are_counted_once_and_bool_uses_one_byte(
    shape, size, versions
):
    args = [torch.randn(shape, dtype=torch.float16) for _ in range(2)]
    with native_graph(lambda x, y: (x + y, x > y), args, realize=False) as (
        _,
        scheduler,
    ):
        pair = FusedSchedulerNode.fuse(*scheduler.nodes)
        kernel = TileLangKernel(pair, max_blocks=4)
        plan = kernel.plan()
        assert plan.has_shared_dense_input(1)
        assert len(plan.inputs) == len(plan.outputs) == 2
        assert plan.ub.total_bytes == (3 * 2 + 1) * size * versions
        source = kernel.codegen()
        assert source.count("T.alloc_shared(") == 4
        assert f'T.alloc_shared(({size},), "uint8")' in source
        if versions == 2:
            assert all(f"{tile.name}: 2" in source for tile in plan.ub.allocations)
        else:
            assert "annotate_buffer_versions" not in source


def test_same_argument_with_distinct_accesses_has_distinct_allocations():
    with native_graph(lambda x: x[:, None] + x, (torch.randn(64),), realize=False) as (
        _,
        scheduler,
    ):
        plan = TileLangKernel(scheduler.nodes[0], max_blocks=1).plan()
        row, bias = plan.inputs
        assert row.name == bias.name and row.tile != bias.tile
        assert plan.ub.total_bytes == (64 * 2 + 64 + 64 * 2) * 4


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
