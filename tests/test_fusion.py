"""Native CPU scheduling evidence, distinct from single-LoopBody inlining.

Run with: python -m pytest -q tests/test_fusion.py
The final test compiles/runs an actual fused CPU kernel; no NPU is used.
"""

import ast
import sys
from contextlib import contextmanager, nullcontext
from functools import partial
from math import prod
from pathlib import Path
from unittest.mock import patch

import pytest
import sympy
import torch
from torch._inductor import config, lowering
from torch._inductor.codegen.cpp import CppScheduling
from torch._inductor.codegen.wrapper import AllocateLine, NullLine
from torch._inductor.debug import DebugContext
from torch._inductor.decomposition import select_decomp_table
from torch._inductor.graph import GraphLowering
from torch._inductor.scheduler import (
    FusedSchedulerNode,
    NodeUser,
    OutputNode,
    Scheduler,
    SchedulerNode,
)
from torch._inductor.virtualized import V
from torch.fx.experimental.proxy_tensor import make_fx

from tilelang_compile_npu.codegen.fusion import can_fuse_vertical, private_buffers
from tilelang_compile_npu.codegen.kernel import TileLangKernel
from tilelang_compile_npu.codegen.row import TileLangRowKernel
from tilelang_compile_npu.lowering.matmul import matmul_template
from tilelang_compile_npu.scheduling import TileLangScheduling


@contextmanager
def upstream_cpu_lowering():
    """Use PyTorch's CPU lowerings even if another test loaded TorchNPU."""
    npu_patch = sys.modules.get("torch_npu._inductor.lowering_patch")
    if npu_patch is None:
        yield
        return
    baseline = npu_patch.capture_lowering_baseline()
    # GraphLowering holds a reference to the existing registry.
    with (
        patch.dict(lowering.lowerings, baseline.lowerings_copy, clear=True),
        patch.object(lowering, "make_reduction", baseline.make_reduction),
    ):
        yield


@contextmanager
def _fusion_policy(scheduling):
    if scheduling is not None:
        # Use the complete backend policy on CPU nodes without registering
        # torch_npu, running a device kernel, or changing the CPU lowerings.
        with (
            patch(
                "torch._inductor.scheduler.get_scheduling_for_device",
                return_value=scheduling,
            ),
            patch("tilelang_compile_npu.scheduling.config", tilelang_options={}),
            patch.object(scheduling, "_vector_limits", return_value=(4, None)),
        ):
            yield
        return

    # The executable C++ fixtures keep the original vertical-only policy.
    with (
        patch.object(
            CppScheduling,
            "can_fuse_vertical",
            lambda self, left, right: can_fuse_vertical(left, right),
        ),
        patch.object(CppScheduling, "can_fuse_horizontal", return_value=False),
    ):
        yield


@contextmanager
def native_graph(
    fn, inputs, *, fuse=False, realize=True, lowering_overrides=None, scheduling=None
):
    """Lower real ATen FX, realizing intermediates before their consumers.

    The native realize-to-strides metadata prevents GraphLowering from
    inlining the chain into one LoopBody. Scheduler builds all nodes, edges,
    users (including OutputNode), and fused groups itself. Only CPU backend
    fusion policy is replaced with the policy under test.
    """
    gm = make_fx(fn, decomposition_table=select_decomp_table())(*inputs)
    if realize:
        for node in gm.graph.nodes:
            if node.op == "call_function":
                node.meta["inductor_realize_to_strides"] = True
    graph = GraphLowering(gm, inputs, is_inference=True)
    overrides = (
        patch.dict(lowering.lowerings, lowering_overrides)
        if lowering_overrides
        else nullcontext()
    )
    with (
        upstream_cpu_lowering(),
        overrides,
        V.set_graph_handler(graph),
        DebugContext(),
        config.patch(max_fusion_size=64 if fuse else 1, inplace_buffers=False),
        _fusion_policy(scheduling),
    ):
        graph.run(*inputs)
        graph.init_wrapper_code()
        scheduler = Scheduler(graph.operations)
        yield graph, scheduler


# Let reductions keep their inlined pointwise expressions unless a test
# explicitly needs separate producer nodes.
tilelang_graph = partial(
    native_graph, scheduling=TileLangScheduling, fuse=True, realize=False
)


def chain(left, bias, scale):
    return torch.relu((left + bias) * scale)


def inputs(shape=(8, 8), *, broadcast=False):
    shapes = (shape, shape[-1:], ()) if broadcast else (shape,) * 3
    return [torch.randn(size) for size in shapes]


def test_native_scheduler_fuses_three_distinct_loop_bodies():
    with native_graph(chain, inputs(), fuse=True) as (graph, scheduler):
        assert len(graph.operations) == scheduler.num_orig_nodes == 3
        assert len(scheduler.nodes) == 1
        (fused,) = scheduler.nodes
        assert isinstance(fused, FusedSchedulerNode)
        nodes = fused.get_nodes()
        assert len(nodes) == 3
        assert all(isinstance(node, SchedulerNode) for node in nodes)
        assert len({id(node._body) for node in nodes}) == 3
        assert private_buffers(fused) == {"buf0", "buf1"}
        assert isinstance(scheduler.name_to_buf["buf2"].users[0].node, OutputNode)


@pytest.mark.parametrize(
    "model, nodes, indirect, masked",
    [
        (lambda x, i: x + (i ^ 3).float(), 3, False, False),
        (lambda x, i: torch.gather(x, 1, i).relu(), 2, True, False),
        (lambda x, i: torch.nn.functional.pad(x, (2, 1)) + 0.5, 2, False, True),
    ],
)
def test_typed_pointwise_scheduler_eliminates_intermediates(
    model, nodes, indirect, masked
):
    inputs = [torch.randn(5, 67), torch.randint(0, 67, (5, 67))]
    # Force distinct LoopBodies so this test cannot pass from FX inlining.
    with native_graph(model, inputs, fuse=True, scheduling=TileLangScheduling) as (
        _,
        scheduler,
    ):
        (group,) = scheduler.nodes
        assert isinstance(group, FusedSchedulerNode)
        assert len(group.get_nodes()) == nodes
        kernel = TileLangKernel(
            group, max_blocks=8, eliminated_buffers=private_buffers(group)
        )
        source = kernel.codegen()
        assert len(kernel.removed_buffers) == nodes - 1
        assert kernel.removed_buffers.isdisjoint(kernel.call_args)
        assert source.count("T.SimdVF(") == 1 + masked
        assert source.count("for vector in T.serial(") == 1
        assert source.count("T.SimtVF(") == int(indirect)


@pytest.mark.parametrize("fuse", [False, True])
def test_native_broadcast_and_scalar_fuse_different_replay_ranges(fuse):
    arguments = inputs((2, 3, 65), broadcast=True)
    assert [tuple(arg.shape) for arg in arguments] == [(2, 3, 65), (65,), ()]
    with native_graph(chain, arguments, fuse=fuse) as (graph, scheduler):
        assert len(graph.operations) == scheduler.num_orig_nodes == 3
        if fuse:
            (fused,) = scheduler.nodes
            assert isinstance(fused, FusedSchedulerNode)
            nodes = fused.get_nodes()
            assert private_buffers(fused) == {"buf0", "buf1"}
        else:
            nodes = scheduler.nodes
            # C++ fusion can resplit consumer loops; inspect original domains.
            assert [node.get_ranges() for node in nodes] == [
                ([6, 65], []),
                ([390], []),
                ([390], []),
            ]
            assert can_fuse_vertical(nodes[0], nodes[1])
        assert len(nodes) == len({id(node._body) for node in nodes}) == 3
        assert all(isinstance(node, SchedulerNode) for node in nodes)
        assert all(tuple(node.node.data.get_size()) == (2, 3, 65) for node in nodes)


def test_plain_expression_can_inline_and_is_not_fusion_evidence():
    with native_graph(chain, inputs(), realize=False) as (graph, scheduler):
        assert len(graph.operations) == len(scheduler.nodes) == 1
        assert isinstance(scheduler.nodes[0], SchedulerNode)
        assert private_buffers(scheduler.nodes[0]) == set()


@pytest.mark.parametrize("broadcast", [False, True])
def test_fused_groups_can_extend_in_either_direction(broadcast):
    arguments = inputs((2, 3, 65), broadcast=True) if broadcast else inputs()
    with native_graph(chain, arguments) as (_, scheduler):
        first, second, third = scheduler.nodes
        assert can_fuse_vertical(first, second)
        assert not can_fuse_vertical(first, third)
        assert not can_fuse_vertical(second, first)
        assert not can_fuse_vertical(first, first)
        assert can_fuse_vertical(FusedSchedulerNode.fuse(first, second), third)
        assert can_fuse_vertical(first, FusedSchedulerNode.fuse(second, third))


def test_flattened_private_producer_fuses_across_original_shapes():
    def reshape_chain(left, bias, scale):
        return (left + bias).reshape(64) * scale.reshape(64)

    with tilelang_graph(reshape_chain, inputs(), realize=True) as (_, scheduler):
        (group,) = scheduler.nodes
        first, second = group.get_nodes()
        assert tuple(first.node.data.get_size()) == (8, 8)
        assert tuple(second.node.data.get_size()) == (64,)
        assert first.get_ranges() == second.get_ranges() == ([64], [])
        assert first.group == second.group
        assert private_buffers(group) == first.get_buffer_names()


@pytest.mark.parametrize(
    "scale",
    [
        pytest.param(torch.zeros(65), id="incompatible-period"),
        pytest.param(torch.zeros(391)[1:].view(6, 65), id="offset"),
        pytest.param(torch.zeros(65, 6).T, id="non-contiguous"),
    ],
)
def test_vertical_reshape_still_requires_valid_external_reads(scale):
    def model(x, y, z):
        t = x + y
        return t, t.view(6, 65) * z

    args = [torch.randn(390), torch.randn(390), scale]
    with tilelang_graph(model, args) as (graph, scheduler):
        first, second = scheduler.nodes
        # The producer edge is linear. Only the joint plan sees z's layout
        # and whether the producer's row width can represent its period.
        assert can_fuse_vertical(first, second)
        backend = scheduler.get_backend(first.get_device())
        assert not backend.can_fuse_vertical(first, second)
        assert not graph.removed_buffers and not graph.wrapper_code.lines


def test_transposed_producer_access_cannot_be_replaced_by_current_register():
    def transpose_chain(left, bias, scale):
        return (left + bias).t() * scale

    with native_graph(transpose_chain, inputs()) as (_, scheduler):
        first, second = scheduler.nodes
        assert first.node.data.get_size() == second.node.data.get_size()
        assert not can_fuse_vertical(first, second)


@pytest.mark.parametrize("access", ["reshape", "transpose", "reverse"])
def test_different_replay_ranges_require_same_flat_access(access):
    def model(left, bias, scale):
        intermediate = left + bias
        if access == "reshape":
            intermediate = intermediate.reshape(-1)
        elif access == "transpose":
            intermediate = intermediate.transpose(0, 1)
        else:
            intermediate = intermediate.flip((0, 1, 2))
        return intermediate * scale

    shape = (3, 3, 65) if access == "transpose" else (2, 3, 65)
    with native_graph(model, inputs(shape, broadcast=True)) as (_, scheduler):
        first, second, *_ = scheduler.nodes
        assert first.get_ranges() == ([prod(shape[:-1]), 65], [])
        assert second.get_ranges() == ([prod(shape)], [])
        assert can_fuse_vertical(first, second) == (access == "reshape")


@pytest.mark.parametrize("horizontal", [False, True])
@pytest.mark.parametrize(
    "fn",
    [
        pytest.param(lambda x, b, s: (x + b, x * s), id="pointwise"),
        pytest.param(lambda x, b, s: (x + b[0], x * s), id="different-loop-ranges"),
        pytest.param(lambda x, b, s: (x.sum(-1), x.amax(-1)), id="row"),
        pytest.param(lambda x, b, s: (x.sum(-1), x.square().sum(-1)), id="square-sum"),
    ],
)
def test_independent_siblings_require_horizontal_fusion(fn, horizontal):
    with (
        nullcontext()
        if horizontal
        else patch.object(
            TileLangScheduling, "can_fuse_horizontal", return_value=False
        ),
        tilelang_graph(fn, inputs((13, 65))) as (graph, scheduler),
    ):
        assert scheduler.num_orig_nodes == 2
        assert len(scheduler.nodes) == (1 if horizontal else 2)
        first, second = (n for group in scheduler.nodes for n in group.get_nodes())
        assert not (first.get_operation_names() & second.ancestors)
        assert not (second.get_operation_names() & first.ancestors)
        assert not graph.removed_buffers
        assert not graph.wrapper_code.lines
        backend = scheduler.get_backend(first.get_device())
        assert not backend.can_fuse_vertical(first, second)
        assert not backend.can_fuse_vertical(second, first)
        if not first.is_reduction():
            assert not can_fuse_vertical(first, second)
        if horizontal:
            (fused,) = scheduler.nodes
            assert isinstance(fused, FusedSchedulerNode)
            assert not private_buffers(fused)
            assert fused.get_buffer_names() == set(graph.get_output_names())


def assert_horizontal_rejected(a, b):
    # Check both orders directly, even when Inductor would skip the pair.
    backend = a.scheduler.get_backend(a.get_device())
    assert not backend.can_fuse_horizontal(a, b)
    assert not backend.can_fuse_horizontal(b, a)


def test_scheduler_keeps_compatible_siblings_on_different_streams_separate():
    def siblings(x, b, s):
        return x + b, x * s

    with tilelang_graph(siblings, inputs(), fuse=False) as (_, scheduler):
        a, b = scheduler.nodes
        with config.patch(max_fusion_size=64):
            assert scheduler.can_fuse(a, b)
            scheduler.node_to_stream.update({a: 0, b: 1})
            scheduler._multi_stream_nodes = True
            assert not scheduler.can_fuse(a, b)


@pytest.mark.parametrize(
    "fn",
    [
        pytest.param(lambda x, b, s: (x + 1, b * 2), id="disjoint"),
        pytest.param(lambda x, b, s: (x + s[0, 0], b * s[0, 0]), id="scalar-only"),
        pytest.param(lambda x, b, s: (x + s[0], b * s[0]), id="bias-only"),
        pytest.param(lambda x, b, s: (x[:4] + b[:4], x[:4] * s[:4]), id="slice-only"),
        pytest.param(lambda x, b, s: (x + b, x.flatten() * s.flatten()), id="reshape"),
        pytest.param(lambda x, b, s: (x + b, x.flip((0, 1)) * s), id="reverse"),
        pytest.param(lambda x, b, s: (x + b, x.t() * s), id="transpose"),
        pytest.param(
            lambda x, b, s: (x + b, x * s.flip((0, 1))), id="unsupported-replay"
        ),
        pytest.param(lambda x, b, s: (x + b, x.sum(-1)), id="mixed-flat-pointwise"),
        pytest.param(
            lambda x, b, s: ((x + s[:, :1]).sum(-1), (b * s[:, :1]).amax(-1)),
            id="row-scalar-only",
        ),
    ],
)
def test_horizontal_guard_requires_compatible_shared_reads(fn):
    with tilelang_graph(fn, inputs(), fuse=False) as (_, scheduler):
        assert_horizontal_rejected(*scheduler.nodes)


@pytest.mark.parametrize(
    "rows,width,fuse",
    [
        (8192, 8, False),
        (8192, 32, False),
        (8192, 64, False),
        (8192, 48, True),
        (13, 65, True),
        (128, 128, True),
    ],
)
def test_mixed_pair_preserves_pointwise_tiling(rows, width, fuse):
    def model(x, w):
        return x * w, x.sum(-1)

    args = [torch.randn(rows, width), torch.randn(width)]
    with tilelang_graph(model, args) as (graph, scheduler):
        assert scheduler.num_orig_nodes == 2
        assert len(scheduler.nodes) == (1 if fuse else 2)
        a, b = (n for group in scheduler.nodes for n in group.get_nodes())
        backend = scheduler.get_backend(a.get_device())
        assert backend.can_fuse_horizontal(a, b) == fuse
        assert backend.can_fuse_horizontal(b, a) == fuse
        assert not graph.removed_buffers and not graph.wrapper_code.lines


def test_mixed_pair_requires_shared_varying_vector():
    def model(x, y, w):
        return x + w, (y * w).sum(-1)

    args = [torch.randn(13, 65), torch.randn(13, 65), torch.randn(65)]
    with tilelang_graph(model, args, realize=False, fuse=False) as (_, scheduler):
        assert_horizontal_rejected(*scheduler.nodes)


@pytest.mark.parametrize("broadcast_row", [False, True])
def test_horizontal_row_shares_only_matching_tiles(broadcast_row):
    def model(x, b):
        scale = b[:, None] if broadcast_row else b
        return (x + b).sum(-1), (x * scale).amax(-1)

    args = [torch.randn(64, 64), torch.randn(64)]
    with tilelang_graph(model, args) as (graph, scheduler):
        assert scheduler.num_orig_nodes == 2
        (group,) = scheduler.nodes
        assert isinstance(group, FusedSchedulerNode)
        assert not graph.removed_buffers and not graph.wrapper_code.lines
        kernel = TileLangRowKernel(group.get_nodes(), max_blocks=1)
        plan = kernel.plan()
        assert set(plan.inputs) == set(graph.graph_input_names)
        assert set(plan.outputs) == group.get_buffer_names()
        left, right = plan.phases
        shared = set(left.inputs).intersection(right.inputs)
        assert len(shared) == (1 if broadcast_row else 2)
        assert all(tile.elements == 64 for tile in shared)
        assert len(plan.input_tiles) == (3 if broadcast_row else 2)


def test_different_reads_of_the_same_input_do_not_justify_row_fusion():
    def model(x, y, b):
        return (x + b).sum(-1), (y * b[:, None]).amax(-1)

    args = [torch.randn(64, 64), torch.randn(64, 64), torch.randn(64)]
    with tilelang_graph(model, args, fuse=False) as (_, scheduler):
        plan = TileLangRowKernel(scheduler.nodes, max_blocks=1).plan()
        assert len(plan.inputs) == 3 and len(plan.input_tiles) == 4
        assert not plan.has_shared_row_input(1)
        assert_horizontal_rejected(*scheduler.nodes)


@pytest.mark.parametrize(
    "fn",
    [
        pytest.param(lambda x, b, s: (x + b, x * s, x - s), id="three-siblings"),
        pytest.param(
            lambda x, b, s: ((x + b).sum(-1), (x * s).amax(-1), x.amin(-1)),
            id="three-reductions",
        ),
    ],
)
def test_horizontal_fusion_absorbs_a_third_sibling(fn):
    with tilelang_graph(fn, inputs((13, 65))) as (graph, scheduler):
        (group,) = scheduler.nodes
        assert len(group.get_nodes()) == scheduler.num_orig_nodes == 3
        assert group.get_buffer_names() == set(graph.get_output_names())


def test_horizontal_fusion_only_extends_simple_reduction_groups():
    def model(x):
        return x.sum(-1), x.square().sum(-1)

    with tilelang_graph(model, [torch.randn(13, 65)], realize=True) as (_, scheduler):
        assert sorted(len(n.get_nodes()) for n in scheduler.nodes) == [1, 2]


@pytest.mark.parametrize(
    "fn",
    [
        pytest.param(lambda x: (x + 1, x * 2, x - 1), id="pointwise"),
        pytest.param(lambda x: (x.sum(-1), x.amax(-1), x.amin(-1)), id="row"),
    ],
)
def test_horizontal_group_must_fit_the_combined_ub_budget(fn):
    with tilelang_graph(fn, [torch.randn(1, 64)], fuse=False) as (_, scheduler):
        a, b, c = scheduler.nodes
        backend = scheduler.get_backend(a.get_device())
        group = FusedSchedulerNode.fuse(a, b)
        # One input and three visible outputs, each padded to one register.
        required = 4 * 64 * 4
        with patch.object(backend, "_vector_limits", return_value=(4, required - 1)):
            assert backend.can_fuse_horizontal(a, b)
            assert_horizontal_rejected(group, c)
        with patch.object(backend, "_vector_limits", return_value=(4, required)):
            assert backend.can_fuse_horizontal(group, c)


def test_horizontal_fusion_checks_all_members_on_both_sides():
    def model(x, y, z):
        return x + 1, x - y, z * y, z + 2

    with tilelang_graph(model, inputs(), fuse=False) as (_, scheduler):
        a, b, c, d = scheduler.nodes
        left, right = FusedSchedulerNode.fuse(a, b), FusedSchedulerNode.fuse(c, d)
        backend = scheduler.get_backend(a.get_device())
        assert backend.can_fuse_horizontal(left, right)
        assert backend.can_fuse_horizontal(right, left)
        assert_horizontal_rejected(left, FusedSchedulerNode.fuse(b, c))
        for attr in ("has_side_effects", "has_aliasing_or_mutation"):
            with patch.object(b, attr, return_value=True):
                assert_horizontal_rejected(left, right)
        scheduler.node_to_stream[b] = 1
        assert_horizontal_rejected(left, right)


@pytest.mark.parametrize(
    "fn,shapes",
    [
        pytest.param(
            lambda x, y, b: (x + b, x - b, y * b),
            [(13, 65), (13, 65), (65,)],
            id="only-bias-across-groups",
        ),
        pytest.param(
            lambda x: (x[:, :65].sum(-1), x[:, :65].amax(-1), x[:, 65:].amin(-1)),
            [(13, 130)],
            id="different-row-slice",
        ),
        pytest.param(
            lambda x: (x + 1, x - 1, x.flatten() * 2),
            [(13, 65)],
            id="different-output-domain",
        ),
    ],
)
def test_internal_reuse_does_not_justify_group_fusion(fn, shapes):
    args = [torch.randn(shape) for shape in shapes]
    with tilelang_graph(fn, args, fuse=False) as (_, scheduler):
        a, b, c = scheduler.nodes
        assert scheduler.get_backend(a.get_device()).can_fuse_horizontal(a, b)
        assert_horizontal_rejected(FusedSchedulerNode.fuse(a, b), c)


def test_group_fusion_rejects_an_indirect_dependency_on_one_member():
    def model(x):
        a, b = x + 1, x - 1
        return a, b, torch.relu(b) * x

    with tilelang_graph(model, [torch.randn(13, 65)], realize=True, fuse=False) as (
        _,
        scheduler,
    ):
        a, b, _, last = scheduler.nodes
        assert b.get_name() in last.ancestors
        assert not b.get_buffer_names() & last.used_buffer_names()
        assert_horizontal_rejected(FusedSchedulerNode.fuse(a, b), last)


def test_horizontal_fusion_rechecks_original_indices_inside_a_group():
    def model(x, y, z):
        t = x + y
        return t, t.t() * z, x - z

    with tilelang_graph(model, inputs(), fuse=False) as (_, scheduler):
        a, b, c = scheduler.nodes
        assert_horizontal_rejected(FusedSchedulerNode.fuse(a, b), c)


def test_vertical_fork_does_not_require_horizontal_fusion():
    def fork(x, b, s):
        t = x + b
        return t * s, t - s

    with (
        patch.object(TileLangScheduling, "can_fuse_horizontal", return_value=False),
        tilelang_graph(fork, inputs(), realize=True) as (_, scheduler),
    ):
        (fused,) = scheduler.nodes
        assert len(fused.get_nodes()) == scheduler.num_orig_nodes == 3
        assert private_buffers(fused) == {"buf0"}


def test_horizontal_guard_rejects_dependencies_even_with_a_shared_read():
    def model(x, b, s):
        t = x + b
        return t, (t * x) * x

    with tilelang_graph(model, inputs(), realize=True, fuse=False) as (_, scheduler):
        producer, direct, indirect = scheduler.nodes
        for consumer in (direct, indirect):
            assert producer.get_name() in consumer.ancestors
            assert_horizontal_rejected(producer, consumer)


def test_horizontal_guard_rejects_concat_slice_writers():
    def concat(x, b, s):
        return torch.cat((x + b, x * s), dim=-1)

    with (
        config.patch(comprehensive_padding=False),
        tilelang_graph(concat, inputs()) as (_, scheduler),
    ):
        a, b, _ = scheduler.nodes
        assert a.has_aliasing_or_mutation() and b.has_aliasing_or_mutation()
        assert_horizontal_rejected(a, b)


def test_horizontal_guard_rejects_matmul_templates():
    def siblings(x, b, s):
        return x @ b, x * s

    overrides = {torch.ops.aten.mm.default: matmul_template}
    with patch.object(torch, "npu", create=True) as npu:
        npu.get_device_properties.return_value.cube_core_num = 24
        with tilelang_graph(
            siblings, inputs((32, 32)), lowering_overrides=overrides
        ) as (_, scheduler):
            a, b = scheduler.nodes
            assert a.is_template() or b.is_template()
            assert_horizontal_rejected(a, b)


def test_reduction_is_rejected():
    def reduce_chain(left, bias, scale):
        return (left + bias).sum(dim=1) * scale[:, 0]

    with native_graph(reduce_chain, inputs()) as (_, scheduler):
        first, reduction, third = scheduler.nodes
        assert reduction.is_reduction()
        assert not can_fuse_vertical(first, reduction)
        assert not can_fuse_vertical(reduction, third)


def test_symbolic_original_shape_is_rejected_even_with_static_loop_ranges():
    with native_graph(chain, inputs()) as (_, scheduler):
        first, second, _ = scheduler.nodes
        # Start with fully initialized native objects, changing only the
        # original shape to isolate the static-domain guard.
        first.node.data.ranges[0] = sympy.Symbol("n", integer=True, positive=True)
        assert not can_fuse_vertical(first, second)


@pytest.mark.parametrize("sizes", [[8, 8], [63], [65]])
def test_incompatible_replay_ranges_are_rejected(sizes):
    with native_graph(chain, inputs()) as (_, scheduler):
        first, second, _ = scheduler.nodes
        second._sizes = (list(map(sympy.Integer, sizes)), [])
        assert not can_fuse_vertical(first, second)


def test_mutation_uses_native_scheduler_and_buffer_protocol():
    def mutate(left, bias, scale):
        left.add_(bias)
        return left * scale

    with tilelang_graph(mutate, inputs(), fuse=False, realize=True) as (_, scheduler):
        assert scheduler.mutation_renames
        mutating = [node for node in scheduler.nodes if node.has_aliasing_or_mutation()]
        assert mutating
        for first in scheduler.nodes:
            for second in scheduler.nodes:
                if first in mutating or second in mutating:
                    assert not can_fuse_vertical(first, second)
                    assert_horizontal_rejected(first, second)
        fused = FusedSchedulerNode(scheduler, list(scheduler.nodes))
        assert all(
            buffer.get_name() not in private_buffers(fused)
            for node in mutating
            for buffer in node.get_outputs()
        )


def test_native_side_effect_attribute_is_respected():
    with native_graph(chain, inputs()) as (_, scheduler):
        first, second, _ = scheduler.nodes
        with patch.object(first, "has_side_effects", return_value=True):
            assert not can_fuse_vertical(first, second)
            assert private_buffers(FusedSchedulerNode.fuse(first, second)) == set()


def test_graph_output_intermediate_remains_a_kernel_output():
    def multi_output(left, bias, scale):
        intermediate = left + bias
        return intermediate, torch.relu(intermediate * scale)

    with native_graph(multi_output, inputs(), fuse=True) as (_, scheduler):
        (fused,) = scheduler.nodes
        assert len(fused.get_nodes()) == 3
        assert private_buffers(fused) == {"buf1"}
        assert any(
            isinstance(user.node, OutputNode)
            for user in scheduler.name_to_buf["buf0"].users
        )


def test_outside_extern_user_keeps_intermediate_visible():
    from torch._inductor import ir
    from torch._subclasses.fake_tensor import FakeTensorMode

    def extern_consumer(left, bias, scale):
        intermediate = left + bias
        return intermediate * scale, torch.mm(intermediate, scale)

    # Keep a real CPU extern user without invoking unrelated MM autotuning.
    mm = torch.ops.aten.mm.default
    fallback = lowering.fallback_handler(mm, add_to_fallback_set=False)
    with (
        V.set_fake_mode(FakeTensorMode()),
        native_graph(extern_consumer, inputs(), lowering_overrides={mm: fallback}) as (
            _,
            scheduler,
        ),
    ):
        first, second, external = scheduler.nodes
        assert external.is_extern()
        assert isinstance(external.node, ir.FallbackKernel)
        assert external.get_device() == torch.device("cpu")
        assert not can_fuse_vertical(first, external)
        assert any(
            user.node is external for user in scheduler.name_to_buf["buf0"].users
        )
        assert private_buffers(FusedSchedulerNode.fuse(first, second)) == set()


def test_outside_pointwise_user_keeps_intermediate_visible():
    def fork(left, bias, scale):
        intermediate = left + bias
        return intermediate * scale, intermediate - scale

    with native_graph(fork, inputs()) as (_, scheduler):
        first, second, third = scheduler.nodes
        assert private_buffers(FusedSchedulerNode.fuse(first, second)) == set()
        assert private_buffers(
            FusedSchedulerNode(scheduler, [first, second, third])
        ) == {"buf0"}


def test_weak_ordering_user_does_not_require_intermediate_storage():
    with native_graph(chain, inputs()) as (_, scheduler):
        first, second, third = scheduler.nodes
        fused = FusedSchedulerNode.fuse(first, second)
        buffer = scheduler.name_to_buf["buf0"]
        buffer.set_users([*buffer.users, NodeUser(third, is_weak=True)])
        assert scheduler.can_buffer_be_removed_through_fusion(
            "buf0", fused.get_operation_names()
        )
        assert private_buffers(fused) == {"buf0"}


def test_outside_dependency_path_cannot_be_folded_into_producer():
    def model(left, bias, scale):
        intermediate = left + bias
        transposed = intermediate.t().contiguous()
        return transposed * scale + intermediate

    with native_graph(model, inputs()) as (_, scheduler):
        first, *_, last = scheduler.nodes
        assert first.get_buffer_names() & {dep.name for dep in last.read_writes.reads}
        assert not scheduler.can_fuse_vertical(first, last)
        assert not can_fuse_vertical(first, last)


def test_reconvergent_chain_keeps_both_reads_in_one_fused_group():
    def model(left, bias, scale):
        intermediate = left + bias
        return intermediate * scale + intermediate

    with native_graph(model, inputs(), fuse=True) as (_, scheduler):
        (fused,) = scheduler.nodes
        assert isinstance(fused, FusedSchedulerNode)
        assert len(fused.get_nodes()) == 3
        assert private_buffers(fused) == {"buf0", "buf1"}


def test_real_outside_users_and_missing_users_keep_intermediate_storage():
    with native_graph(chain, inputs()) as (_, scheduler):
        first, second, third = scheduler.nodes
        fused = FusedSchedulerNode.fuse(first, second)
        buffer = scheduler.name_to_buf["buf0"]
        assert private_buffers(fused) == {"buf0"}
        buffer.set_users([*buffer.users, NodeUser(third)])
        assert private_buffers(fused) == set()
        buffer.set_users([])
        assert private_buffers(fused) == set()
        assert private_buffers(object()) == set()
        assert not can_fuse_vertical(object(), second)


@pytest.mark.parametrize("mutation_map", ["mutation_renames", "mutation_real_name"])
def test_native_mutation_name_maps_prevent_removal(mutation_map):
    with native_graph(chain, inputs()) as (_, scheduler):
        first, second, _ = scheduler.nodes
        fused = FusedSchedulerNode.fuse(first, second)
        getattr(scheduler, mutation_map)["buf0"] = "original"
        assert private_buffers(fused) == set()


@pytest.mark.parametrize("publish_before_mark_run", [False, True])
def test_native_mark_run_and_removed_buffer_allocation_protocol(
    publish_before_mark_run,
):
    with native_graph(chain, inputs()) as (graph, scheduler):
        fused = FusedSchedulerNode(scheduler, list(scheduler.nodes))
        eliminated = private_buffers(fused)
        scheduler.nodes = [fused]
        scheduler.current_node = fused
        if publish_before_mark_run:
            graph.removed_buffers.update(eliminated)
        for node in fused.get_nodes():
            node.mark_run()
        allocation_lines = [
            line for line in graph.wrapper_code.lines if isinstance(line, AllocateLine)
        ]
        allocated = {line.node.get_name() for line in allocation_lines}
        if publish_before_mark_run:
            assert allocated == {"buf2"}
        else:
            assert allocated == {"buf0", "buf1", "buf2"}
            graph.removed_buffers.update(eliminated)
            # AllocateLine.plan checks removed_buffers before consulting state.
            for line in allocation_lines:
                if line.node.get_name() in eliminated:
                    assert isinstance(line.plan(None), NullLine)


@pytest.mark.parametrize("broadcast", [False, True])
@pytest.mark.parametrize("keep_intermediate", [False, True])
def test_actual_fused_cpu_kernel_eliminates_private_allocations(
    keep_intermediate, broadcast
):
    """Executable native fusion fixture, not an emulator or a two-node stub.

    The numerical/codegen path here is Inductor C++; TileLang replay and NPU
    memory traffic require separate integration/device acceptance.
    """

    def model(left, bias, scale):
        intermediate = left + bias
        result = torch.relu(intermediate * scale)
        return (intermediate, result) if keep_intermediate else (result,)

    arguments = inputs((2, 3, 65), broadcast=True) if broadcast else inputs((4, 64))
    with native_graph(model, arguments, fuse=True) as (graph, scheduler):
        assert len(graph.operations) == scheduler.num_orig_nodes == 3
        assert len(scheduler.nodes) == 1
        expected_private = {"buf1"} if keep_intermediate else {"buf0", "buf1"}
        assert private_buffers(scheduler.nodes[0]) == expected_private
        module = graph.compile_to_module()
        actual = module.call(list(arguments))
        torch.testing.assert_close(actual, model(*arguments))
        assert expected_private <= graph.removed_buffers
        wrapper = Path(module.__file__).read_text()
        # Inspect the executable Python call body, excluding C++ string literals.
        tree = ast.parse(wrapper)
        call = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "call"
        )
        names = {node.id for node in ast.walk(call) if isinstance(node, ast.Name)}
        assert not names & expected_private
        expected_outputs = {"buf0", "buf2"} if keep_intermediate else {"buf2"}
        assert expected_outputs <= names
        calls = [
            node
            for node in ast.walk(call)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id.startswith("cpp_fused_")
        ]
        assert len(calls) == 1


def test_equal_shapes_and_ranges_still_require_same_iteration_access():
    def reversed_chain(left, bias, scale):
        return (left + bias).flip((0, 1)) * scale

    with native_graph(reversed_chain, inputs()) as (_, scheduler):
        first, reverse, _ = scheduler.nodes
        assert first.node.data.get_size() == reverse.node.data.get_size()
        assert first.get_ranges() == reverse.get_ranges() == ([64], [])
        assert not can_fuse_vertical(first, reverse)


def test_torch_compile_can_force_distinct_nodes_before_native_fusion():
    """A complete CPU model/hook recipe for the main agent's NPU acceptance."""
    before, after = [], []

    def realize_pointwise(graph):
        for node in graph.nodes:
            if node.op == "call_function" and node.target in {
                torch.ops.aten.add.Tensor,
                torch.ops.aten.mul.Tensor,
                torch.ops.aten.relu.default,
            }:
                node.meta["inductor_realize_to_strides"] = True

    def capture_before(nodes):
        before.append(list(nodes))
        return nodes

    def capture_after(nodes):
        after.append(list(nodes))
        return nodes

    arguments = inputs((4, 64))
    with (
        patch.object(
            CppScheduling,
            "can_fuse_vertical",
            lambda self, left, right: can_fuse_vertical(left, right),
        ),
        patch.object(CppScheduling, "can_fuse_horizontal", return_value=False),
        torch.inference_mode(),
    ):
        # Per-compile options are applied after TorchNPU selects its backend.
        compiled = torch.compile(
            chain,
            backend="inductor",
            dynamic=False,
            fullgraph=True,
            options={
                "post_grad_custom_post_pass": realize_pointwise,
                "_pre_fusion_custom_pass": capture_before,
                "_post_fusion_custom_pass": capture_after,
                "inplace_buffers": False,
                "fx_graph_cache": False,
            },
        )
        torch.testing.assert_close(compiled(*arguments), chain(*arguments))
    assert len(before) == len(after) == 1
    assert len(before[0]) == 3
    assert all(isinstance(node, SchedulerNode) for node in before[0])
    assert len(after[0]) == 1
    assert isinstance(after[0][0], FusedSchedulerNode)
    assert len(after[0][0].get_nodes()) == 3
    assert len(private_buffers(after[0][0])) == 2
