"""Adaptive SIMD DMA sizing, per-core work and initialized vector loads."""

from math import prod
from random import Random
from unittest.mock import patch

import pytest
import torch
from test_codegen import make_kernel
from test_fusion import tilelang_graph
from test_matmul_epilogue import offline_codegen as offline_codegen
from test_row_fusion import single_kernel_source
from torch._inductor import config, virtualized
from torch._inductor.virtualized import V

from tilelang_compile_npu import scheduling
from tilelang_compile_npu.codegen.indexing import Access
from tilelang_compile_npu.codegen.kernel import TileLangKernel
from tilelang_compile_npu.codegen.pointwise_plan import _peak_elements, plan_pointwise
from tilelang_compile_npu.codegen.resources import UBBudgetExceeded
from tilelang_compile_npu.compiler import compile_kernel

CAPACITY = 253952


def plan_for(
    shape,
    *,
    cores=56,
    capacity=CAPACITY,
    inputs=1,
    outputs=1,
    bias=False,
    owns=True,
    vector_ops=48,
    **kwargs,
):
    dense = Access("dense", shape, prod(shape), torch.float32)
    reads = [(f"x{i}", dense, f"in{i}") for i in range(inputs)]
    if bias:
        w = shape[-1]
        reads.append(("b", Access("bias", (w,), w, torch.float32), "bias"))
    return plan_pointwise(
        shape,
        tuple(reads),
        tuple((f"y{i}", dense, f"out{i}") for i in range(outputs)),
        (),
        dense_reads=(),
        max_blocks=cores,
        allow_packing=True,
        ub_capacity_bytes=capacity,
        allow_large_tiles=owns,
        vector_ops=vector_ops,
        **kwargs,
    )


@pytest.mark.parametrize("cores", [8, 28, 56, 64, 72])
def test_adaptive_threshold_and_lane_alignment(cores):
    threshold = 16 * cores * 1024
    for delta in (-64, -1, 1, 64):
        plan = plan_for((threshold + delta,), cores=cores)
        assert plan == plan_for((threshold + delta,), cores=cores, owns=False)
    plan = plan_for((threshold,), cores=cores)
    assert (plan.tile_size, plan.grid, plan.rounds) == (4096, cores, 4)


@pytest.mark.parametrize(
    "n, size, rounds, last",
    [(1154048, 3456, 6, 54), (4194304, 3968, 19, 50)],
)
def test_large_dense_plan_and_codegen(
    n, size, rounds, last, offline_codegen, monkeypatch
):
    plan = plan_for((n,))
    assert (plan.tile_size, plan.rounds, plan.ub.total_bytes) == (
        size,
        rounds,
        16 * size,
    )
    assert plan.tile_count - (rounds - 1) * plan.grid == last
    monkeypatch.setattr(scheduling, "vector_ub_capacity", lambda soc: CAPACITY)

    def fn(x):
        return torch.nn.functional.gelu(x) + x

    a, b = [
        single_kernel_source(offline_codegen(fn, (torch.empty(n),), target))
        for target in ("ascend", "pto")
    ]
    assert a == b
    assert a.count(f"T.alloc_shared(({size},)") == 2
    assert "T.annotate_buffer_versions" in a and "T.fill(" not in a
    assert f"T.Pipelined({rounds}, num_stages=2)" in a
    assert "T.ceildiv(valid, 64)" in a and "[:valid]" in a
    assert a.count("T.simd.vmadd(") == 14


@pytest.mark.parametrize(
    "shape, bias, size, rounds",
    [
        ((4093,), False, 128, 1),
        ((153600,), False, 1024, 3),
        ((917568,), False, 1024, 17),
        ((422, 2176), True, 768, 23),
        ((512, 3072), True, 1024, 28),
        ((1024, 1025), True, 576, 37),
    ],
)
def test_reject_small_partial_or_imbalanced_tiles(shape, bias, size, rounds):
    plan = plan_for(shape, bias=bias)
    assert plan == plan_for(shape, bias=bias, owns=False)
    assert (plan.tile_size, plan.rounds) == (size, rounds)


@pytest.mark.parametrize(
    "size", [1048576, 1048576 + 64, 1572864, 2097152, 64 * 56 * 1024, 4194304, 7864320]
)
def test_short_shared_body_keeps_the_original_source(size):
    def fn(x):
        return x + x, x * x

    with tilelang_graph(fn, (torch.empty(size),)) as (_, scheduler):
        (node,) = scheduler.nodes
        base = TileLangKernel(node, max_blocks=56)
        candidate = TileLangKernel(node, max_blocks=56, ub_capacity_bytes=CAPACITY)
        assert candidate.plan() == base.plan()
        assert candidate.codegen() == base.codegen()


def test_gather_without_staging_does_not_expand(offline_codegen, monkeypatch):
    def fn(x, y, i):
        return torch.gather(x, 0, i) + y

    args = (
        torch.empty(4194304),
        torch.empty(4194304),
        torch.empty(4194304, dtype=torch.int64),
    )
    sources = []
    for capacity in (None, CAPACITY):
        monkeypatch.setattr(
            scheduling, "vector_ub_capacity", lambda soc, cap=capacity: cap
        )
        sources.append(single_kernel_source(offline_codegen(fn, args, "ascend")))
    assert sources[0] == sources[1]
    assert "T.SimtVF(threads=1024)" in sources[0]


def test_peak_matches_cyclic_tile_assignment():
    random = Random(84)
    for _ in range(160):
        shape = random.randint(1, 960), random.randint(17, 192) * 64
        cores = random.choice((8, 28, 56, 64, 72))
        baseline = plan_for(shape, cores=cores, bias=True, owns=False)
        plan = plan_for(shape, cores=cores, bias=True)
        work = [0] * plan.grid
        cursor = 0
        for tile in range(plan.tile_count):
            row, segment = divmod(tile, plan.tiles_per_row)
            col = segment * plan.tile_step
            assert row * plan.width + col == cursor
            valid = min(plan.width - col, plan.tile_size)
            assert 0 < valid <= plan.tile_size and valid % 64 == 0
            cursor += valid
            work[tile % plan.grid] += valid
        assert cursor == sum(work) == plan.numel
        assert max(work) == _peak_elements(plan) <= _peak_elements(baseline)
        assert plan.rounds * plan.tile_size <= baseline.rounds * baseline.tile_size
        assert plan.ub.total_bytes <= CAPACITY


@pytest.mark.parametrize("n", [0, 1, 63, 64, 65, 1023, 1024, 1025, 1154047, 1154049])
def test_baseline_plan_for_empty_small_or_partial_vectors(n):
    assert plan_for((n,)) == plan_for((n,), owns=False)


@pytest.mark.parametrize("capacity", [131072, 129025, 129024, 129023])
def test_five_input_capacity_boundary(capacity):
    # Shrinking 2688 by one vector would add a round and exceed the original
    # work bound. The next admissible plan is 2048, not the largest that fits.
    p = plan_for((4194304,), inputs=5, capacity=capacity)
    if capacity >= 129024:
        assert (p.tile_size, p.rounds, p.ub.total_bytes) == (2688, 28, 129024)
    else:
        assert (p.tile_size, p.rounds, p.ub.total_bytes) == (2048, 37, 98304)


def complementary_where(x, y, g):
    return torch.where(x >= y, g, 0.0), torch.where(x >= y, 0.0, g)


@pytest.mark.parametrize(
    "outputs, size, rounds, ub", [(1, 3968, 19, 126976), (2, 3264, 23, 130560)]
)
def test_shared_predicate_accounts_for_external_outputs(outputs, size, rounds, ub):
    def first(x, y, g):
        return torch.where(x >= y, g, 0.0)

    args = tuple(torch.empty(4194304) for _ in range(3))
    fn = first if outputs == 1 else complementary_where
    with tilelang_graph(fn, args) as (_, scheduler):
        (node,) = scheduler.nodes
        kernel = TileLangKernel(node, max_blocks=56, ub_capacity_bytes=128 * 1024)
        plan, source = kernel.plan(), kernel.codegen()
        assert (plan.tile_size, plan.rounds, plan.ub.total_bytes) == (size, rounds, ub)
        assert len(plan.outputs) == source.count("T.simd.vsts(") == outputs
        assert all(a.versions == 2 for a in plan.ub.allocations)


def test_capacity_replanned_for_each_external_output():
    one, two = [
        plan_for((1048576,), inputs=3, outputs=n, capacity=128 * 1024) for n in (1, 2)
    ]
    assert (one.tile_size, two.tile_size) == (3776, 3136)
    assert (one.ub.total_bytes, two.ub.total_bytes) == (120832, 125440)
    assert plan_for((4194304,), capacity=1024).tile_size == 64
    with pytest.raises(UBBudgetExceeded, match="needs 1024 UB bytes"):
        plan_for((4194304,), capacity=1023)


def test_replay_once_and_no_change_for_aliased_inputs():
    def expression(loads, index):
        ops = virtualized.ops
        x, y = loads["left"](index), loads["right"](index)
        return ops.add(ops.mul(x, y), x)

    kernel, graph = make_kernel((4194304,), max_blocks=56, expression=expression)
    with V.set_graph_handler(graph):
        original = kernel.codegen()
        for flag in ("has_aliased_input", "preserve_rows", None):
            candidate = TileLangKernel(
                kernel.node, max_blocks=56, ub_capacity_bytes=CAPACITY
            )
            if flag:
                setattr(candidate, flag, True)
            with patch.object(candidate, "replay", wraps=candidate.replay) as replay:
                plan = candidate.plan()
                assert (candidate.codegen() == original) == bool(flag)
                assert plan is candidate.plan()
                replay.assert_called_once_with()


@pytest.mark.parametrize(
    "rows,width,size,resident", [(560, 3072, 3072, True), (192, 5952, 3008, False)]
)
def test_bias_residency_and_tail_loads(rows, width, size, resident):
    args = torch.empty(rows, width), torch.empty(width)
    with tilelang_graph(torch.add, args) as (_, scheduler):
        (node,) = scheduler.nodes
        kernel = TileLangKernel(node, max_blocks=56, ub_capacity_bytes=CAPACITY)
        plan, source = kernel.plan(), kernel.codegen()
        dense, bias = plan.inputs
        assert not dense.invariant
        assert bias.invariant == resident and plan.tile_size == size
        assert [a.versions for a in plan.ub.allocations] == [2, 1 if resident else 2, 2]
        assert "T.fill(" not in source
        assert ("[column:column + valid]" in source) != resident


@pytest.mark.parametrize(
    "case,ub", [("shared", 95232), ("two", 126976), ("mixed", 79360), ("scalar", 63744)]
)
def test_multi_output_and_storage_width(case, ub):
    x = torch.empty(4194304)
    fn, args = {
        "shared": (lambda x: ((x + x).relu(), x * x), (x,)),
        "two": (lambda x, y: ((x + y).relu(), x * y), (x, torch.empty_like(x))),
        "mixed": (lambda x, y: x.float() + y, (x.bfloat16(), x)),
        "scalar": (lambda x, y: (x + y).relu(), (x, torch.empty(1))),
    }[case]
    with tilelang_graph(fn, args) as (_, scheduler):
        (node,) = scheduler.nodes
        kernel = TileLangKernel(node, max_blocks=56, ub_capacity_bytes=CAPACITY)
        plan = kernel.plan()
        assert (plan.tile_size, plan.rounds, plan.ub.total_bytes) == (3968, 19, ub)
        source = kernel.codegen()
        assert "T.fill(" not in source
        assert ('"UNPK_B16"' in source) == (case == "mixed")
        assert source.count("T.simd.vsts(") == len(plan.outputs)


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    "case",
    [
        "rolling",
        "resident",
        "float16",
        "bfloat16",
        "mixed",
        "scalar",
        "where",
        "reuse",
        "fma_bias",
        "fma_product",
    ],
)
def test_adaptive_tails_and_output_guards(target, case):
    if case in ("rolling", "resident"):
        rows, width = (192, 5952) if case == "rolling" else (560, 3072)
        x = torch.arange(rows * width).reshape(rows, width).float()
        args = x, torch.arange(width).float()

        def fn(x, y):
            return x + y, x - y
    elif case == "where":
        x = torch.arange(4194304)
        args = (x.remainder(7).float(), x.remainder(11).float(), x.float())
        fn = complementary_where
    elif case == "scalar":
        args = torch.linspace(-2, 2, 4194304), torch.tensor([0.5])

        def fn(x, b):
            return (x + b).relu()

    elif case in ("reuse", "fma_bias", "fma_product"):
        # Distinct inputs across all ten rounds. Small integers make the
        # expected result exact even if eager evaluates mul/add separately.
        x = torch.arange(560 * 3072).view(560, 3072).remainder(31).float()
        bias = torch.arange(3072).remainder(13).float()
        args = (x, bias)
        if case == "reuse":

            def fn(x, b):
                return x * b + b, x + b
        elif case == "fma_bias":

            def fn(x, b):
                return torch.ops.prims.fma.default(b, x, b), x + b
        else:
            args = (x, x.flip(1), bias)

            def fn(x, y, b):
                return torch.ops.prims.fma.default(x, y, b), x + b

    elif case == "mixed":
        x = torch.linspace(-2, 2, 4194304)
        args = x.bfloat16(), x

        def fn(x, y):
            return x.float() + y
    else:
        bits = torch.arange(65536, dtype=torch.int32).short().repeat(64)
        args = (bits.view(getattr(torch, case)),)
        fn = torch.relu

    with (
        config.patch(comprehensive_padding=False),
        tilelang_graph(fn, args) as (graph, scheduler),
    ):
        (node,) = scheduler.nodes
        kernels = [
            TileLangKernel(node, max_blocks=56, ub_capacity_bytes=ub)
            for ub in (None, CAPACITY)
        ]
        sources = [k.codegen() for k in kernels]
        assert kernels[0].plan().tile_size <= 1024 < kernels[1].plan().tile_size
        if case in ("reuse", "fma_bias", "fma_product"):
            p = kernels[1].plan()
            assert (p.tile_size, p.rounds) == (3072, 10)
            assert sum(item.invariant for item in p.inputs) == 1
            assert ("T.simd.vmadd(" in sources[1]) == case.startswith("fma")
        names = tuple(graph.graph_inputs)
    inputs = {name: t.npu() for name, t in zip(names, args, strict=True)}
    result = fn(*args)
    refs = result if isinstance(result, tuple) else (result,)
    baseline = []
    for idx, (kernel, source) in enumerate(zip(kernels, sources, strict=True)):
        call = compile_kernel(source, target=target)
        for sentinel in (-23, 17):
            storage = [
                torch.full((r.numel() + 128,), sentinel, dtype=r.dtype, device="npu")
                for r in refs
            ]
            outputs = {
                name: buf[64:-64].view(r.shape)
                for name, buf, r in zip(
                    kernel.plan().outputs, storage, refs, strict=True
                )
            }
            buffers = {**inputs, **outputs}
            call(*(buffers[name] for name in kernel.call_args))
            for pos, (buf, out, ref) in enumerate(
                zip(storage, outputs.values(), refs, strict=True)
            ):
                actual = out.cpu()
                assert (torch.cat((buf[:64], buf[-64:])).cpu() == sentinel).all()
                raw = actual.view(torch.uint8)
                if idx == 0 and sentinel == -23:
                    baseline.append(raw)
                else:
                    assert torch.equal(raw, baseline[pos])
                torch.testing.assert_close(actual, ref, equal_nan=True)
            for name, t in zip(names, args, strict=True):
                assert torch.equal(
                    inputs[name].cpu().view(torch.uint8), t.view(torch.uint8)
                )
