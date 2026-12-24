"""Check segmented sum and mean and their boundary with native EmbeddingBag."""

import ast
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from test_codegen import CpuTileLang
from test_fusion_device import tilelang_call_sources
from test_matmul_epilogue import offline_codegen as offline_codegen
from torch._inductor import config, lowering
from torch._inductor.utils import run_and_get_code
from torch._inductor.virtualized import V

import tilelang_compile_npu as tlcn
from tilelang_compile_npu.codegen.embedding_bag import embedding_bag_source
from tilelang_compile_npu.lowering.embedding_bag import register_embedding_bag_lowering


@pytest.mark.parametrize(
    "bags,tables,threads,grid",
    [
        (256, 1, 128, 32),
        (256, 3, 512, 24),
        (224, 4, 512, 28),
        (225, 4, 1024, 16),  # Each table needs an eighth 512-thread block.
        (257, 4, 1024, 20),
    ],
)
def test_embedding_bag_vf_schedule(bags, tables, threads, grid):
    source = embedding_bag_source(
        (1000, 16),
        bags * 5,
        bags,
        "int64",
        False,
        56,
        other_table_rows=(1200,) * (tables - 1),
    )
    assert f"with T.Kernel({grid})" in source
    assert source.count(f"T.SimtVF(threads={threads})") == tables
    assert source.count(f"T.Parallel({threads})") == tables


@pytest.mark.parametrize(
    "indices,offsets",
    [
        ([0, -1], [0, 1, 2]),
        ([0, 2], [0, 1, 2]),
        ([0, 2**32], [0, 1, 2]),
        ([0, 1], [1, 1, 2]),
        ([0, 1], [0, -1, 2]),
        ([0, 1], [0, 2, 1, 2]),
        ([0, 1], [0, 2**32, 2]),
    ],
)
def test_embedding_bag_checks_inside_vf_before_narrowing(indices, offsets):
    # Keep executing after a failed check to verify the independent load guards.
    bags = len(offsets) - 1
    source = embedding_bag_source((2, 1), 2, bags, "int64", True, 1)
    tree = ast.parse(source)
    tree.body.pop(0)
    runtime = CpuTileLang()
    runtime.SimtVF = lambda **kwargs: nullcontext()
    runtime.Parallel = range
    runtime.alloc_var = lambda dtype, init: init
    runtime.if_then_else = lambda cond, a, b: a if cond else b
    failures = []

    def cast(dtype, value):
        assert 0 <= value <= 2
        return value

    def check(valid, no_stack_info):
        if not valid:
            failures.append(True)

    runtime.Cast = cast
    runtime.device_assert = check
    namespace = {"T": runtime}
    exec(compile(tree, "<checked embedding bag>", "exec"), namespace)
    namespace["main"](torch.ones(2, 1), indices, offsets, torch.empty(bags, 1))
    assert failures


def test_embedding_bag_preserves_cpu_and_unsupported_arguments(monkeypatch):
    from torch_npu._inductor.lowering_patch import capture_lowering_baseline

    ops = (
        torch.ops.aten._embedding_bag.default,
        torch.ops.aten._embedding_bag_forward_only.default,
    )
    baseline = capture_lowering_baseline()
    active = lowering.lowerings.copy()
    monkeypatch.setattr(lowering, "lowerings", active)
    for op in ops:
        monkeypatch.setitem(baseline.lowerings_copy, op, lambda *args: ("cpu", args))

    def fallback(op, add_to_fallback_set):
        assert not add_to_fallback_set
        return lambda *args, **kwargs: (op, args, kwargs)

    monkeypatch.setattr(lowering, "fallback_handler", fallback)
    register_embedding_bag_lowering()

    cpu = SimpleNamespace(get_device=lambda: torch.device("cpu"))
    npu = SimpleNamespace(get_device=lambda: torch.device("npu"))
    for op in ops:
        args = (npu, npu, npu)
        assert active[op](cpu, cpu, cpu) == ("cpu", (cpu, cpu, cpu))
        for kwargs in (
            {"mode": 2},
            {"scale_grad_by_freq": True},
            {"sparse": True},
            {"per_sample_weights": npu},
            {"padding_idx": 1},
        ):
            assert active[op](*args, **kwargs) == (op, args, kwargs)


def test_iota_fallback_is_scoped_to_npu_inference_offsets(monkeypatch):
    from torch_npu._inductor.lowering_patch import capture_lowering_baseline

    iota = torch.ops.prims.iota.default
    baseline = capture_lowering_baseline()
    monkeypatch.setitem(baseline.lowerings_copy, iota, lambda *a, **kw: "upstream")
    monkeypatch.setattr(lowering, "lowerings", lowering.lowerings.copy())
    monkeypatch.setattr(
        lowering, "fallback_handler", lambda op, **kw: lambda *a, **kw: op
    )
    register_embedding_bag_lowering()

    graph = torch.fx.Graph()
    node = graph.call_function(iota, (3,))
    state = SimpleNamespace(current_node=node, is_inference=True)
    npu = torch.device("npu")
    lower = lowering.lowerings[iota]
    with V.set_graph_handler(state):
        assert lower(3, device=npu) == "upstream"
        graph.call_function(torch.ops.aten._embedding_bag.default, (None, None, node))
        assert lower(3, device=torch.device("cpu")) == "upstream"
        assert lower(3, device=npu) is iota
        state.is_inference = False
        assert lower(3, device=npu) == "upstream"


def _compile(model, target):
    tlcn.install()
    return torch.compile(
        model,
        fullgraph=True,
        dynamic=False,
        options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
    )


@pytest.mark.parametrize(
    "case",
    ["independent", "dependent", "width", "mean", "full-grid", "stream", "mempool"],
)
def test_embedding_bag_grouping_boundary(offline_codegen, case):
    def model(w0, i0, o0, w1, i1, o1):
        first = torch.nn.functional.embedding_bag(i0, w0, o0, mode="sum")
        second = torch.nn.functional.embedding_bag(
            i1,
            first if case == "dependent" else w1,
            o1,
            mode="mean" if case == "mean" else "sum",
        )
        return first, second

    def annotate_graph(graph):
        _, second = graph.find_nodes(
            op="call_function",
            target=torch.ops.aten._embedding_bag_forward_only.default,
        )
        if case == "stream":
            second.meta["custom"] = {"stream": 1}
        elif case == "mempool":
            second.meta["custom"] = {"mempool": 1, "mempool_device": 0}

    def table(width):
        return (
            torch.empty(256, width),
            torch.empty(1280, dtype=torch.int64),
            torch.empty(256, dtype=torch.int64),
        )

    # The offline device has 56 vector cores. A 256 x 32 output fills the grid.
    width = 32 if case == "full-grid" else 16
    args = table(width) + table(17 if case == "width" else width)
    # Remove unused auxiliary getitems introduced by make_fx, as AOT does.
    with config.patch(dce=True, post_grad_custom_post_pass=annotate_graph):
        wrapper = offline_codegen(model, args, "ascend")
    sources = tilelang_call_sources([wrapper])
    assert len(sources) == (1 if case == "independent" else 2)


def test_embedding_bag_group_limit_with_shared_indices(offline_codegen):
    def model(ids, offsets, *weights):
        return tuple(
            torch.nn.functional.embedding_bag(
                ids, weight, offsets, mode="sum", include_last_offset=True
            )
            for weight in weights
        )

    args = [torch.empty(n, dtype=torch.int32) for n in (1280, 257)]
    args.extend(torch.empty(rows, 16) for rows in range(1000, 1005))
    with config.patch(dce=True):
        wrapper = offline_codegen(model, args, "ascend")
    sources = tilelang_call_sources([wrapper])
    # One offset check and one row check per table, grouped as four plus one.
    assert sorted(s.count("T.device_assert(") for s in sources) == [2, 8]
    for source in sources:
        assert "for group in" not in source
        assert "T.device_assert(valid," in source


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("bags", [225, 256])
def test_embedding_bag_group_preserves_outputs_and_variable_bags(target, bags):
    def model(*tables):
        a, b, c, d = [
            torch.nn.functional.embedding_bag(ids, weight, offsets, mode="sum")
            for weight, ids, offsets in tables
        ]
        return a, a + b, c, c + d

    heights = (1000, 1200, 800, 2000)
    generator = torch.Generator().manual_seed(42)
    tables = [
        (
            torch.randint(-8, 9, (rows, 16), generator=generator).float().npu(),
            torch.randint(rows, (bags * 5,), generator=generator).npu(),
            torch.arange(0, bags * 5, 5).npu(),
        )
        for rows in heights
    ]
    compiled = _compile(model, target)
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        actual, wrappers = run_and_get_code(compiled, *tables)
        torch.testing.assert_close(actual, model(*tables), atol=0, rtol=0)
        (source,) = [s for s in tilelang_call_sources(wrappers) if "T.SimtVF(" in s]
        assert source.count("T.SimtVF(threads=1024)") == len(heights)
        assert source.count("T.device_assert(") == 2 * len(heights)
        for rows in heights:
            assert f"T.device_assert(0 <= row and row < {rows}," in source

        # Give each table a different empty bag and a longer following bag.
        with torch.compiler.set_stance("fail_on_recompile"):
            for k, (_, ids, offsets) in enumerate(tables):
                ids.copy_(ids.roll(k + 1))
                offsets[k + 1] = offsets[k]
            torch.testing.assert_close(
                compiled(*tables), model(*tables), atol=0, rtol=0
            )


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    "width,dtype,include_last",
    [
        (13, torch.int64, False),
        (65, torch.int32, True),
        (1537, torch.int64, False),  # More than one tile per core.
    ],
)
def test_embedding_bag_segmented_sum(target, width, dtype, include_last):
    def model(weight, indices, offsets):
        if include_last:
            return torch.nn.functional.embedding_bag(
                indices, weight, offsets, mode="sum", include_last_offset=True
            )
        return torch.ops.aten._embedding_bag.default(weight, indices, offsets)[0]

    weight = torch.arange(17 * width, dtype=torch.float32, device="npu").view(17, width)
    indices = torch.tensor([0, 16, 16, 2, 8, 4, 9, 2, 14], dtype=dtype, device="npu")
    offsets = torch.tensor([0, 3, 3, 5, 9], dtype=dtype, device="npu")
    compiled = _compile(model, target)
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        args = (weight, indices, offsets)
        actual, (wrapper,) = run_and_get_code(compiled, *args)
        torch.testing.assert_close(actual, model(*args), rtol=0, atol=0)
        assert "tl_embedding_bag_" in wrapper
        assert "torch.ops.aten._embedding_bag" not in wrapper
        # Exercise leading and internal empty bags, repeated rows, and the
        # NPU convention of consuming all indices even with a short sentinel.
        with torch.compiler.set_stance("fail_on_recompile"):
            offsets.copy_(torch.tensor([0, 0, 2, 2, 7], dtype=dtype, device="npu"))
            indices.copy_(indices.roll(1))
            torch.testing.assert_close(compiled(*args), model(*args), rtol=0, atol=0)


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    "op,mode,dtype,width,index_dtype,include_last",
    [
        ("_embedding_bag", 0, torch.float16, 13, torch.int64, False),
        ("_embedding_bag_forward_only", 0, torch.bfloat16, 65, torch.int32, True),
        ("_embedding_bag", 1, torch.float16, 65, torch.int32, True),
        ("_embedding_bag_forward_only", 1, torch.bfloat16, 13, torch.int64, False),
        ("functional", 1, torch.float32, 1, torch.int64, True),
    ],
)
def test_embedding_bag_pooling(
    target, op, mode, dtype, width, index_dtype, include_last
):
    def model(weight, indices, offsets):
        if op == "functional":
            # The high-level API defaults to mean, ATen defaults to sum.
            return torch.nn.functional.embedding_bag(
                indices, weight, offsets, include_last_offset=include_last
            )
        return getattr(torch.ops.aten, op).default(
            weight, indices, offsets, mode=mode, include_last_offset=include_last
        )[0]

    weight = torch.randn(
        17, width, dtype=dtype, generator=torch.Generator().manual_seed(42)
    )
    # The first bag loses the unit term if accumulated in FP16 or BF16.
    weight[:3, 0] = torch.tensor([2048, 1, -2048], dtype=dtype)
    indices = torch.tensor([0, 1, 2, 5, 5, 9, 3, 4], dtype=index_dtype, device="npu")
    offsets = torch.tensor([0, 3, 3, 5, 8], dtype=index_dtype, device="npu")
    args = (weight.npu(), indices, offsets)
    compiled = _compile(model, target)
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        actual, (wrapper,) = run_and_get_code(compiled, *args)
        assert "tl_embedding_bag_" in wrapper
        assert "torch.ops.aten._embedding_bag" not in wrapper
        torch.testing.assert_close(actual, model(*args))
        torch.testing.assert_close(actual[1], torch.zeros_like(actual[1]))
        assert (
            actual[0, 0].item()
            == torch.tensor(1 / 3 if mode else 1, dtype=dtype).item()
        )
        with torch.compiler.set_stance("fail_on_recompile"):
            offsets.copy_(
                torch.tensor([0, 0, 2, 2, 6], dtype=index_dtype, device="npu")
            )
            indices.copy_(indices.roll(1))
            torch.testing.assert_close(compiled(*args), model(*args))


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_embedding_bag_module_mean_with_multiple_consumers(target):
    bag = torch.nn.EmbeddingBag(17, 13, device="npu", dtype=torch.float16).eval()

    def model(indices, offsets):
        pooled = bag(indices, offsets)
        return pooled, (pooled.float() + 0.25).relu()

    args = (
        torch.tensor([1, 2, 3, 3, 5, 6], device="npu"),
        torch.tensor([0, 0, 2, 5], device="npu"),
    )
    compiled = _compile(model, target)
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        actual, (wrapper,) = run_and_get_code(compiled, *args)
        torch.testing.assert_close(actual, model(*args))
        assert "tl_embedding_bag_" in wrapper
        assert "torch.ops.aten._embedding_bag" not in wrapper


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    "case",
    [
        "auxiliary",
        "sum_tuple",
        "offset2bag",
        "mean_tuple",
        "view",
        "max",
        "weighted",
        "padding",
        "2d",
    ],
)
def test_embedding_bag_native_boundary(target, case):
    def model(weight, indices, offsets):
        if case == "mean_tuple":
            return torch.ops.aten._embedding_bag_forward_only.default(
                weight, indices, offsets, mode=1
            )
        if case == "2d":
            return torch.nn.functional.embedding_bag(indices, weight)
        if case == "weighted":
            return torch.nn.functional.embedding_bag(
                indices, weight, offsets, mode="sum", per_sample_weights=weights
            )
        if case == "padding":
            return torch.nn.functional.embedding_bag(
                indices, weight, offsets, padding_idx=3
            )
        if case == "max":
            return torch.nn.functional.embedding_bag(
                indices, weight, offsets, mode="max"
            )
        result = torch.ops.aten._embedding_bag.default(weight, indices, offsets)
        if case == "sum_tuple":
            return result
        if case == "offset2bag":
            return result[1]
        return (result[0], result[2]) if case == "auxiliary" else result[0]

    weight = torch.randn(23, 11, device="npu")
    indices = torch.tensor([1, 3, 5, 8, 2, 8], device="npu")
    offsets = torch.tensor([0, 2, 4], device="npu")
    weights = torch.tensor([0.25, -0.5, 1, 0, 1, 2], device="npu")
    if case == "view":
        # Keep the logical index array contiguous but give it a storage offset.
        indices = indices[1:]
    elif case == "2d":
        indices = indices.view(2, 3)
    args = (weight, indices, offsets)
    compiled = _compile(model, target)
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        actual, (wrapper,) = run_and_get_code(compiled, *args)
        torch.testing.assert_close(actual, model(*args))
    assert "torch.ops.aten._embedding_bag" in wrapper
    assert "tl_embedding_bag_" not in wrapper
