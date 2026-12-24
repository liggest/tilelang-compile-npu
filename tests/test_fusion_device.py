"""Device evidence for real scheduler fusion, output retention and ATen mixing."""

import ast
import json
import math
from unittest import mock

import pytest
import torch
from test_matmul_epilogue import wrapper_kernels
from torch._inductor import config
from torch._inductor.scheduler import FusedSchedulerNode, SchedulerNode
from torch._inductor.utils import run_and_get_code
from torch._inductor.virtualized import V

import tilelang_compile_npu as tlcn
from tilelang_compile_npu.codegen.fusion import private_buffers
from tilelang_compile_npu.codegen.kernel import TileLangKernel
from tilelang_compile_npu.codegen.row import TileLangRowKernel
from tilelang_compile_npu.scheduling import TileLangScheduling

pytestmark = pytest.mark.npu


def realize_pointwise(graph):
    for node in graph.nodes:
        if node.op == "call_function" and node.target in {
            torch.ops.aten.add.Tensor,
            torch.ops.aten.mul.Tensor,
            torch.ops.aten.sub.Tensor,
            torch.ops.aten.relu.default,
        }:
            node.meta["inductor_realize_to_strides"] = True


def check_ub_usage(source, usage):
    """Reconstruct physical storage from the emitted TileLang program."""
    tiles, versions = {}, {}
    for stmt in ast.walk(ast.parse(source)):
        if not isinstance(stmt, (ast.Assign, ast.Expr)) or not isinstance(
            stmt.value, ast.Call
        ):
            continue
        call = stmt.value
        if ast.unparse(call.func) == "T.alloc_shared":
            name = stmt.targets[0].id
            assert name not in tiles
            elements = math.prod(ast.literal_eval(call.args[0]))
            tiles[name] = elements, getattr(torch, ast.literal_eval(call.args[1]))
        elif ast.unparse(call.func) == "T.annotate_buffer_versions":
            (mapping,) = call.args
            for key, value in zip(mapping.keys, mapping.values, strict=True):
                assert key.id not in versions
                versions[key.id] = ast.literal_eval(value)

    assert len(tiles) == len(usage.allocations)
    assert tiles == {
        a.name: (a.elements, torch.uint8 if a.dtype == torch.bool else a.dtype)
        for a in usage.allocations
    }
    assert versions == {a.name: a.versions for a in usage.allocations if a.versions > 1}
    assert usage.total_bytes == sum(
        count * dtype.itemsize * versions.get(name, 1)
        for name, (count, dtype) in tiles.items()
    )


def run_observed(fn, inputs, target, tmp_path, *, realize=True):
    tlcn.install()
    before, records = [], []
    original = TileLangScheduling.codegen_node
    emitters = {cls: cls.codegen for cls in (TileLangKernel, TileLangRowKernel)}
    kernels = []

    def capture(nodes):
        before.append(list(nodes))
        details = []
        for node in nodes:
            entry = {
                "name": node.get_name(),
                "type": type(node).__name__,
                "ir": type(node.node).__name__,
                "outputs": sorted(node.get_buffer_names()),
            }
            if isinstance(node, SchedulerNode):
                entry["ranges"] = node.get_ranges()
                entry["body"] = node._body.debug_str()
                entry["dependencies"] = str(node.read_writes)
            details.append(entry)
        (tmp_path / "before_fusion.json").write_text(
            json.dumps(details, indent=2, default=str)
        )
        return nodes

    def capture_after(nodes):
        groups = [[part.get_name() for part in node.get_nodes()] for node in nodes]
        (tmp_path / "after_fusion.json").write_text(json.dumps(groups, indent=2))
        return nodes

    def emit(kernel):
        source = emitters[type(kernel)](kernel)
        plan = kernel.plan()
        usage = plan.ub
        index = len(kernels)
        if source is not None:
            (tmp_path / f"kernel_{index}.py").write_text(source)
            check_ub_usage(source, usage)
        details = {
            "arguments": kernel.call_args,
            "removed": sorted(kernel.removed_buffers),
            "ub_bytes": usage.total_bytes,
            "allocations": {
                a.name: (a.elements, str(a.dtype), a.versions)
                for a in usage.allocations
            },
        }
        if isinstance(kernel, TileLangRowKernel):
            details["loaded_inputs"] = plan.input_tiles
            details["phases"] = [phase.reduction_kind for phase in plan.phases]
        else:
            details["loaded_inputs"] = [
                {"name": name, "access": access, "tile": tile, "value": value}
                for (name, access), (tile, value) in kernel.loaded.items()
            ]
            details["local_values"] = dict(kernel.values)
        kernels.append(details)
        return source

    def codegen(self, node):
        record = {
            "fused": isinstance(node, FusedSchedulerNode),
            "nodes": len(node.get_nodes()),
            "bodies": len({id(part._body) for part in node.get_nodes()}),
            "private": sorted(private_buffers(node)),
        }
        # Only observe final emission, excluding speculative fusion checks.
        cls = TileLangRowKernel if node.is_reduction() else TileLangKernel
        with mock.patch.object(cls, "codegen", emit):
            original(self, node)
        record["ub_bytes"] = kernels[-1]["ub_bytes"]
        record["allocations"] = kernels[-1]["allocations"]
        record["removed"] = sorted(V.graph.removed_buffers)
        records.append(record)

    with (
        config.patch(
            post_grad_custom_post_pass=realize_pointwise if realize else None,
            _pre_fusion_custom_pass=capture,
            _post_fusion_custom_pass=capture_after,
            force_disable_caches=True,
            inplace_buffers=False,
        ),
        mock.patch.object(TileLangScheduling, "codegen_node", codegen),
        torch.inference_mode(),
    ):
        expected = fn(*inputs)
        compiled = torch.compile(
            fn,
            backend="inductor",
            dynamic=False,
            fullgraph=True,
            options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
        )
        actual, wrappers = run_and_get_code(compiled, *inputs)
        actual = actual if isinstance(actual, tuple) else (actual,)
        expected = expected if isinstance(expected, tuple) else (expected,)
        for result, reference in zip(actual, expected, strict=True):
            torch.testing.assert_close(
                result.cpu(), reference.cpu(), rtol=1e-5, atol=1e-6, equal_nan=True
            )
    for index, source in enumerate(wrappers):
        (tmp_path / f"wrapper_{index}.py").write_text(source)
    (tmp_path / "nodes.json").write_text(json.dumps(records, indent=2))
    (tmp_path / "local_values.json").write_text(
        json.dumps(kernels, indent=2, default=str)
    )
    return before[0], records, wrappers


def tilelang_call_sources(wrappers):
    """Count launches in the wrapper body, including repeated kernel symbols."""
    (wrapper,) = wrappers
    kernels = wrapper_kernels(wrapper)
    call = next(
        node
        for node in ast.walk(ast.parse(wrapper))
        if isinstance(node, ast.FunctionDef) and node.name == "call"
    )
    calls = [ast.unparse(n.func) for n in ast.walk(call) if isinstance(n, ast.Call)]
    assert not any(name.startswith(("extern_kernels.", "torch.ops.")) for name in calls)
    return [kernels[name] for name in calls if name in kernels]


def pointwise_pair(x, b, s):
    return x + b, x * s


def row_pair(x):
    return x.sum(-1), x.amax(-1)


def branch(x, b, w):
    a = x + b
    return a, torch.relu(a), x * w


def two_groups(x, b, w):
    a, c = x + b, x * w
    return a, torch.relu(a), c, c * c


def row_triple(x, b, w):
    return (x + b).sum(-1), (x * w).amax(-1), x.amin(-1)


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    "model,outputs,dtype",
    [
        (branch, 3, torch.float32),
        (two_groups, 4, torch.float32),
        (two_groups, 4, torch.float16),
        (two_groups, 4, torch.bfloat16),
        (row_triple, 3, torch.float32),
    ],
)
def test_horizontal_fusion_extends_groups(model, outputs, dtype, target, tmp_path):
    # Expose intermediate values via graph outputs, without forcing realization.
    x = (torch.arange(13 * 65).view(13, 65) % 37 - 18).float()
    b, w = x[0].clone(), x[1].clone()
    if model is row_triple:
        x[1:4, -1] = torch.tensor([torch.nan, torch.inf, -torch.inf])
    else:
        # Consumers must see the rounded visible intermediates.
        x, b, w = x / 3, b / 7, w / 11
    inputs = tuple(t.to(device="npu", dtype=dtype) for t in (x, b, w))
    before, records, wrappers = run_observed(
        model, inputs, target, tmp_path, realize=False
    )
    (record,) = records
    assert record["nodes"] == record["bodies"] == len(before) == outputs
    assert not record["private"]
    (source,) = tilelang_call_sources(wrappers)
    assert source.count("T.copy(in_ptr") == 3
    for i in range(outputs):
        assert source.count(f", out_ptr{i}_flat[") == 1


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("model", [pointwise_pair, row_pair])
def test_ub_capacity_splits_horizontal_pair(model, target, tmp_path):
    # Each standalone pointwise kernel has three 64-lane tiles. Each reduction
    # needs one padded 128-lane input and a 64-lane output. Neither pair fits.
    budget = 3 * 64 * 4
    if model is pointwise_pair:
        inputs = tuple(torch.randn(64, device="npu") for _ in range(3))
    else:
        x = torch.arange(13 * 65, dtype=torch.float32).view(13, 65)
        inputs = ((x % 37 - 18).npu(),)
    with mock.patch(
        "tilelang_compile_npu.scheduling.vector_ub_capacity", return_value=budget
    ):
        before, records, wrappers = run_observed(
            model, inputs, target, tmp_path, realize=False
        )
    assert len(before) == 2
    assert [r["nodes"] for r in records] == [1, 1]
    assert [r["ub_bytes"] for r in records] == [budget, budget]
    assert all(not r["removed"] for r in records)
    sources = tilelang_call_sources(wrappers)
    assert len(sources) == 2
    assert all("T.annotate_buffer_versions" not in s for s in sources)


@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_ub_budget_shrinks_rotating_tiles_and_keeps_bias_resident(target, tmp_path):
    def model(x, bias):
        return x + bias

    # One core would pick 1024 elements. The budget fits just one 128-element
    # bias and two versions each of the input and output tiles.
    budget = 5 * 128 * 4
    inputs = (torch.randn(32, 128, device="npu"), torch.randn(128, device="npu"))
    with mock.patch.object(
        TileLangScheduling, "_vector_limits", return_value=(1, budget)
    ):
        _, records, wrappers = run_observed(model, inputs, target, tmp_path)
    (record,) = records
    assert record["ub_bytes"] == budget
    assert record["allocations"] == {
        "in_ptr0_flat_ub": (128, "torch.float32", 2),
        "in_ptr1_flat_ub": (128, "torch.float32", 1),
        "out_ptr0_ub": (128, "torch.float32", 2),
    }
    (source,) = tilelang_call_sources(wrappers)
    assert source.index("T.copy(in_ptr1_flat[") < source.index("T.Pipelined(")


@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_ub_includes_private_row_intermediate(target, tmp_path):
    def model(x):
        return (x * x).sum(-1)

    x = torch.arange(13 * 65, dtype=torch.float32).view(13, 65)
    before, records, wrappers = run_observed(
        model, ((x % 17 - 8).npu(),), target, tmp_path
    )
    assert len(before) == 2 and before[1].is_reduction()
    (record,) = records
    (private,) = before[0].get_buffer_names()
    assert private in record["removed"]
    # Both input and squares occupy a padded row. Only the sum is written back.
    assert record["ub_bytes"] == (128 + 128 + 64) * 4
    (source,) = tilelang_call_sources(wrappers)
    assert source.count("T.copy(") == 2


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("model, arity", [(pointwise_pair, 3), (row_pair, 1)])
def test_horizontal_fusion_reuses_shared_input(model, arity, target, tmp_path):
    # Binary fractions make the reduction exact across eager and SIMD orders.
    values = torch.arange(13 * 65, dtype=torch.float32).view(13, 65)
    args = [((values + i * 11) % 37 - 18) / 8 for i in range(arity)]
    if model is row_pair:
        # A zero-filled tail must not win the max. Both reductions must see
        # special values in the last valid lane.
        args[0][0].fill_(-3)
        args[0][1:4, -1] = torch.tensor([torch.nan, torch.inf, -torch.inf])
    inputs = tuple(t.npu() for t in args)
    before, records, wrappers = run_observed(
        model, inputs, target, tmp_path, realize=False
    )
    assert len(before) == 2
    (record,) = records
    assert record["fused"] and record["nodes"] == record["bodies"] == 2
    assert not record["private"]
    (source,) = tilelang_call_sources(wrappers)
    # Each original input needs a single GM-to-UB copy site, including x.
    assert source.count("T.copy(in_ptr") == arity
    for i in range(arity):
        assert source.count(f"T.copy(in_ptr{i}_flat[") == 1
    for i in range(2):
        assert source.count(f", out_ptr{i}_flat[") == 1


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_horizontal_fusion_preserves_mixed_output_types(dtype, target, tmp_path):
    def model(x, bias, threshold):
        return x + bias, x > threshold

    values = torch.arange(13 * 65).view(13, 65) % 17 - 8
    inputs = tuple(
        t.to(device="npu", dtype=dtype) for t in (values, values[0], torch.tensor(0.5))
    )
    before, records, wrappers = run_observed(
        model, inputs, target, tmp_path, realize=False
    )
    assert len(before) == 2
    (record,) = records
    assert record["fused"] and record["nodes"] == 2
    assert len(tilelang_call_sources(wrappers)) == 1


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_horizontal_mixed_pair_writes_vector_and_statistic(target, dtype, tmp_path):
    def model(x, w):
        return torch.relu(x * w), x.float().amax(-1)

    x = torch.arange(13 * 65).view(13, 65).float() % 13 - 6
    x[0].fill_(-3)
    x[1:3, -1] = torch.tensor([torch.nan, torch.inf])
    inputs = tuple(t.to(device="npu", dtype=dtype) for t in (x, x[3].clone()))
    before, records, wrappers = run_observed(
        model, inputs, target, tmp_path, realize=False
    )
    assert len(before) == 2 and sum(n.is_reduction() for n in before) == 1
    (record,) = records
    assert record["fused"] and not record["private"]
    (source,) = tilelang_call_sources(wrappers)
    assert source.count("T.copy(in_ptr") == 2
    for i in range(2):
        assert source.count(f", out_ptr{i}_flat[") == 1


@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_horizontal_fusion_preserves_independent_row_statistics(target, tmp_path):
    def model(x):
        y = x.float()
        return y.sum(-1), y.square().sum(-1)

    x = torch.arange(13 * 65).view(13, 65) % 17 - 8
    inputs = (x.to(device="npu", dtype=torch.float16),)
    before, records, wrappers = run_observed(
        model, inputs, target, tmp_path, realize=False
    )
    assert len(before) == 2 and all(n.is_reduction() for n in before)
    (record,) = records
    assert record["fused"] and record["nodes"] == 2
    (source,) = tilelang_call_sources(wrappers)
    assert source.count("T.copy(in_ptr") == 1


def check_row_reads(source, width, *, outputs, broadcast):
    """One parameter per input, one GM copy per distinct row slice."""
    (main,) = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)]
    assert len(main.args.args) == 2 + outputs
    inputs = {
        ast.literal_eval(arg.annotation.args[0]): arg.arg
        for arg in main.args.args
        if arg.arg.startswith("in_ptr")
    }
    x, b = inputs[width, width], inputs[width,]
    assert source.count(f"T.copy({x}_flat[") == 1
    assert source.count(f"T.copy({b}_flat[") == 1 + broadcast
    assert source.count('"BRC_B32"') == broadcast
    assert source.count("T.alloc_shared(") == 2 + broadcast + outputs


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("broadcast_row", [False, True])
def test_horizontal_row_fusion_checks_each_shared_access(
    target, broadcast_row, tmp_path
):
    def model(x, b):
        scale = b[:, None] if broadcast_row else b
        return (x + b).sum(-1), (x * scale).amax(-1)

    # The column case returns 64 throughout. Row broadcast must return 1..64.
    inputs = (torch.ones(64, 64).npu(), torch.arange(1, 65, dtype=torch.float32).npu())
    before, records, wrappers = run_observed(
        model, inputs, target, tmp_path, realize=False
    )
    assert len(before) == 2 and all(n.is_reduction() for n in before)
    (record,) = records
    assert record["fused"] and record["nodes"] == 2
    assert record["ub_bytes"] == (4 + broadcast_row) * 64 * 4
    (source,) = tilelang_call_sources(wrappers)
    check_row_reads(source, 64, outputs=2, broadcast=broadcast_row)


def row_access_inputs(width):
    # Exact FP32 arithmetic, including an all-negative row for the amax tail.
    x = torch.randint(
        -16, 17, (width, width), generator=torch.Generator().manual_seed(8)
    )
    x[-1].fill_(-1)
    b = torch.arange(1, width + 1, dtype=torch.float32)
    return x.float().npu(), b.npu()


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("fits", [True, False])
@pytest.mark.parametrize("width,padded", [(65, 128), (257, 320)])
def test_horizontal_row_tail_counts_extra_broadcast_tile(
    target, fits, width, padded, tmp_path
):
    def model(x, b):
        return (x + b).sum(-1), (x * b[:, None]).amax(-1)

    # Two vectors, one broadcast and two outputs, each padded to 64 lanes.
    required = (2 * padded + 3 * 64) * 4
    with mock.patch(
        "tilelang_compile_npu.scheduling.vector_ub_capacity",
        return_value=required if fits else required - 1,
    ):
        before, records, wrappers = run_observed(
            model, row_access_inputs(width), target, tmp_path, realize=False
        )
    assert len(before) == 2
    sources = tilelang_call_sources(wrappers)
    if fits:
        (record,) = records
        assert record["fused"] and record["ub_bytes"] == required
        (source,) = sources
        check_row_reads(source, width, outputs=2, broadcast=True)
    else:
        assert [r["nodes"] for r in records] == [1, 1]
        assert sorted(r["ub_bytes"] for r in records) == [
            (padded + 2 * 64) * 4,
            (2 * padded + 64) * 4,
        ]
        assert len(sources) == 2


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("width", [63, 65, 257])
def test_inlined_row_reads_vector_and_broadcast_in_one_phase(target, width, tmp_path):
    def model(x, b):
        return ((x + b) * b[:, None]).sum(-1)

    before, records, wrappers = run_observed(
        model, row_access_inputs(width), target, tmp_path, realize=False
    )
    assert len(before) == 1 and before[0].is_reduction()
    (record,) = records
    assert not record["fused"] and record["bodies"] == 1
    (source,) = tilelang_call_sources(wrappers)
    assert source.count("with T.SimdVF():") == 1
    check_row_reads(source, width, outputs=1, broadcast=True)


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    "shape,view,scale,launches",
    [
        pytest.param((6, 65), (390,), (390,), 1, id="flatten"),
        pytest.param((390,), (6, 65), (6, 65), 1, id="restore"),
        pytest.param((2, 3, 65), (6, 65), (65,), 1, id="same-period"),
        pytest.param((390,), (6, 65), (65,), 2, id="incompatible-period"),
    ],
)
def test_vertical_reshape_keeps_both_outputs(
    target, tmp_path, shape, view, scale, launches
):
    def model(x, y, z):
        t = x + y
        return t, t.reshape(view) * z

    inputs = tuple(torch.randn(size, device="npu") for size in (shape, shape, scale))
    before, records, wrappers = run_observed(
        model, inputs, target, tmp_path, realize=False
    )
    assert len(before) == 2
    assert [r["bodies"] for r in records] == ([2] if launches == 1 else [1, 1])
    assert all(not r["private"] and not r["removed"] for r in records)
    assert len(tilelang_call_sources(wrappers)) == launches


@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_vertical_fork_still_eliminates_shared_producer(target, tmp_path):
    def model(x, b, s):
        t = x + b
        return t * s, t - s

    inputs = tuple(torch.randn(13, 65, device="npu") for _ in range(3))
    with mock.patch.object(
        TileLangScheduling, "can_fuse_horizontal", return_value=False
    ):
        before, records, wrappers = run_observed(model, inputs, target, tmp_path)
    assert len(before) == 3
    (record,) = records
    assert record["nodes"] == record["bodies"] == 3
    (producer,) = before[0].get_buffer_names()
    assert record["private"] == [producer] and producer in record["removed"]
    assert len(tilelang_call_sources(wrappers)) == 1


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("keep_intermediate", [False, True])
def test_actual_three_node_fusion_and_output_retention(
    target, keep_intermediate, tmp_path
):
    def model(x, bias, scale):
        y = x + bias
        z = torch.relu(y * scale)
        return (y, z) if keep_intermediate else z

    with torch.inference_mode():
        inputs = (
            torch.randn((2, 3, 65), device="npu"),
            torch.randn(65, device="npu"),
            torch.tensor(0.25, device="npu"),
        )
    before, records, wrappers = run_observed(model, inputs, target, tmp_path)
    assert len(before) == 3
    assert all(isinstance(node, SchedulerNode) for node in before)
    assert len(records) == 1 and records[0]["fused"]
    assert records[0]["nodes"] == records[0]["bodies"] == 3
    removed = set(records[0]["private"])
    assert len(removed) == (1 if keep_intermediate else 2)
    assert removed <= set(records[0]["removed"])
    names = {
        node.id
        for source in wrappers
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Name)
    }
    assert removed.isdisjoint(names), (removed, names)
    assert sum(source.count("= empty_strided(") for source in wrappers) == (
        2 if keep_intermediate else 1
    )


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("direction", ["before", "after", "only"])
def test_native_mm_interoperates_without_counting_it_as_tilelang(
    target, direction, tmp_path
):
    # The sliced weight has a nonzero storage offset and keeps MM external.
    if direction == "before":

        def model(a, weight, bias):
            return torch.relu(torch.mm(a, weight[1:]) + bias)

        shapes = ((17, 65), (66, 7), (7,))
    elif direction == "after":

        def model(a, weight, bias):
            y = a + bias
            return y * 0.5, torch.mm(y, weight[1:])

        shapes = ((17, 65), (66, 7), (65,))
    else:

        def model(a, weight, bias):
            return torch.mm(a, weight[1:])

        shapes = ((17, 65), (66, 7), (7,))
    with torch.inference_mode():
        inputs = tuple(torch.randn(shape, device="npu") for shape in shapes)
    before, records, wrappers = run_observed(model, inputs, target, tmp_path)
    assert any(node.is_extern() for node in before)
    assert bool(records) == (direction != "only")
    if direction == "after":
        # The first add output must remain visible to the external mm user.
        add = next(node for node in before if isinstance(node, SchedulerNode))
        assert add.get_buffer_names().isdisjoint(
            {name for record in records for name in record["private"]}
        )
    if direction == "only":
        assert all("_tlcn_compile_kernel" not in source for source in wrappers)
