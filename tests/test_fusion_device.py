"""Device evidence for real scheduler fusion, output retention and ATen mixing."""

import ast
import json
from unittest import mock

import pytest
import torch
from torch._inductor import config
from torch._inductor.scheduler import FusedSchedulerNode, SchedulerNode
from torch._inductor.utils import run_and_get_code
from torch._inductor.virtualized import V

import tilelang_compile_npu as tlcn
from tilelang_compile_npu.codegen.fusion import private_buffers
from tilelang_compile_npu.codegen.kernel import TileLangKernel
from tilelang_compile_npu.scheduling import TileLangScheduling

pytestmark = pytest.mark.npu


def realize_pointwise(graph):
    for node in graph.nodes:
        if node.op == "call_function" and node.target in {
            torch.ops.aten.add.Tensor,
            torch.ops.aten.mul.Tensor,
            torch.ops.aten.relu.default,
        }:
            node.meta["inductor_realize_to_strides"] = True


def run_observed(fn, inputs, target, tmp_path):
    tlcn.install()
    before, records = [], []
    original = TileLangScheduling.codegen_node
    original_kernel = TileLangKernel.codegen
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

    def emit(kernel):
        source = original_kernel(kernel)
        index = len(kernels)
        if source is not None:
            (tmp_path / f"kernel_{index}.py").write_text(source)
        kernels.append(
            {
                "arguments": kernel.call_args,
                "loaded_inputs": [
                    {"name": name, "access": access, "tile": tile, "value": value}
                    for (name, access), (tile, value) in kernel.loaded.items()
                ],
                "local_values": dict(kernel.values),
                "removed": sorted(kernel.removed_buffers),
            }
        )
        return source

    def codegen(self, node):
        record = {
            "fused": isinstance(node, FusedSchedulerNode),
            "nodes": len(node.get_nodes()),
            "bodies": len({id(part._body) for part in node.get_nodes()}),
            "private": sorted(private_buffers(node)),
        }
        original(self, node)
        record["removed"] = sorted(V.graph.removed_buffers)
        records.append(record)

    with (
        config.patch(
            post_grad_custom_post_pass=realize_pointwise,
            _pre_fusion_custom_pass=capture,
            force_disable_caches=True,
            inplace_buffers=False,
        ),
        mock.patch.object(TileLangScheduling, "codegen_node", codegen),
        mock.patch.object(TileLangKernel, "codegen", emit),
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
    # M=17 requires a partial second M tile and keeps MM on the extern path.
    if direction == "before":

        def model(a, weight, bias):
            return torch.relu(torch.mm(a, weight) + bias)

        shapes = ((17, 65), (65, 7), (7,))
    elif direction == "after":

        def model(a, weight, bias):
            y = a + bias
            return y * 0.5, torch.mm(y, weight)

        shapes = ((17, 65), (65, 7), (65,))
    else:

        def model(a, weight, bias):
            return torch.mm(a, weight)

        shapes = ((17, 65), (65, 7), (7,))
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
