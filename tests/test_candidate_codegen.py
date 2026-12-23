"""Standalone modules must match the normal wrapper without changing the graph."""

import ast
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from test_fusion import chain, inputs, tilelang_graph
from test_matmul_composition import composition_inputs, rhs_composition
from test_matmul_epilogue import offline_codegen as offline_codegen
from torch._inductor import config
from torch._inductor.codecache import PyCodeCache
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.utils import run_and_get_code

import tilelang_compile_npu as tlcn
from tilelang_compile_npu import compiler
from tilelang_compile_npu.lowering.matmul import matmul_template
from tilelang_compile_npu.scheduling import TileLangScheduling


def _compile_expr(source):
    (expr,) = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_tlcn_compile_kernel"
    ]
    return ast.dump(expr)


def _escape(x, y, z):
    t = x + y
    return t, t * z


def _escape_flat(x, y, z):
    t = x + y
    return t, t.flatten() * z.flatten()


def _flat_bias(x, b, z):
    return (x + b).reshape(-1) * z


def _mixed(x, w):
    return x * w, x.sum(-1)


def _rows(x):
    return x.sum(-1), x.amax(-1)


@pytest.mark.parametrize(
    "fn,visible",
    [(chain, 1), (_escape, 2), (_escape_flat, 2), (lambda x, y, z: (x + y, x * z), 2)],
)
def test_candidate_group_matches_codegen_and_preserves_graph(fn, visible):
    from tilelang.transform.pass_config import PassConfigKey

    with tilelang_graph(fn, inputs(), realize=True) as (graph, scheduler):
        graph.scheduler = scheduler
        (group,) = scheduler.nodes
        nodes = group.get_nodes()
        assert len(nodes) > 1
        backend = scheduler.get_backend(group.get_device())
        backend.compile_options.update(
            target="pto", pass_configs={PassConfigKey.TL_SIMPLIFY: {}}
        )
        with (
            patch.object(SchedulerNode, "mark_run") as mark,
            patch.object(scheduler, "free_buffers") as free,
            patch.object(compiler, "compile_kernel") as compile_kernel,
            patch.object(PyCodeCache, "modules_no_attr", {}),
        ):
            source = backend.generate_kernel_code_from_nodes(nodes, True)
            assert source == backend.generate_kernel_code_from_nodes(
                [group], True, hint_override=1024
            )
            compile_kernel.assert_not_called()
            future, module = scheduler.compile_kernel(nodes)
            assert future is None
            assert module.call is compile_kernel.return_value
            assert compile_kernel.call_args.kwargs["target"] == "pto"
            assert compile_kernel.call_args.kwargs["pass_configs"] == {
                "tl.Simplify": {}
            }
            assert (
                next(iter(backend.compile_options["pass_configs"]))
                is PassConfigKey.TL_SIMPLIFY
            )
            mark.assert_not_called()
            free.assert_not_called()
            assert not graph.removed_buffers and not graph.wrapper_code.lines
            expected = backend._vector_kernel(group)
            assert compile_kernel.call_args.args == (expected.codegen(), True)
            assert module.arg_names == tuple(expected.call_args)
            assert len(module.output_names) == visible
            assert set(module.output_names) == set(graph.get_output_names())
            assert not set(module.arg_names).intersection(expected.removed_buffers)
            for name, arg in zip(module.arg_names, module.get_args(), strict=True):
                layout = graph.get_buffer(name).get_layout()
                assert arg.shape == tuple(layout.size)
                assert arg.stride() == tuple(layout.stride)
                assert arg.dtype == layout.dtype
                assert arg.device == module.device
            minimal = backend.generate_kernel_code_from_nodes(nodes, False)
            assert _compile_expr(minimal) == _compile_expr(source)
            assert not hasattr(PyCodeCache.load(minimal), "get_args")


def test_candidate_validation_keeps_rejected_graph_intact():
    with tilelang_graph(chain, inputs(), realize=True, fuse=False) as (
        graph,
        scheduler,
    ):
        a, b, _ = scheduler.nodes
        generate = scheduler.get_backend(a.get_device()).generate_kernel_code_from_nodes
        with pytest.raises(ValueError, match="at least one"):
            generate([], True)
        with pytest.raises(NotImplementedError, match="distinct"):
            generate([a, a], True)
        with pytest.raises(NotImplementedError, match="ordered"):
            generate([b, a], True)
        assert not graph.removed_buffers and not graph.wrapper_code.lines


def test_unindexed_npu_is_resolved_before_module_caching():
    with tilelang_graph(torch.add, inputs()[:2]) as (_, scheduler):
        (node,) = scheduler.nodes
        backend = scheduler.get_backend(node.get_device())
        with (
            patch.object(node, "get_device", return_value=torch.device("npu")),
            patch.object(torch.npu, "current_device", side_effect=[0, 1]),
        ):
            sources = [
                backend.generate_kernel_code_from_nodes([node], True) for _ in range(2)
            ]
        for index, source in enumerate(sources):
            assert f"device = torch.device('npu:{index}')" in source


@pytest.mark.parametrize("transpose", [True, False])
def test_unchecked_candidate_rejects_incompatible_internal_reads(transpose):
    def model(x, y):
        t = x + y
        return t + t.T if transpose else t.view(-1).flip(0)

    with tilelang_graph(model, inputs()[:2], realize=True, fuse=False) as (
        graph,
        scheduler,
    ):
        producer, consumer = scheduler.nodes
        with pytest.raises(NotImplementedError, match="same-index"):
            scheduler.generate_kernel_code_from_nodes([producer, consumer], True)
        assert not graph.removed_buffers and not graph.wrapper_code.lines


def test_candidate_rejects_empty_and_aliasing_nodes():
    with (
        config.patch(constant_and_index_propagation=False),
        tilelang_graph(torch.add, inputs((0,))[:2]) as (_, scheduler),
    ):
        (empty,) = scheduler.nodes
        backend = scheduler.get_backend(empty.get_device())
        with pytest.raises(NotImplementedError):
            backend.generate_kernel_code_from_nodes([empty], True)

    def concat(x, y):
        return torch.cat((x + 1, y * 2), dim=-1)

    with (
        config.patch(comprehensive_padding=False),
        tilelang_graph(concat, inputs()[:2]) as (graph, scheduler),
    ):
        writer = scheduler.nodes[0]
        assert writer.has_aliasing_or_mutation()
        with pytest.raises(NotImplementedError, match="functional"):
            scheduler.generate_kernel_code_from_nodes([writer], True)
        assert not graph.removed_buffers and not graph.wrapper_code.lines


def test_candidate_matmul_preserves_shared_operand_storage_and_bias_view():
    def lower(bias, a, b):
        return matmul_template(a, b, bias=bias)

    with patch.object(torch, "npu", create=True) as npu:
        npu.get_device_properties.return_value = SimpleNamespace(cube_core_num=24)
        with (
            tilelang_graph(
                lambda x, bias: torch.addmm(bias, x, x.T),
                [torch.randn(32, 64), torch.randn(1, 32)],
                lowering_overrides={torch.ops.aten.addmm.default: lower},
            ) as (graph, scheduler),
            patch.object(compiler, "compile_kernel"),
            patch.object(PyCodeCache, "modules_no_attr", {}),
        ):
            graph.scheduler = scheduler
            (node,) = scheduler.nodes
            assert node.is_template()
            _, module = scheduler.compile_kernel([node])
            # Lowering already captured the target limits for candidate replay.
            npu.get_device_properties.assert_called_once()
            left, right, bias, out = module.get_args()
            assert left.data_ptr() == right.data_ptr()
            assert left.shape == right.shape == (32, 64)
            assert bias.shape == (32,)
            assert out.shape == (32, 32)
            assert module.arg_names[0] == module.arg_names[1]


@contextmanager
def _capture_candidates():
    captured = []
    vector = TileLangScheduling.codegen_node
    template = TileLangScheduling.codegen_template

    def capture(self, node):
        captured.append(self.generate_kernel_code_from_nodes(node.get_nodes(), True))

    def codegen_node(self, node):
        capture(self, node)
        return vector(self, node)

    def codegen_template(self, template_node, epilogue_nodes, prologue_nodes):
        capture(self, self.scheduler.current_node)
        return template(self, template_node, epilogue_nodes, prologue_nodes)

    with (
        patch.object(TileLangScheduling, "codegen_node", codegen_node),
        patch.object(TileLangScheduling, "codegen_template", codegen_template),
    ):
        yield captured


@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_candidate_matmul_prologue_and_epilogue(offline_codegen, target):
    with _capture_candidates() as captured:
        wrapper = offline_codegen(
            rhs_composition, composition_inputs(torch.bfloat16), target
        )
    (source,) = captured
    assert "T.MixedKernel(" in source
    assert _compile_expr(source) == _compile_expr(wrapper)


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("fn", [torch.add, _rows, _flat_bias, _mixed, rhs_composition])
def test_candidate_runs_independently_of_wrapper(fn, target):
    tlcn.install()
    if fn is rhs_composition:
        args = composition_inputs(torch.bfloat16)
    elif fn is _rows:
        args = [torch.randn(13, 65)]
    elif fn is _flat_bias:
        args = [torch.randn(13, 65), torch.randn(65), torch.randn(13 * 65)]
    elif fn is _mixed:
        args = [torch.randn(13, 65), torch.randn(65)]
    else:
        args = inputs((13, 65))[:2]
    args = tuple(arg.npu() for arg in args)
    with (
        _capture_candidates() as captured,
        config.patch(force_disable_caches=True),
        torch.inference_mode(),
    ):
        compiled = torch.compile(
            fn,
            fullgraph=True,
            dynamic=False,
            options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
        )
        result, (wrapper,) = run_and_get_code(compiled, *args)
        (source,) = captured
        assert _compile_expr(source) == _compile_expr(wrapper)
        module = PyCodeCache.load(source)
        assert module.device == args[0].device
        buffers = module.get_args()
        assert len(buffers) == len(module.arg_names)
        for buffer, value in zip(buffers[: len(args)], args, strict=True):
            buffer.copy_(value)
        module.call(*buffers)
        actual = buffers[len(args) :]
        expected = result if isinstance(result, tuple) else (result,)
        assert len(module.output_names) == len(expected)
        for out, reference in zip(actual, expected, strict=True):
            torch.testing.assert_close(out.cpu(), reference.cpu(), rtol=0, atol=0)
