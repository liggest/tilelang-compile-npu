"""Exercise DMA row transposes and their fallback on real pointwise bodies."""

from unittest.mock import patch

import pytest
import torch
from test_candidate_codegen import _compile_expr
from test_codegen import execute, make_kernel
from test_fusion import native_graph, tilelang_graph
from test_fusion_device import check_ub_usage
from torch._inductor import config, ir
from torch._inductor.codecache import PyCodeCache
from torch._inductor.utils import run_and_get_code
from torch._inductor.virtualized import V

import tilelang_compile_npu as tlcn
from tilelang_compile_npu.codegen.kernel import TileLangKernel
from tilelang_compile_npu.codegen.pointwise_plan import TransposePlan
from tilelang_compile_npu.codegen.resources import UBBudgetExceeded


def transpose_rows(x):
    return x.transpose(-3, -2).contiguous()


@pytest.mark.parametrize(
    "fn,shape,dtype,dma",
    [
        (transpose_rows, (3, 7, 24), torch.float32, True),
        (transpose_rows, (2, 5, 12, 48), torch.float16, True),
        (transpose_rows, (2, 3, 4, 7, 64), torch.bfloat16, True),
        (transpose_rows, (2, 64, 3, 64), torch.float32, True),
        (lambda x: transpose_rows(x) + 1.0, (2, 3, 5, 32), torch.float32, False),
        (
            lambda x: x.transpose(-3, -2).half().contiguous(),
            (2, 3, 5, 32),
            torch.float32,
            False,
        ),
        (
            lambda x: x.transpose(-3, -2).flip((0,)).contiguous(),
            (2, 3, 5, 32),
            torch.float32,
            False,
        ),
        (
            lambda x: x.transpose(-3, -2).transpose(0, 1).contiguous(),
            (2, 2, 3, 5, 32),
            torch.float32,
            False,
        ),
        (transpose_rows, (2, 3, 5, 33), torch.float32, False),
        (transpose_rows, (2, 65, 5, 64), torch.float32, False),
    ],
    ids=(
        "3d",
        "batched",
        "5d",
        "16KiB",
        "arithmetic",
        "cast",
        "reverse-batch",
        "shuffle-batches",
        "unaligned",
        "large-tile",
    ),
)
def test_row_transpose_requires_an_unmodified_aligned_strip(fn, shape, dtype, dma):
    x = torch.randn(shape, dtype=dtype)
    expected = fn(x)
    actual = torch.full_like(expected, float("nan"))
    with native_graph(fn, (x,), realize=False) as (graph, scheduler):
        (node,) = scheduler.nodes
        (src,) = graph.graph_inputs
        (dst,) = graph.get_output_names()
        kernel = TileLangKernel(node, max_blocks=4)
        plan = kernel.plan()
        source = kernel.codegen()
        assert plan is kernel.plan()
        assert source == kernel.codegen()
        assert kernel.call_args == [src, dst]
        check_ub_usage(source, plan.ub)
        if dma:
            m, _, d = shape[-3:]
            assert isinstance(plan, TransposePlan) and plan.shape == shape
            assert plan.tile_count == x.numel() // (m * d)
            assert plan.grid == min(plan.tile_count, 4)
            rounds = (plan.tile_count + plan.grid - 1) // plan.grid
            assert f"T.serial({rounds})" in source
            assert plan.ub.total_bytes == m * d * dtype.itemsize
            assert source.count("T.alloc_shared") == 1
            assert source.count("T.copy(") == 2
            assert "T.SimdVF" not in source and "T.fill" not in source
        else:
            assert not isinstance(plan, TransposePlan)
            assert "T.SimdVF" in source
        execute(kernel, graph, {src: x, dst: actual})
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("batches,dma", [(2**24 - 1, True), (2**24, False)])
def test_dma_index_range_is_bounded_without_allocating_large_tensors(batches, dma):
    kernel, graph = make_kernel(
        (batches, 2, 2, 32),
        inputs={"x": (batches, 2, 2, 32)},
        expression=lambda loads, i: loads["x"]([i[0], i[2], i[1], i[3]]),
    )
    with V.set_graph_handler(graph):
        assert isinstance(kernel.plan(), TransposePlan) is dma
        if dma:
            assert PyCodeCache.load(kernel.codegen()).main is not None


@pytest.mark.parametrize("alias", ["x", "result"])
def test_dma_does_not_reinterpret_a_non_owning_buffer(alias):
    kernel, graph = make_kernel(
        (5, 3, 32),
        inputs={"x": (3, 5, 32)},
        expression=lambda loads, i: loads["x"]([i[1], i[0], i[2]]),
    )
    with V.set_graph_handler(graph):
        view = graph.get_buffer(alias)
        layout = view.get_layout()
        base = ir.InputBuffer(name="base", layout=layout)
        graph.graph_inputs["base"] = base
        view.layout = ir.NonOwningLayout(ir.ReinterpretView(data=base, layout=layout))
        assert not isinstance(kernel.plan(), TransposePlan)
        assert "T.SimdVF" in kernel.codegen()


@pytest.mark.parametrize("m", [3, 16])
def test_dma_and_generic_plans_have_independent_ub_limits(m):
    x = torch.randn(2, m, 5, 32)
    needed = m * 32 * x.element_size()
    with native_graph(transpose_rows, (x,), realize=False) as (graph, scheduler):
        (node,) = scheduler.nodes
        at_limit = TileLangKernel(node, max_blocks=4, ub_capacity_bytes=needed)
        assert isinstance(at_limit.plan(), TransposePlan)
        check_ub_usage(at_limit.codegen(), at_limit.plan().ub)
        below = TileLangKernel(node, max_blocks=4, ub_capacity_bytes=needed - 1)
        if m == 3:
            # Only the single DMA allocation fits at the exact boundary.
            with pytest.raises(UBBudgetExceeded):
                below.plan()
        else:
            assert not isinstance(below.plan(), TransposePlan)
            assert below.plan().ub.total_bytes < needed
            check_ub_usage(below.codegen(), below.plan().ub)
            (src,) = graph.graph_inputs
            (dst,) = graph.get_output_names()
            result = torch.empty_like(transpose_rows(x))
            execute(below, graph, {src: x, dst: result})
            torch.testing.assert_close(result, transpose_rows(x), rtol=0, atol=0)


def test_candidate_and_wrapper_share_the_dma_plan():
    x = torch.randn(2, 5, 12, 48, dtype=torch.float16)
    with tilelang_graph(transpose_rows, (x,)) as (graph, scheduler):
        graph.scheduler = scheduler
        (node,) = scheduler.nodes
        backend = scheduler.get_backend(node.get_device())
        kernel = backend._vector_kernel(node)
        assert isinstance(kernel.plan(), TransposePlan)
        candidate = backend.generate_kernel_code_from_nodes([node], True)
        assert not graph.wrapper_code.lines and not graph.removed_buffers
        assert _compile_expr(candidate) == _compile_expr(
            backend.generate_kernel_code_from_nodes([node])
        )
        with (
            patch.object(
                graph.wrapper_code, "generate_tilelang_call", create=True
            ) as emit,
            patch.object(node, "mark_run"),
            patch.object(scheduler, "free_buffers"),
        ):
            backend.codegen_node(node)
            assert emit.call_args.args[0] == kernel.codegen()
            assert repr(kernel.codegen()) in candidate
            assert emit.call_args.args[-1] == kernel.call_args


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    "shape,dtype,dma",
    [
        ((1, 16, 128, 128), torch.float32, True),
        ((2, 5, 73, 48), torch.float16, True),
        ((3, 7, 23, 64), torch.bfloat16, True),
        ((2, 5, 13, 33), torch.float32, False),
    ],
)
def test_row_transpose_on_device(shape, dtype, dma, target, tmp_path, monkeypatch):
    tlcn.install()
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        x = torch.randn(shape, dtype=dtype)
        x.flatten()[:4] = torch.tensor(
            [float("nan"), -0.0, float("inf"), -float("inf")]
        )
        compiled = torch.compile(
            transpose_rows,
            fullgraph=True,
            dynamic=False,
            options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
        )
        actual, (wrapper,) = run_and_get_code(compiled, x.npu())
        assert "_tlcn_compile_kernel" in wrapper
        assert ("T.SimdVF" not in wrapper) is dma
        assert actual.is_contiguous()
        assert torch.equal(
            actual.cpu().view(torch.uint8), transpose_rows(x).view(torch.uint8)
        )
