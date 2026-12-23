"""Batched Cube and SIMT scheduling, 3D storage views and native fallbacks."""

import re
from functools import partial
from unittest.mock import patch

import pytest
import torch
from test_matmul import check_cube_dataflow, compile_cube
from test_matmul_epilogue import offline_codegen as offline_codegen
from test_matmul_epilogue import wrapper_kernels
from torch._inductor import config
from torch._inductor.utils import run_and_get_code

import tilelang_compile_npu as tlcn
from tilelang_compile_npu import compiler


def gram(x):
    return torch.bmm(x, x.transpose(1, 2))


@pytest.mark.parametrize("transpose_rhs", [False, True])
@pytest.mark.parametrize("k,tile_k", [(2, 16), (513, 256)])
def test_bmm_k_tail_dataflow(k, tile_k, transpose_rhs):
    # Unused columns in CpuCube still contain NaNs or an earlier K tile.
    check_cube_dataflow(
        torch.bfloat16, 7, 16, k, transpose_rhs, tile_k, batch_shape=(3,)
    )


def test_bmm_keeps_shared_storage_and_batch_dimension(offline_codegen):
    wrapper = offline_codegen(gram, (torch.empty(37, 7, 48),), "ascend")
    ((name, source),) = wrapper_kernels(wrapper).items()
    assert name.startswith("tl_bmm_")
    assert re.search(rf"{name}\((\w+), \1,", wrapper)
    assert 'C: T.Tensor((37, 7, 7), "float32")' in source
    assert "T.Kernel(28)" in source
    assert "if tile < 37:" in source
    assert "T.copy(acc[:7, :7], C[batch," in source


@pytest.mark.parametrize(
    "k,n,axis",
    [(13, 32, "tiles"), (128, 64, "tiles"), (129, 64, None), (257, 16, "k")],
)
def test_bmm_pipeline_axis_and_l0_capacity(offline_codegen, k, n, axis):
    args = (torch.empty(61, 8, k), torch.empty(61, k, n))
    ((_, source),) = wrapper_kernels(offline_codegen(torch.bmm, args, "ascend")).items()
    assert ("T.Pipelined((88 - bx) // 28, num_stages=2)" in source) == (axis == "tiles")
    assert ("for step in T.Pipelined(2, num_stages=2)" in source) == (axis == "k")
    assert ("T.annotate_buffer_versions" in source) == (axis is not None)
    assert ("acc: 2" in source) == (axis == "tiles")


def test_bmm_keeps_2d_fusion_stages_separate(offline_codegen):
    def fn(x, y):
        return torch.bmm(x * 0.5, y.transpose(1, 2)).relu()

    args = (torch.empty(3, 32, 64), torch.empty(3, 32, 64))
    kernels = wrapper_kernels(offline_codegen(fn, args, "ascend"))
    assert len(kernels) == 3
    assert sum("T.gemm(" in source for source in kernels.values()) == 1
    assert all("T.MixedKernel(" not in source for source in kernels.values())


@pytest.mark.parametrize(
    "batch,m,k,n,simt",
    [
        (448, 4, 8, 4, True),
        (448, 2, 16, 2, False),
        (512, 4, 13, 7, True),
        (512, 6, 16, 4, False),
        (896, 8, 16, 4, True),  # One pass on 56 Vector cores.
        (897, 8, 16, 4, False),
        (1792, 8, 16, 4, True),
        (1024, 4, 13, 7, True),
        (256, 4, 13, 7, False),
        (1024, 8, 16, 8, False),
        (1024, 4, 17, 7, False),
    ],
)
def test_simt_bmm_requires_many_short_underfilled_products(
    offline_codegen, batch, m, k, n, simt
):
    args = (torch.empty(batch, m, k), torch.empty(batch, k, n))
    ((_, source),) = wrapper_kernels(offline_codegen(torch.bmm, args, "pto")).items()
    assert ("T.SimtVF(" in source) == simt
    assert ("T.gemm(" in source) != simt


@pytest.mark.parametrize(
    "batch,m,k,shared,simt",
    [
        (1024, 5, 16, False, True),
        (1024, 5, 16, True, False),
        (1024, 5, 12, True, False),
        (4096, 4, 16, True, False),
        (4096, 3, 16, True, True),
    ],
)
def test_bmm_accounts_for_shared_cube_loads(offline_codegen, batch, m, k, shared, simt):
    x = torch.empty(batch, m, k)
    if shared:
        fn, args = gram, (x,)
    else:
        fn, args = torch.bmm, (x, torch.empty_like(x).transpose(1, 2))
    ((_, source),) = wrapper_kernels(offline_codegen(fn, args, "pto")).items()
    assert ("T.SimtVF(" in source) == simt
    assert ("T.copy(a_l1, b_l0)" in source) == (shared and not simt)


@pytest.mark.parametrize("case", ["batch-stride", "offset"])
def test_bmm_fallback(offline_codegen, case):
    a = torch.empty(4, 32, 32)
    b = torch.empty(8 if case == "batch-stride" else 4, 32, 32)

    def fn(x, y):
        if case == "batch-stride":
            return torch.bmm(x, y[::2])
        return torch.bmm(x[1:], y[1:])

    wrapper = offline_codegen(fn, (a, b), "pto")
    assert not wrapper_kernels(wrapper)
    assert "torch.ops.aten.bmm.default(" in wrapper


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    "batch,m,k,n,layout,dtype,kernel",
    [
        (2, 8, 64, 32, "dense", torch.float32, "cube"),
        (145, 7, 13, 8, "transposed", torch.float32, "cube"),
        (257, 8, 16, 8, "dense", torch.float32, "cube"),
        (256, 32, 32, 32, "gram", torch.float32, "cube"),
        (256, 16, 32, 16, "dense", torch.bfloat16, "cube"),
        (257, 7, 13, 7, "gram", torch.float32, "cube"),
        (3, 16, 513, 16, "gram", torch.bfloat16, "cube"),
        (256, 5, 16, 5, "gram", torch.float32, "cube"),
        (365, 5, 16, 5, "gram", torch.float32, "cube"),
        (1024, 5, 16, 5, "gram", torch.float32, "cube"),
        (1024, 5, 12, 5, "gram", torch.float32, "cube"),
        (1024, 3, 9, 3, "gram", torch.float32, "simt"),
        (1025, 4, 13, 7, "dense", torch.float32, "simt"),
        (2049, 5, 9, 4, "transposed", torch.float32, "simt"),
        (61, 8, 13, 32, "dense", torch.float32, "cube"),
        (64, 16, 128, 64, "transposed", torch.float32, "cube"),
        (65, 7, 95, 32, "transposed", torch.bfloat16, "cube"),
        (5, 48, 31, 80, "dense", torch.float16, "cube"),
        (5, 48, 63, 80, "transposed", torch.float32, "cube"),
        (37, 9, 48, 7, "dense", torch.float32, "cube"),
        (3, 48, 48, 80, "transposed", torch.bfloat16, "cube"),
        (5, 7, 1, 5, "dense", torch.float32, "mul"),
        (5, 7, 2, 5, "dense", torch.float32, "cube"),
        (3, 11, 13, 32, "dense", torch.float16, "cube"),
        (7, 8, 95, 32, "transposed", torch.bfloat16, "cube"),
        (5, 11, 511, 7, "transposed", torch.float32, "cube"),
        (3, 8, 513, 32, "dense", torch.float32, "cube"),
        (3, 8, 513, 64, "dense", torch.float32, "cube"),
    ],
)
def test_compiled_bmm(batch, m, k, n, layout, dtype, kernel, target):
    tlcn.install()
    rng = torch.Generator().manual_seed(87)

    def tensor(*shape):
        return (torch.randint(-17, 19, shape, generator=rng) / 32).to(dtype)

    x = tensor(batch, m, k)
    if layout == "gram":
        fn, args = gram, (x,)
    else:
        y = (
            tensor(batch, n, k).transpose(1, 2)
            if layout == "transposed"
            else tensor(batch, k, n)
        )
        fn, args = torch.bmm, (x, y)
    expected = fn(*(arg.float() for arg in args)).to(dtype)
    with config.patch(force_disable_caches=True), torch.inference_mode():
        compiled = torch.compile(
            fn,
            backend="inductor",
            options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
            fullgraph=True,
            dynamic=False,
        )
        with patch.object(
            compiler, "compile_kernel", partial(compile_cube, dtype=dtype)
        ):
            result, (wrapper,) = run_and_get_code(
                compiled, *(arg.npu() for arg in args)
            )
    ((name, source),) = wrapper_kernels(wrapper).items()
    if kernel == "mul":
        # Inductor decomposes the outer product into a broadcast multiply.
        assert name.startswith("tl_mul_")
    elif kernel == "simt":
        assert name.startswith("tl_bmm_") and "T.SimtVF(" in source
    else:
        assert name.startswith("tl_bmm_") and "T.gemm(" in source
    assert result.is_contiguous()
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
