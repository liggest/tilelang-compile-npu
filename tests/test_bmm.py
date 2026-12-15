"""Batched Cube scheduling, 3D storage views and native BMM fallbacks."""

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


def test_bmm_keeps_2d_fusion_stages_separate(offline_codegen):
    def fn(x, y):
        return torch.bmm(x * 0.5, y.transpose(1, 2)).relu()

    args = (torch.empty(3, 32, 64), torch.empty(3, 32, 64))
    kernels = wrapper_kernels(offline_codegen(fn, args, "ascend"))
    assert len(kernels) == 3
    assert sum("T.gemm(" in source for source in kernels.values()) == 1
    assert all("T.MixedKernel(" not in source for source in kernels.values())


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
    "batch,m,k,n,layout,dtype",
    [
        (2, 8, 64, 32, "dense", torch.float32),
        (256, 5, 16, 5, "gram", torch.float32),
        (37, 9, 48, 7, "dense", torch.float32),
        (3, 48, 48, 80, "transposed", torch.bfloat16),
        (5, 7, 1, 5, "dense", torch.float32),
        (5, 7, 2, 5, "dense", torch.float32),
        (3, 11, 13, 32, "dense", torch.float16),
        (7, 8, 95, 32, "transposed", torch.bfloat16),
        (5, 11, 511, 7, "transposed", torch.float32),
        (3, 8, 513, 32, "dense", torch.float32),
    ],
)
def test_compiled_bmm(batch, m, k, n, layout, dtype, target):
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
    if k == 1:
        # Inductor decomposes the outer product into a broadcast multiply.
        assert name.startswith("tl_mul_")
    else:
        assert name.startswith("tl_bmm_") and "T.gemm(" in source
    assert result.is_contiguous()
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
