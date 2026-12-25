"""Strict row-bias addmm dispatch and FP32 accumulation order."""

from functools import partial
from unittest.mock import patch

import pytest
import torch
from test_matmul_addmm import aten_addmm
from test_matmul_epilogue import lower_kernel_source, wrapper_kernels
from test_matmul_epilogue import offline_codegen as offline_codegen
from torch._inductor import config
from torch._inductor.codecache import PyCodeCache
from torch._inductor.utils import run_and_get_code

import tilelang_compile_npu as tlcn

NATIVE = "torch.ops.aten.addmm.out("


def residual(x, weight, bias, skip):
    return torch.nn.functional.linear(x, weight, bias) + skip


def prologue(x, weight, bias):
    return torch.addmm(bias, x.relu(), weight.t())


@pytest.mark.parametrize(
    "dtype,shape,alpha,beta,strict,native",
    [
        (torch.float16, (768,), 1, 1, True, True),
        (torch.bfloat16, (1, 768), 1, 1, True, True),
        (torch.bfloat16, (768,), 1, 1, False, False),
        (torch.float32, (768,), 1, 1, True, False),
        (torch.float16, (50, 768), 1, 1, True, False),
        (torch.bfloat16, (768,), 1, 0, True, False),
        (torch.float16, (768,), 0.5, 1, True, False),
        (torch.bfloat16, (768,), 1, 0.5, True, False),
    ],
)
def test_standalone_bias_dispatch(
    offline_codegen, dtype, shape, alpha, beta, strict, native
):
    args = tuple(torch.empty(s, dtype=dtype) for s in ((50, 256), (768, 256), shape))
    with config.patch(emulate_precision_casts=strict):
        wrapper = offline_codegen(
            partial(aten_addmm, alpha=alpha, beta=beta), args, "ascend"
        )
    assert (NATIVE in wrapper) == native
    assert bool(wrapper_kernels(wrapper)) != native
    assert "ones_l0" not in wrapper


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("fuse", [False, True])
def test_dispatch_waits_for_actual_fusion(offline_codegen, dtype, fuse):
    args = tuple(
        torch.empty(s, dtype=dtype)
        for s in ((1, 50, 768), (768, 768), (768,), (1, 50, 768))
    )
    sources = []
    for target in ("ascend", "pto"):
        with config.patch(emulate_precision_casts=True, epilogue_fusion=fuse):
            wrapper = offline_codegen(residual, args, target)
        assert (NATIVE in wrapper) != fuse
        (source,) = wrapper_kernels(wrapper).values()
        sources.append(source)
        if fuse:
            assert source.count("T.gemm(ones_l0") == 1
            assert "clear_accum=False" in source and "step == 0" not in source
            assert "bias_ub" not in source
            assert source.index("sat=False") < source.index("T.simd.vadd(")
        else:
            assert "T.gemm(" not in source
    assert sources[0] == sources[1]


@pytest.mark.parametrize(
    "m,n,k",
    [
        (13, 16, 64),  # Two short Vector subcores and an odd M.
        (50, 32, 512),  # Two 64 x 256 A tiles leave no L0A for the ones.
        (65, 32, 257),  # Partial M and K on the final tile.
        (512, 512, 64),  # Multiple output tiles per Cube core.
    ],
)
def test_bias_init_tiles(offline_codegen, m, n, k):
    args = tuple(
        torch.empty(s, dtype=torch.bfloat16) for s in ((m, k), (n, k), (n,), (m, n))
    )
    for target in ("ascend", "pto"):
        with config.patch(emulate_precision_casts=True):
            wrapper = offline_codegen(residual, args, target)
        (source,) = wrapper_kernels(wrapper).values()
        assert source.index("T.gemm(ones_l0") < source.index("T.gemm(a_l0")
        if m == 50:
            assert "T.Pipelined(" not in source
        code = lower_kernel_source(PyCodeCache.load(source).main, target)
        if target == "pto":
            code = PyCodeCache.load(code).main_kernel.compile().mlir_text()
        assert ("asc_mmad" if target == "ascend" else "pto.mad ") in code


@pytest.mark.parametrize("n,k,stages", [(16, 2048, 3), (4096, 2048, 3), (8192, 16, 4)])
def test_bias_load_event_budget(offline_codegen, n, k, stages):
    # Without a separate bias event, four K stages exhaust all eight
    # MTE2/MTE1 flags and PTO spills synchronization to get_buf/rls_buf.
    args = tuple(
        torch.empty(s, dtype=torch.float16) for s in ((16, k), (n, k), (n,), (16, n))
    )
    with config.patch(emulate_precision_casts=True):
        wrapper = offline_codegen(residual, args, "pto")
    (source,) = wrapper_kernels(wrapper).values()
    assert "T.gemm(ones_l0" in source and f"num_stages={stages}" in source
    code = lower_kernel_source(PyCodeCache.load(source).main, "pto")
    ir = PyCodeCache.load(code).main_kernel.compile().mlir_text()
    assert "pto.get_buf" not in ir and "pto.rls_buf" not in ir


def test_bias_init_ub_budget(offline_codegen):
    from tilelang_compile_npu.lowering import matmul

    args = tuple(
        torch.empty(shape, dtype=torch.float16)
        for shape in ((32, 64), (64, 64), (64,), (32, 64))
    )
    # Per AIV: padded FP32 accumulator and FP16 residual, output, then ones.
    required = 17 * 32 * (4 + 2) + 16 * 32 * 2 + 16 * 16 * 2
    for limit, fused in [(required, True), (required - 1, False)]:
        with (
            patch.object(matmul, "vector_ub_capacity", return_value=limit),
            config.patch(emulate_precision_casts=True),
        ):
            wrapper = offline_codegen(residual, args, "ascend")
        assert ("T.gemm(ones_l0" in wrapper) == fused
        assert (NATIVE in wrapper) != fused


def test_strict_bias_prologue_only(offline_codegen):
    args = tuple(
        torch.empty(s, dtype=torch.float16) for s in ((32, 64), (64, 64), (64,))
    )
    with config.patch(emulate_precision_casts=True):
        wrapper = offline_codegen(prologue, args, "ascend")
    (source,) = wrapper_kernels(wrapper).values()
    assert "T.gemm(ones_l0" in source and "pre0_staged" in source


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "fused,m,n,k",
    [(False, 50, 192, 768), (True, 50, 192, 768), (True, 128, 1024, 3072)],
)
def test_addmm_bias_cancellation(target, dtype, fused, m, n, k):
    # Putting 0.5 first loses it to +2**24 before -2**24 cancels the sum.
    # A post-reduction bias add would leave 0.5, even in FP32.
    x = torch.zeros(m, k, dtype=dtype)
    weight = torch.zeros(n, k, dtype=dtype)
    x[:, 0] = x[:, 256] = 4096
    weight[:, 0], weight[:, 256] = 4096, -4096
    weight[0].zero_()  # Bias must still be present exactly once.
    bias = torch.full((n,), 0.5, dtype=dtype)
    if fused:
        fn = residual
        args = (x.unsqueeze(0), weight, bias, torch.ones(1, m, n, dtype=dtype))
    else:
        fn = torch.addmm
        args = (bias.unsqueeze(0), x, weight.t().contiguous())
    tlcn.install()
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        inputs = tuple(t.npu() for t in args)
        compiled = torch.compile(
            fn,
            fullgraph=True,
            dynamic=False,
            options={
                "npu_backend": "tilelang",
                "tilelang_options": {"target": target},
                "emulate_precision_casts": True,
            },
        )
        result, (wrapper,) = run_and_get_code(compiled, *inputs)
        expected = fn(*inputs)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert (NATIVE in wrapper) != fused
    assert ("T.gemm(ones_l0" in wrapper) == fused
