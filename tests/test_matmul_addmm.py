"""Generated source and eager NPU parity for the shared addmm template."""

from ctypes import c_float
from functools import partial
from unittest.mock import patch

import pytest
import torch
from test_matmul_epilogue import (
    add_bias,
    inputs,
    lower_kernel_source,
    wrapper_kernels,
)
from test_matmul_epilogue import offline_codegen as offline_codegen
from torch._inductor import config
from torch._inductor.codecache import PyCodeCache
from torch._inductor.utils import run_and_get_code

import tilelang_compile_npu as tlcn
from tilelang_compile_npu import compiler


def aten_addmm(x, weight, bias, *, alpha=1, beta=1):
    return torch.ops.aten.addmm.default(bias, x, weight.t(), alpha=alpha, beta=beta)


def addmm_relu(x, weight, bias):
    return aten_addmm(x, weight, bias).relu()


@pytest.fixture(
    params=[
        pytest.param((add_bias, torch.bfloat16, "vector", 1, 1), id="default-rewrite"),
        pytest.param((add_bias, torch.bfloat16, "dense", 1, 1), id="dense-rewrite"),
        pytest.param((aten_addmm, torch.float16, "dense", 1, 1), id="dense-fp16"),
        pytest.param((aten_addmm, torch.bfloat16, "vector", 1, 1), id="bf16-addmm"),
        pytest.param((aten_addmm, torch.float16, "matrix", 1, 1), id="fp16-addmm"),
        pytest.param(
            (aten_addmm, torch.bfloat16, "vector", 1.5, -0.5), id="bf16-scaled"
        ),
        pytest.param(
            (aten_addmm, torch.float16, "matrix", 1.5, -0.5), id="fp16-scaled"
        ),
        pytest.param(
            (aten_addmm, torch.bfloat16, "dense", 1, -0.5009), id="bf16-beta-only"
        ),
        pytest.param(
            (aten_addmm, torch.float16, "vector", 1.001, 1), id="fp16-alpha-only"
        ),
        pytest.param(
            (aten_addmm, torch.float16, "vector", 0.3, 0.7),
            id="fp16-fused-multiply-add",
        ),
        pytest.param(
            (aten_addmm, torch.bfloat16, "ignored", 0.3, 0), id="bf16-scaled-no-bias"
        ),
        pytest.param(
            (aten_addmm, torch.bfloat16, "ignored", 1, 0), id="bf16-beta-zero"
        ),
        pytest.param((aten_addmm, torch.float16, "ignored", 1, 0), id="fp16-beta-zero"),
        pytest.param((addmm_relu, torch.bfloat16, "vector", 1, 1), id="relu"),
    ]
)
def addmm_case(request):
    fn, dtype, bias_kind, alpha, beta = request.param
    m = 32 if fn is add_bias else 13
    x, weight, bias = inputs(m, 64, dtype)
    if beta == -0.5:
        # Both scaled terms cancel after rounding mm, but the FP32 sum is nonzero.
        bias[0] = 3
    if (alpha, beta) == (0.3, 0.7):
        # Rounding alpha * mm separately changes this FP16 result by one ULP.
        x[1].zero_()
        x[1, 0] = 1
        weight[32].zero_()
        weight[32, 0] = 17.03125
        bias[32] = -1.8125
    if bias_kind == "matrix":
        bias = bias.unsqueeze(0)
    elif bias_kind == "dense":
        bias = bias.repeat(m, 1)
        bias[:, 1:] += (torch.arange(m, dtype=dtype) / 16)[:, None]
    elif bias_kind == "ignored":
        bias = torch.full((x.shape[0], 1), torch.nan, dtype=dtype)
    if fn is aten_addmm:
        fn = partial(fn, alpha=alpha, beta=beta)
    return fn, (x, weight, bias), alpha, beta


def test_addmm_shared_frontend(addmm_case, offline_codegen):
    fn, args, alpha, beta = addmm_case
    sources = []
    for target in ("ascend", "pto"):
        wrapper = offline_codegen(fn, args, target)
        assert "extern_kernels.addmm" not in wrapper
        assert "torch.ops.aten.addmm" not in wrapper
        (source,) = wrapper_kernels(wrapper).values()
        sources.append(source)
        code = lower_kernel_source(PyCodeCache.load(source).main, target)
        if target == "ascend":
            assert "asc_mmad" in code and "asc_copy_l0c2ub" in code
        else:
            mlir = PyCodeCache.load(code).main_kernel.compile().mlir_text()
            assert "pto.mad " in mlir and "pto.mte_l0c_ub " in mlir
    assert sources[0] == sources[1]
    source = sources[0]
    tn = 32 if args[0].shape[0] == 32 else 16
    assert f"T.MixedKernel({64 // tn})" in source
    assert ("T.simd.vaxpy(" in source) == (alpha != 1 and beta != 0)
    assert ("T.simd.vmuls(" in source) == (
        beta not in (0, 1) or (alpha != 1 and not beta)
    )
    if beta:
        if args[2].shape == (args[0].shape[0], 64):
            assert f"bias: T.Tensor({tuple(args[2].shape)}," in source
            assert f", col:col + {tn}], bias_ub[" in source
        else:
            assert "bias: T.Tensor((64,)," in source
            assert f"T.copy(bias[col:col + {tn}], bias_ub[:{tn}])" in source
        if (alpha, beta) == (1, 1):
            rounds_mm_first = source.index("sat=False") < source.index("T.simd.vadd(")
            assert rounds_mm_first == (args[2].shape == (args[0].shape[0], 64))
    else:
        assert "bias_ub" not in source and "T.simd.vadd(" not in source


@pytest.mark.parametrize(
    "case",
    [
        "scalar",
        "rows",
        "dense-strided",
        "stride",
        "offset",
        "float32-short-m",
        "float32-wide-n-tail",
        "alpha-zero",
        "alpha-near-one",
        "beta-near-zero",
        "nonfinite-beta",
    ],
)
def test_addmm_native_fallback(case, offline_codegen):
    dtype = torch.float32 if case.startswith("float32-") else torch.bfloat16
    m, n = (16, 24) if case == "float32-wide-n-tail" else (13, 64)
    x, weight, bias = inputs(m, n, dtype)
    fn = partial(aten_addmm)
    if case == "scalar":
        bias = bias[0].clone()
    elif case == "rows":
        bias = torch.ones((13, 1), dtype=dtype)
    elif case == "dense-strided":
        bias = bias[:, None].repeat(1, 13).t()
    elif case == "stride":
        bias = torch.empty(128, dtype=dtype)

        def fn(x, weight, bias):
            return aten_addmm(
                x, weight, torch.ops.aten.slice.Tensor(bias, 0, 0, 128, 2)
            )

    elif case == "offset":
        bias = torch.empty(65, dtype=dtype)

        def fn(x, weight, bias):
            return aten_addmm(x, weight, torch.ops.aten.slice.Tensor(bias, 0, 1, 65))

    elif case == "alpha-zero":
        fn = partial(aten_addmm, alpha=0)
    elif case == "alpha-near-one":
        fn = partial(aten_addmm, alpha=1 + 2**-23)
    elif case == "beta-near-zero":
        fn = partial(aten_addmm, beta=1e-7)
    elif case == "nonfinite-beta":
        fn = partial(aten_addmm, beta=float("inf"))
    wrapper = offline_codegen(fn, (x, weight, bias), "ascend")
    assert "torch.ops.aten.addmm.default(" in wrapper
    assert not wrapper_kernels(wrapper)


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_compiled_addmm_matches_eager_npu(addmm_case, target, monkeypatch, tmp_path):
    fn, cpu_args, alpha, beta = addmm_case
    tlcn.install()
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    actual_compile = compiler.compile_kernel
    launches = []

    def observe(source, *compile_args, **options):
        (tmp_path / "kernel.py").write_text(source)
        kernel = actual_compile(source, *compile_args, **options)

        def launch(*args):
            launches.append(args)
            return kernel(*args)

        return launch

    with config.patch(force_disable_caches=True), torch.inference_mode():
        args = tuple(arg.npu() for arg in cpu_args)
        x, weight, bias = cpu_args
        dtype = x.dtype
        raw = x.float() @ weight.float().t()
        dense_bias = bias.shape == raw.shape
        round_mm = dense_bias or (alpha, beta) not in ((1, 1), (1, 0))
        matmul = raw.to(dtype).float() if round_mm else raw
        if beta:
            bias_term = (beta * bias.float()).to(dtype).float()
            reference = (
                matmul.double() * c_float(alpha).value + bias_term.double()
            ).float()
        else:
            reference = alpha * matmul
        reference = reference.to(dtype)
        if fn is addmm_relu:
            reference = reference.relu()
        if fn is add_bias:
            expected = aten_addmm(*args)
            eager_mm_add = fn(*args).cpu()
            assert torch.all(eager_mm_add[:, 0] == 0)
        else:
            expected = fn(*args)
        expected = expected.cpu()
        torch.testing.assert_close(expected, reference, rtol=0, atol=0)
        if beta == -0.5:
            assert expected[0, 0] == 0
            assert (alpha * raw + beta * bias.float())[0, 0] > 0
        elif (alpha, beta) == (0.3, 0.7):
            separate_ops = (alpha * matmul + bias_term).to(dtype)
            assert expected[1, 32] != separate_ops[1, 32]
        elif (alpha, beta) == (1, 1) and dense_bias:
            assert torch.all(expected[:, 0] == 0)
        elif (alpha, beta) == (1, 1):
            assert torch.all(expected[:, 0] > 0)
        compiled = torch.compile(
            fn,
            backend="inductor",
            options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
            dynamic=False,
            fullgraph=True,
        )
        with patch.object(compiler, "compile_kernel", side_effect=observe):
            actual, (wrapper,) = run_and_get_code(compiled, *args)
        (tmp_path / "wrapper.py").write_text(wrapper)
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    (launch_args,) = launches
    assert len(launch_args) == 3 + bool(beta)
    assert launch_args[0] is args[0] and launch_args[-1] is actual
