"""Extended SIMD math, the two GELU decompositions and precision boundaries."""

import pytest
import torch
from test_matmul_epilogue import offline_codegen as offline_codegen
from test_ops import execute, lower_expression
from test_row_fusion import single_kernel_source
from torch._inductor import config, lowering
from torch._inductor.utils import run_and_get_code

import tilelang_compile_npu as tlcn


def gelu_tanh(x):
    return torch.nn.functional.gelu(x, approximate="tanh")


FUNCTIONS = (
    torch.erf,
    torch.nn.functional.gelu,
    torch.nn.functional.elu,
    gelu_tanh,
    torch.tanh,
    torch.expm1,
    torch.log1p,
)


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("fn", FUNCTIONS)
def test_math_fuses_with_a_pointwise_consumer(offline_codegen, target, fn):
    wrapper = offline_codegen(lambda x: fn(x) + x, (torch.empty(2, 65),), target)
    source = single_kernel_source(wrapper)
    assert "T.SimdVF(" in source
    assert "T.SimtVF(" not in source
    assert "T.simd.vsel(" in source
    assert "T.simd.vadd(" in source
    uses_erf = fn in (torch.erf, torch.nn.functional.gelu)
    assert source.count("T.simd.vmadd(") == (14 if uses_erf else 0)


def _samples(dtype):
    if dtype != torch.float32:
        # Include every low precision input bit pattern and a partial last tile.
        bits = torch.arange(65537, dtype=torch.int32).short()
        return bits.view(dtype)
    edges = torch.tensor(
        [
            0.0,
            1e-40,
            1e-10,
            1e-7,
            0.125,
            0.41,
            0.5,
            1.0,
            1.00295997,
            4.0,
            88.72,
            torch.finfo(dtype).max,
            torch.inf,
            torch.nan,
        ]
    )
    # Exercise both neighbours of the polynomial cutoffs and log1p's pole.
    edges = torch.cat((edges, -edges))
    return torch.cat(
        (
            torch.linspace(-10.0, 10.0, 16385),
            edges,
            torch.nextafter(edges, torch.full_like(edges, -torch.inf)),
            torch.nextafter(edges, torch.full_like(edges, torch.inf)),
        )
    )


@pytest.mark.parametrize("fn", [torch.erf, torch.tanh, torch.expm1, torch.log1p])
def test_simd_math_against_double_precision(fn):
    lower = lowering.lowerings[getattr(torch.ops.aten, fn.__name__).default]
    emitter = lower_expression(lambda x, _: lower(x))
    samples = _samples(torch.float32)
    # Test a range of ordinary arguments and every boundary, with a tail.
    values = torch.cat((samples[:16385:67], samples[16385:]))
    for chunk in values.split(64):
        x = torch.nn.functional.pad(chunk, (0, 64 - len(chunk)))
        actual, _ = execute(emitter, {"left": x}, valid=len(chunk))
        expected = fn(chunk.double()).float()
        torch.testing.assert_close(
            actual[: len(chunk)], expected, rtol=5e-7, atol=0, equal_nan=True
        )
        assert torch.all(actual[len(chunk) :] == 0)


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("fn", FUNCTIONS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_extended_math_on_npu(target, fn, dtype):
    tlcn.install()
    with config.patch(force_disable_caches=True), torch.inference_mode():
        x = _samples(dtype).npu()
        expected = fn(x).cpu()
        compiled = torch.compile(
            fn,
            fullgraph=True,
            dynamic=False,
            options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
        )
        actual, (wrapper,) = run_and_get_code(compiled, x)
        single_kernel_source(wrapper)
        actual = actual.cpu()
    # In the negative GELU tail, cancellation in 1 + erf (or tanh) can
    # amplify the relative error of a single FP32 rounding step.
    gelu = fn in (torch.nn.functional.gelu, gelu_tanh)
    rtol = 1e-6 if dtype == torch.float32 else torch.finfo(dtype).eps
    torch.testing.assert_close(
        actual, expected, rtol=rtol, atol=1e-6 if gelu else 0, equal_nan=True
    )
    zeros = (expected == 0) & (actual == 0)
    assert torch.equal(actual[zeros].signbit(), expected[zeros].signbit())
