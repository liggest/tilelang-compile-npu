"""Verify integer shifts and rounded division through the shared pointwise handler."""

import pytest
import torch
from test_matmul_epilogue import offline_codegen as offline_codegen
from test_matmul_epilogue import wrapper_kernels
from torch._inductor import config
from torch._inductor.utils import run_and_get_code

import tilelang_compile_npu as tlcn


def _shift(x, y):
    return (
        x << y,
        x >> y,
        x << 3,
        x >> 1,
        x << -1,
        x << 32,
        x >> 32,
        ((x >> 7) & 127).float() * 0.25,
    )


def _divide(x, y):
    return (
        torch.div(x, y, rounding_mode="trunc"),
        x // -1,
        x // -7,
        x // 11,
        x // 32,
        x / ((y & 1) + 1),
        torch.div(x, 32, rounding_mode="trunc"),
    )


def _wide_divide(x, y):
    return x // 4, torch.div(x, 2**37, rounding_mode="trunc")


def _native(x, y):
    return (
        x // y,
        torch.div(x.long(), y.long(), rounding_mode="trunc"),
        x.long() // 3,
        x // 0,
        torch.div(x, 0, rounding_mode="trunc"),
    )


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_integer_arithmetic_source(offline_codegen, dtype, target):
    x = torch.empty(129, dtype=dtype)
    for fn in (_shift, _divide if dtype == torch.int32 else _wide_divide):
        wrapper = offline_codegen(fn, (x, x), target)
        (source,) = wrapper_kernels(wrapper).values()
        assert source.count("T.SimdVF(") == 1
        assert "T.SimtVF(" not in source
        assert "torch.ops.aten." not in wrapper
        assert "T.simd.vshr" in source
        if fn == _divide:
            assert "T.simd.vdiv(" in source
        if fn == _shift:
            assert "T.simd.vshl" in source


def _run(fn, args, target):
    tlcn.install()
    compiled = torch.compile(
        fn,
        fullgraph=True,
        dynamic=False,
        options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
    )
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        expected = fn(*args)
        actual, (wrapper,) = run_and_get_code(compiled, *args)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    return wrapper


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    ("fn", "dtype"),
    [
        (_shift, torch.int32),
        (_shift, torch.int64),
        (_divide, torch.int32),
        (_wide_divide, torch.int64),
        (_native, torch.int32),
        (_native, torch.int64),
    ],
)
def test_integer_arithmetic_npu(fn, dtype, target):
    info = torch.iinfo(dtype)
    numbers = [info.min, info.min + 1, -123, -31, -2, -1, 0, 1, 2, 127, info.max]
    counts = [info.min, -64, -1, 0, 1, 7, 30, 31, 32, 33, 63, 64, 65, info.max]
    if dtype == torch.int64:
        numbers.extend([0x12345678DEADBEEF, -0x23456789BEDFACE])
        counts.extend([2**31, 2**32 - 1, 2**32, 2**32 + 5])
    x = torch.tensor(numbers, dtype=dtype).repeat_interleave(len(counts))
    y = torch.tensor(counts, dtype=dtype).repeat(len(numbers))
    wrapper = _run(fn, (x.npu(), y.npu()), target)
    if fn == _native:
        assert "torch.ops.aten.div.Tensor_mode(" in wrapper
        assert "torch.ops.aten.div.Scalar_mode(" in wrapper
    else:
        assert "torch.ops.aten." not in wrapper
