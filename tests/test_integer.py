"""Exercise integer SIMD source generation, wrapping arithmetic and range indices."""

import pytest
import sympy
import torch
from test_matmul_epilogue import offline_codegen as offline_codegen
from test_matmul_epilogue import wrapper_kernels
from torch._inductor import config
from torch._inductor.utils import run_and_get_code

import tilelang_compile_npu as tlcn
from tilelang_compile_npu.codegen.integer import index_vector
from tilelang_compile_npu.codegen.ops import TileLangOpsHandler


def _calculate(x, y):
    return (
        ((x + y) * x) ^ ((x - y) & (~x | y)),
        -x,
        -7 - x,
        (x + 2) * -3,
        (x & -9) | (x ^ 5),
        ((x - x) + y) ^ (x * 0 + x),
    )


def _range(x):
    start = 2**35 if x.dtype == torch.int64 else -37
    return torch.arange(start, start - 997, -3, dtype=x.dtype, device=x.device)


def _column(x, bias):
    column = torch.arange(-9, x.shape[-1] - 9, dtype=x.dtype, device=x.device)
    return (x + column) ^ bias, (x.int() - bias.int()).long()


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_integer_source_and_device_lowering(
    offline_codegen, target, dtype, monkeypatch, tmp_path
):
    from tilelang.backend.target import determine_target
    from tilelang.engine.lower import lower
    from torch._inductor.codecache import PyCodeCache

    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    x = torch.empty(59, 129, dtype=dtype)
    wrapper = offline_codegen(_calculate, (x, x), target)
    (source,) = wrapper_kernels(wrapper).values()
    assert source.count("with T.SimdVF(") == 1
    assert "T.SimtVF(" not in source
    assert "T.simd.vxor(" in source
    assert "T.simd.vnot(" in source
    assert "T.simd.vmul(" in source
    if dtype == torch.int64:
        assert "T.simd.vaddc(" in source
        assert "T.simd.vmull(" in source
    assert "torch.ops.aten." not in wrapper
    with determine_target(target, return_object=True):
        lower(
            PyCodeCache.load(source).main,
            target=target,
            enable_host_codegen=False,
            enable_device_compile=False,
        )


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_arange_has_no_data_inputs(offline_codegen, target, dtype):
    x = torch.empty(1, dtype=dtype)
    (source,) = wrapper_kernels(offline_codegen(_range, (x,), target)).values()
    assert "in_ptr" not in source
    assert "T.simd.vci(" in source
    assert "T.SimtVF(" not in source
    assert "T.simd.vmul(" in source


def test_index_extent_and_dtype_guard():
    ops = TileLangOpsHandler(emit=lambda expression: "reg", load=None, store=None)
    index = sympy.Symbol("index", integer=True, nonnegative=True)
    with pytest.raises(NotImplementedError, match="out of range"):
        index_vector(ops, index + 2**31 - 2, torch.int32, index, 3)
    with pytest.raises(NotImplementedError, match="affine axis"):
        index_vector(ops, index**2, torch.int64, index, 3)
    with pytest.raises(NotImplementedError, match="index dtype"):
        index_vector(ops, index, torch.float64, index, 3)
    assert index_vector(ops, 42, torch.int64, index, 3).dtype == torch.int64


@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_integer_rejects_stride(offline_codegen, target):
    x = torch.empty(11, 13, dtype=torch.int32)
    with pytest.raises(NotImplementedError, match="contiguous"):
        offline_codegen(lambda a: a + 3, (x.t(),), target)


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("model", [_calculate, _range, _column])
def test_integer_results_match_wrapped_cpu(model, dtype, target):
    tlcn.install()
    generator = torch.Generator().manual_seed(9)
    x = torch.randint(-(2**30), 2**30, (59, 129), dtype=dtype, generator=generator)
    bounds = torch.iinfo(dtype)
    x[0, :5] = torch.tensor([bounds.min, bounds.max, -1, 0, 1], dtype=dtype)
    args = (x,)
    if model is _calculate:
        args = (x, x.roll(1, 1))
    elif model is _column:
        args = (x, torch.arange(129, dtype=torch.int32))
    compiled = torch.compile(
        model,
        fullgraph=True,
        dynamic=False,
        options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
    )
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        expected = model(*args)
        actual, (wrapper,) = run_and_get_code(compiled, *(a.npu() for a in args))
    actual = torch.utils._pytree.tree_map(lambda v: v.cpu(), actual)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert "T.SimdVF(" in wrapper
    assert "torch.ops.aten." not in wrapper


def _mixed(x, i):
    return (
        x + i,
        x + i.float(),
        torch.where(i > 0, x, 0.0),
        x.long(),
        x.int(),
        i.float(),
        torch.where(i <= 0, i, -i),
        (i * 3).float() * x + 1.0,
        (x * 5.5).long().float() - i.float(),
        i.bool(),
        (i & 7).bool().long(),
    )


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_mixed_types_fuse(offline_codegen, target, dtype):
    x = torch.empty(9, 67)
    i = torch.empty_like(x, dtype=dtype)
    wrapper = offline_codegen(_mixed, (x, i), target)
    (source,) = wrapper_kernels(wrapper).values()
    assert source.count("T.SimdVF(") == 1
    assert "T.SimtVF(" not in source
    assert "T.simd.vcvt(" in source
    assert "T.simd.vsel(" in source
    assert "torch.ops.aten." not in wrapper


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_mixed_types_match_eager(target, dtype):
    tlcn.install()
    generator = torch.Generator().manual_seed(451)
    x = torch.randn((9, 67), generator=generator) * 1e4
    bounds = torch.iinfo(dtype)
    i = torch.randint(bounds.min, bounds.max, x.shape, dtype=dtype, generator=generator)
    i[0, :5] = torch.tensor([bounds.min, bounds.max, -1, 0, 1], dtype=dtype)
    compiled = torch.compile(
        _mixed,
        fullgraph=True,
        dynamic=False,
        options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
    )
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        expected = _mixed(x, i)
        actual, (wrapper,) = run_and_get_code(compiled, x.npu(), i.npu())
    torch.testing.assert_close(tuple(t.cpu() for t in actual), expected, rtol=0, atol=0)
    assert "T.SimtVF(" not in wrapper
    assert "torch.ops.aten." not in wrapper


def test_int64_conversion_groups(offline_codegen):
    def model(x):
        return (x.long() + 3).float()

    args = (torch.empty(97),)
    wrapper = offline_codegen(model, args, "ascend")
    (source,) = wrapper_kernels(wrapper).values()
    (pto_source,) = wrapper_kernels(offline_codegen(model, args, "pto")).values()
    assert pto_source == source
    assert source.count("with T.SimdVF(") == 1
    assert "T.SimtVF(" not in source
    assert "torch.ops.aten." not in wrapper
    assert source.count('"int64", round="ROUND_Z"') == 2
    assert source.count('"int64x32"') == 2
    assert source.count("T.simd.vcvt(") == 4


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_int64_rounding_and_literal_selection(target):
    def model(values):
        return (
            values.float(),
            torch.where(values > 0, 2**45 + 1, -(2**33) + 1),
            values.abs(),
            values.relu(),
            torch.maximum(values, values + 1),
            torch.minimum(values, values + 1),
        )

    # Check each power-of-two transition, both even and odd FP32 halfway
    # cases and their immediate neighbours, with both signs.
    edges = [0, -1, -(2**63), 2**63 - 1]
    edges += [
        sign * (2**power + offset + delta)
        for power in range(24, 63)
        for offset in (0, 2 ** (power - 24), 3 * 2 ** (power - 24))
        for delta in (-1, 0, 1)
        for sign in (-1, 1)
    ]
    # Exercise low-word sign changes at the ends of both int32 and int64.
    edges += [
        (high << 32) + low
        for high in (-(2**31), -2, -1, 0, 1, 2**31 - 1)
        for low in (0, 2**31 - 1, 2**31, 2**32 - 1)
    ]
    x = torch.tensor(edges, dtype=torch.int64)
    tlcn.install()
    compiled = torch.compile(
        model,
        fullgraph=True,
        dynamic=False,
        options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
    )
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        actual, (wrapper,) = run_and_get_code(compiled, x.npu())
        torch.testing.assert_close(
            tuple(t.cpu() for t in actual), model(x), rtol=0, atol=0
        )
    assert "T.SimtVF(" not in wrapper
    assert "torch.ops.aten." not in wrapper


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_nonfinite_float_to_int_matches_npu(target):
    def model(x):
        return x.int(), x.long()

    tlcn.install()
    x = torch.tensor(
        [
            torch.inf,
            -torch.inf,
            torch.nan,
            -(2**31),
            2**31,
            2**38,
            2**63,
            -(2**63),
            -(2**65),
            0.5,
            -1.5,
            1.5,
            -0.0,
            1e30,
        ],
        device="npu",
    )
    # Exercise saturation and truncation in both 32-value halves and the tail.
    fractions = torch.arange(55, device="npu") - 27.75
    x = torch.cat([x, fractions[:23], x, fractions[23:], x])
    compiled = torch.compile(
        model,
        fullgraph=True,
        dynamic=False,
        options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
    )
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        # Float-to-integer saturation and NaN handling are device dependent.
        expected = model(x)
        actual, (wrapper,) = run_and_get_code(compiled, x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert "T.SimtVF(" not in wrapper
    assert "torch.ops.aten." not in wrapper


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_bitwise_registers_and_predicate_masks(offline_codegen, dtype):
    def model(x, y):
        a, b = x > 0, y < 0
        return ~x, x & y, x | y, x ^ y, ~a, a & b, a | b, a ^ b

    x = torch.empty(77, dtype=dtype)
    (source,) = wrapper_kernels(offline_codegen(model, (x, x), "ascend")).values()
    for op in ("not", "and", "or", "xor"):
        assert f"T.simd.v{op}(" in source
        assert f"T.simd.p{op}(" in source
