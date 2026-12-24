"""Per-head normalization, half rotation and the native RoPE fallback."""

import pytest
import torch
from test_matmul_epilogue import offline_codegen as offline_codegen
from test_matmul_epilogue import wrapper_kernels
from torch._inductor import config
from torch._inductor.utils import run_and_get_code

import tilelang_compile_npu as tlcn
from tilelang_compile_npu.lowering import row_sum


def _normalize(x, weight, eps=1e-6):
    wide = x.float()
    scale = torch.rsqrt(wide.square().mean(-1, True) + eps)
    return (wide * scale).to(x.dtype) * weight


def _branch(x, weight, cos, sin):
    return torch.ops.npu.npu_rotary_mul.default(_normalize(x, weight), cos, sin)


def _inputs(shape, dtype, seed):
    batch, length, _, width = shape
    table = (batch, length, 1, width)
    gen = torch.Generator().manual_seed(seed)
    return tuple(
        torch.randn(size, generator=gen).to(dtype)
        for size in (shape, (width,), table, table)
    )


@pytest.fixture
def rope_codegen(offline_codegen, monkeypatch):
    # Match the Ascend 950 PR reduction partition without a local SoC file.
    monkeypatch.setattr(row_sum, "vector_ub_capacity", lambda _: 253952)
    return offline_codegen


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rmsnorm_rope_wrapper(rope_codegen, target, dtype):
    args = _inputs((1, 128, 16, 128), dtype, 42)
    with config.patch(emulate_precision_casts=dtype == torch.bfloat16):
        wrapper = rope_codegen(_branch, args, target)
    (source,) = wrapper_kernels(wrapper).values()
    assert wrapper.count("# TileLang compute: rmsnorm, rope") == 1
    assert "torch.ops.npu.npu_rotary_mul.default(" not in wrapper
    assert source.count("T.SimdVF()") == source.count("T.simd.vcadd(") == 1
    assert source.count("T.copy(") == 5
    assert 'precision="exact"' in source
    assert "vmula" not in source
    if dtype == torch.bfloat16:
        # Two halves, each rounded after normalization, weighting and RoPE.
        assert source.count("mask=mask, sat=False") == 6


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_projected_heads_without_attention(rope_codegen, target, dtype):
    def projected(x, projection, weight, cos, sin):
        heads = torch.mm(x.flatten(0, 1), projection).view(2, 16, 3, 64)
        normalized = _normalize(heads, weight, eps=1e-5)
        return torch.ops.npu.npu_rotary_mul.default(normalized, cos, sin)

    x = torch.randn(2, 16, 64, dtype=dtype)
    projection = torch.randn(64, 192, dtype=dtype)
    _, weight, cos, sin = _inputs((2, 16, 3, 64), dtype, 42)
    with config.patch(emulate_precision_casts=dtype == torch.bfloat16):
        wrapper = rope_codegen(projected, (x, projection, weight, cos, sin), target)
    assert wrapper.count("# TileLang compute: rmsnorm, rope") == 1
    assert "torch.ops.npu.npu_rotary_mul.default(" not in wrapper
    assert len(wrapper_kernels(wrapper)) == 2


@pytest.mark.parametrize(
    "case",
    [
        "interleaved",
        "partial",
        "table_axis",
        "other_consumer",
        "fp16",
        "no_barrier",
        "strided_table",
        "width",
        "different_input",
        "alpha",
        "offset",
        "custom_rotation",
        "bad_weight",
        "missing_capacity",
        "projection",
    ],
)
def test_keep_native_rotary(rope_codegen, case, monkeypatch):
    dtype = {"fp16": torch.float16, "no_barrier": torch.bfloat16}.get(
        case, torch.float32
    )
    width = 96 if case == "width" else 128
    x, weight, cos, sin = _inputs((1, 13, 4, width), dtype, 1)
    if case == "missing_capacity":
        monkeypatch.setattr(row_sum, "vector_ub_capacity", lambda _: None)
    if case == "offset":
        cos = torch.randn(1, 14, 1, width)
    if case == "projection":
        weight = torch.randn(width, width)
    if case == "bad_weight":
        weight = torch.randn(4, width)
    if case == "partial":
        cos = cos[..., :64].contiguous()
        sin = sin[..., :64].contiguous()
    if case == "table_axis":
        cos, sin = (torch.randn(1, 1, 4, width) for _ in range(2))
    if case == "strided_table":
        cos = torch.randn(1, width, 1, 13).transpose(1, 3)

    def fn(x, weight, cos, sin):
        z = _normalize(x, weight[0] if case == "projection" else weight)
        if case == "offset":
            cos = cos[:, 1:]
        if case == "projection":
            z = torch.mm(z.flatten(0, 2), weight).view_as(x)
        if case == "custom_rotation":
            return torch.ops.npu.npu_rotary_mul.default(z, cos, sin, "half", x)
        if case == "different_input":
            z = x * torch.rsqrt((x + 1).square().mean(-1, True) + 1e-6) * weight
        if case == "alpha":
            z = (
                x
                * torch.rsqrt(torch.add(x.square().mean(-1, True), 1e-6, alpha=2))
                * weight
            )
        mode = "interleave" if case == "interleaved" else "half"
        result = torch.ops.npu.npu_rotary_mul.default(z, cos, sin, mode)
        return (result, z) if case == "other_consumer" else result

    with config.patch(emulate_precision_casts=case != "no_barrier"):
        wrapper = rope_codegen(fn, (x, weight, cos, sin), "ascend")
    assert "# TileLang compute: rmsnorm, rope" not in wrapper
    assert wrapper.count("torch.ops.npu.npu_rotary_mul.default(") == 1


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "shape", [(1, 128, 16, 128), (1, 128, 8, 128), (2, 37, 3, 64), (1, 241, 17, 128)]
)
def test_rmsnorm_rope_device(target, dtype, shape):
    tlcn.install()
    compiled = torch.compile(
        _branch,
        fullgraph=True,
        dynamic=False,
        options={
            "npu_backend": "tilelang",
            "tilelang_options": {"target": target},
            "emulate_precision_casts": dtype == torch.bfloat16,
        },
    )
    tol = 0 if dtype == torch.bfloat16 else 1e-5
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        for seed in (12, 34):
            args = _inputs(shape, dtype, seed)
            if seed == 12:
                # With cos=0 and sin=1 the output exposes both signs directly.
                args[2].zero_()
                args[3].fill_(1)
            inputs = tuple(t.npu() for t in args)
            expected = _branch(*inputs)
            if seed == 12:
                actual, (wrapper,) = run_and_get_code(compiled, *inputs)
                assert wrapper.count("# TileLang compute: rmsnorm, rope") == 1
                assert len(wrapper_kernels(wrapper)) == 1
                first, second = _normalize(*inputs[:2]).chunk(2, -1)
                torch.testing.assert_close(
                    expected, torch.cat((-second, first), -1), rtol=0, atol=0
                )
            else:
                with torch.compiler.set_stance("fail_on_recompile"):
                    actual = compiled(*inputs)
            torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
