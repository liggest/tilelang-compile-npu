"""Exercise integer SIMT source generation, wrapping arithmetic and range indices."""

from types import SimpleNamespace

import pytest
import torch
from test_matmul_epilogue import offline_codegen as offline_codegen
from test_matmul_epilogue import wrapper_kernels
from torch._inductor import config
from torch._inductor.utils import run_and_get_code
from torch._inductor.virtualized import V

import tilelang_compile_npu as tlcn
from tilelang_compile_npu.codegen.integer import IntegerKernel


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
    assert source.count("with T.SimtVF(") == 1
    assert "if lane < 7611:" in source
    assert "for tile in T.serial(2)" in source
    assert 'T.Cast("uint' in source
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
    assert "if lane < 333:" in source
    assert " * -3" in source
    if dtype == torch.int64:
        assert 'T.Cast("int64", lane)' in source
        assert str(2**35) in source


def test_index_extent_and_dtype_guard():
    from torch._inductor.sizevars import SizeVarAllocator

    kernel = IntegerKernel(None, max_blocks=1)
    kernel.numel = 3
    with V.set_graph_handler(SimpleNamespace(sizevars=SizeVarAllocator())):
        with pytest.raises(NotImplementedError, match="out of range"):
            kernel.index_expr(kernel.index + 2**31 - 2, torch.int32)
        with pytest.raises(NotImplementedError, match="affine axis"):
            kernel.index_expr(kernel.index**2, torch.int64)
        with pytest.raises(NotImplementedError, match="int32 or int64"):
            kernel.index_expr(kernel.index, torch.float32)
        assert kernel.index_expr(42, torch.int64).literal == 42


@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_integer_rejects_stride_and_float_conversion(offline_codegen, target):
    x = torch.empty(11, 13, dtype=torch.int32)
    with pytest.raises(NotImplementedError, match="contiguous"):
        offline_codegen(lambda a: a + 3, (x.t(),), target)
    with pytest.raises(NotImplementedError, match="unsupported dtype"):
        offline_codegen(lambda a: a.long(), (x.float(),), target)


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
    assert "T.SimtVF(" in wrapper
    assert "torch.ops.aten." not in wrapper
