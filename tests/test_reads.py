"""Checked dense reads, their native boundaries and runtime index values."""

import ast
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from test_codegen import CpuTileLang
from test_matmul_epilogue import offline_codegen as offline_codegen
from test_matmul_epilogue import wrapper_kernels
from torch._inductor import config, lowering
from torch._inductor.utils import run_and_get_code

import tilelang_compile_npu as tlcn
from tilelang_compile_npu.codegen.reads import read_source
from tilelang_compile_npu.lowering.reads import register_read_lowerings


def test_read_dispatch_preserves_upstream_cpu(monkeypatch):
    from torch_npu._inductor.lowering_patch import capture_lowering_baseline

    aten = torch.ops.aten
    baseline = capture_lowering_baseline()
    monkeypatch.setattr(lowering, "lowerings", lowering.lowerings.copy())
    for op in (aten.gather.default, aten.constant_pad_nd.default):
        monkeypatch.setitem(baseline.lowerings_copy, op, lambda *args: args)
    register_read_lowerings()
    cpu = SimpleNamespace(get_device=lambda: torch.device("cpu"))
    assert lowering.lowerings[aten.gather.default](cpu, 1, cpu) == (cpu, 1, cpu)
    assert lowering.lowerings[aten.constant_pad_nd.default](cpu, [2, 1]) == (
        cpu,
        [2, 1],
    )


@pytest.mark.parametrize("invalid", [-1, 3, 2**32, -(2**32)])
def test_bad_index_never_loads_data_before_the_device_assert(invalid):
    # Replay the exact emitted control flow without invalidating the NPU stream.
    source = read_source((3,), (3,), "float32", 1, axis=0, index_dtype="int64")
    tree = ast.parse(source)
    tree.body.pop(0)
    runtime = CpuTileLang()
    runtime.SimtVF = lambda **kwargs: nullcontext()
    runtime.Parallel = range
    runtime.Cast = lambda dtype, value: int(value) % (2**32)

    def check(valid, no_stack_info):
        if not valid:
            raise IndexError("gather out of bounds")

    runtime.device_assert = check
    namespace = {"T": runtime}
    exec(compile(tree, "<checked gather>", "exec"), namespace)
    result = torch.full((3,), -1.0)
    with pytest.raises(IndexError, match="gather out of bounds"):
        namespace["main"](torch.arange(1, 4), torch.tensor([2, invalid, 0]), result)
    assert result.tolist() == [3.0, 0.0, 1.0]


def _gather(x, index):
    return torch.gather(x, -2, index)


def _pad(x):
    return torch.nn.functional.pad(x, (2, 1, 1, -2), value=-1.25)


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("itype", [torch.int32, torch.int64])
def test_gather_guards_before_narrowing(offline_codegen, target, itype):
    args = (torch.empty(7, 13, 5), torch.empty(6, 127, 4, dtype=itype))
    wrapper = offline_codegen(_gather, args, target)
    (source,) = wrapper_kernels(wrapper).values()
    assert "# TileLang compute: gather" in wrapper
    assert "if lane < 3048:" in source
    assert source.index("if 0 <= idx and idx < 13:") < source.index(
        'T.Cast("int32", idx)'
    )
    assert "T.device_assert(0 <= idx and idx < 13," in source


def test_pad_checks_the_padded_axes_and_skips_cropped_edges(offline_codegen):
    wrapper = offline_codegen(_pad, (torch.empty(2, 5, 7),), "ascend")
    (source,) = wrapper_kernels(wrapper).values()
    assert "# TileLang compute: constant_pad_nd" in wrapper
    assert "if d1 >= 1 and d2 >= 2 and d2 < 9:" in source
    assert "X[d0, d1 - (1), d2 - (2)]" in source
    assert 'T.Cast("float32", -1.25)' in source


@pytest.mark.parametrize(
    "fn,args,name",
    [
        (
            _gather,
            (torch.empty(5, 7).t(), torch.empty(3, 2, dtype=torch.int64)),
            "gather",
        ),
        (
            _gather,
            (torch.empty(5, 7), torch.empty(2, 3, dtype=torch.int64).t()),
            "gather",
        ),
        (
            _gather,
            (
                torch.empty(5, 7, dtype=torch.int32),
                torch.empty(2, 3, dtype=torch.int64),
            ),
            "gather",
        ),
        (_pad, (torch.empty(5, 7).t(),), "constant_pad_nd"),
        (_pad, (torch.empty(5, 7, dtype=torch.int64),), "constant_pad_nd"),
        (
            lambda x: torch.nn.functional.pad(x, (1, 2), value=-torch.inf),
            (torch.empty(2, 7),),
            "constant_pad_nd",
        ),
    ],
)
def test_unsupported_read_is_native(offline_codegen, fn, args, name):
    wrapper = offline_codegen(fn, args, "ascend")
    assert f"torch.ops.aten.{name}.default(" in wrapper
    assert not wrapper_kernels(wrapper)


def _compile(fn, target):
    tlcn.install()
    return torch.compile(
        fn,
        fullgraph=True,
        dynamic=False,
        options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
    )


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    "shape,output,dim,dtype,itype",
    [
        ((37,), (137,), 0, torch.float32, torch.int64),
        ((7, 13, 5), (6, 19, 4), -2, torch.float16, torch.int32),
        ((129, 65), (128, 71), 1, torch.bfloat16, torch.int64),
    ],
)
def test_gather_runtime_indices(target, shape, output, dim, dtype, itype):
    def model(x, index):
        return torch.gather(x, dim, index)

    x = torch.randn(shape, dtype=dtype, device="npu")
    ids = torch.randint(shape[dim], output, dtype=itype)
    ids.flatten()[:3] = torch.tensor([0, shape[dim] - 1, 0], dtype=itype)
    ids = ids.npu()
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        compiled = _compile(model, target)
        actual, (wrapper,) = run_and_get_code(compiled, x, ids)
        assert "# TileLang compute: gather" in wrapper
        torch.testing.assert_close(actual, model(x, ids), atol=0, rtol=0)
        with torch.compiler.set_stance("fail_on_recompile"):
            ids.copy_(ids.roll(1))
            torch.testing.assert_close(compiled(x, ids), model(x, ids), atol=0, rtol=0)


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_pad_and_crop_with_pointwise_producer(target, dtype):
    def model(x):
        return _pad(x.relu()) + 0.5

    x = torch.randn(3, 7, 9, dtype=dtype, device="npu")
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        actual, (wrapper,) = run_and_get_code(_compile(model, target), x)
        assert "# TileLang compute: constant_pad_nd" in wrapper
        torch.testing.assert_close(actual, model(x), atol=0, rtol=0)


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_generated_indices_feed_checked_reads_and_gelu(target):
    def model(x, bits):
        columns = torch.arange(bits.shape[1], dtype=bits.dtype, device=bits.device)
        ids = (bits ^ columns) & 63
        values = torch.gather(x, 1, ids)
        padded = torch.nn.functional.pad(values, (1, 2), value=-0.25)
        return torch.nn.functional.gelu(padded)

    x = torch.randn(9, 67, device="npu")
    bits = torch.randint(-100, 100, (9, 131), dtype=torch.int64, device="npu")
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        compiled = _compile(model, target)
        actual, (wrapper,) = run_and_get_code(compiled, x, bits)
        assert "# TileLang compute: gather" in wrapper
        assert "# TileLang compute: constant_pad_nd" in wrapper
        assert "T.simd.vsel(" in wrapper
        assert "torch.ops.aten." not in wrapper
        torch.testing.assert_close(actual, model(x, bits), rtol=1e-6, atol=1e-6)
        with torch.compiler.set_stance("fail_on_recompile"):
            bits.copy_(bits.roll(1, 1))
            torch.testing.assert_close(
                compiled(x, bits), model(x, bits), rtol=1e-6, atol=1e-6
            )
