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


@pytest.mark.parametrize(
    "size,invalid", [(1, 1), (3, -1), (3, 3), (3, 2**32), (3, -(2**32))]
)
def test_bad_index_never_loads_data_before_the_device_assert(
    offline_codegen, size, invalid
):
    # Replay the exact emitted control flow without invalidating the NPU stream.
    wrapper = offline_codegen(
        lambda x, i: torch.gather(x, 0, i),
        (torch.empty(size), torch.empty(3, dtype=torch.int64)),
        "ascend",
    )
    (source,) = wrapper_kernels(wrapper).values()
    tree = ast.parse(source)
    tree.body.pop(0)
    runtime = CpuTileLang()
    runtime.SimtVF = lambda **kwargs: nullcontext()
    runtime.Parallel = range
    runtime.alloc_shared = lambda shape, dtype: torch.empty(
        shape, dtype=getattr(torch, dtype)
    )
    runtime.atomic_max = lambda dst, val: dst.fill_(max(dst, val))

    def cast(dtype, value):
        if dtype == "int32":
            assert 0 <= value < size
        return int(value)

    runtime.Cast = cast

    def check(valid, no_stack_info):
        if not valid:
            raise IndexError("gather out of bounds")

    runtime.device_assert = check
    namespace = {"T": runtime}
    exec(compile(tree, "<checked gather>", "exec"), namespace)
    with pytest.raises(IndexError, match="gather out of bounds"):
        namespace["main"](
            torch.tensor([size - 1, invalid, 0]),
            torch.arange(size, dtype=torch.float32),
            torch.empty(3),
        )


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
    assert "if local < valid:" in source
    assert source.index("if 0 <= raw_coord0 and raw_coord0 < 13:") < source.index(
        'T.Cast("int32", raw_coord0)'
    )
    assert "T.atomic_max(" in source
    assert "T.device_assert(" in source
    assert "T.serial(valid)" not in source


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    "fn",
    [
        lambda x, i: torch.gather(x, -2, i).relu(),
        lambda x, i: torch.gather(x, -2, i) + 1,
    ],
)
def test_gather_feeds_simd_in_one_kernel(offline_codegen, target, fn):
    args = (torch.empty(7, 13, 5), torch.empty(6, 127, 4, dtype=torch.int64))
    wrapper = offline_codegen(fn, args, target)
    (source,) = wrapper_kernels(wrapper).values()
    assert "torch.ops.aten." not in wrapper
    assert source.count("T.SimtVF(") == source.count("T.SimdVF(") == 1
    assert source.index("T.SimtVF(") < source.index("T.SimdVF(")
    assert "T.simd.vrelu(" in source or "T.simd.vadds(" in source
    assert source.count("T.copy(") == 1


def test_pad_checks_the_padded_axes_and_skips_cropped_edges(offline_codegen):
    wrapper = offline_codegen(_pad, (torch.empty(2, 5, 7),), "ascend")
    (source,) = wrapper_kernels(wrapper).values()
    assert "T.SimdVF(" in source and "T.SimtVF(" not in source
    assert "T.simd.vsel(" in source
    assert "T.copy(" in source and "T.min(valid," in source
    assert "-1.25" in source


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
        ((1,), (137,), 0, torch.float32, torch.int64),
        ((37,), (137,), 0, torch.float32, torch.int64),
        ((7, 13, 5), (6, 19, 4), -2, torch.float16, torch.int32),
        ((129, 65), (128, 71), 1, torch.bfloat16, torch.int64),
        ((128, 700), (128, 987), 1, torch.float32, torch.int64),
    ],
)
def test_gather_runtime_indices(target, shape, output, dim, dtype, itype):
    def model(x, index):
        return torch.gather(x, dim, index).relu()

    x = torch.randn(shape, dtype=dtype, device="npu")
    ids = torch.randint(shape[dim], output, dtype=itype)
    ids.flatten()[:3] = torch.tensor([0, shape[dim] - 1, 0], dtype=itype)
    ids = ids.npu()
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        compiled = _compile(model, target)
        actual, (wrapper,) = run_and_get_code(compiled, x, ids)
        (source,) = wrapper_kernels(wrapper).values()
        assert "T.device_assert(" in source and "T.simd.vrelu(" in source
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
        (src,) = wrapper_kernels(wrapper).values()
        assert (
            "T.simd.vrelu(" in src and "T.simd.vadd" in src and "T.SimtVF(" not in src
        )
        torch.testing.assert_close(actual, model(x), atol=0, rtol=0)


def _generated_gather(x, bits):
    columns = torch.arange(bits.shape[1], dtype=bits.dtype, device=bits.device)
    ids = (bits ^ columns) & 63
    values = torch.gather(x, 1, ids)
    padded = torch.nn.functional.pad(values, (1, 2), value=-0.25)
    return torch.nn.functional.gelu(padded)


@pytest.mark.parametrize("itype", [torch.int32, torch.int64])
def test_masked_gather_stages_the_index_once(offline_codegen, itype):
    args = (torch.empty(9, 67), torch.empty(9, 131, dtype=itype))
    wrapper = offline_codegen(_generated_gather, args, "ascend")
    (source,) = wrapper_kernels(wrapper).values()
    before, after = source.split("with T.SimtVF(")
    read, result = after.split("with T.SimdVF(")
    assert source.count("T.simd.vci(") == 1
    assert "T.simd.vxor(" in before and "T.simd.vxor(" not in after
    assert "if local < valid and " in read and "[local] != 0:" in read
    assert read.index("[local] != 0:") < read.index("raw_coord0 = ")
    assert read.count("T.device_assert(") == 1
    assert "T.simd.vsel(" in result
    assert "T.simd.vmadd(" not in before and result.count("T.simd.vmadd(") == 14
    assert "torch.ops.aten." not in wrapper


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_fma_before_and_after_gather(target):
    def model(x, data):
        ids = (x.erf() > 0).long()
        return torch.gather(data, 1, ids).erf() + x

    x = torch.linspace(-2, 2, 9 * 131, device="npu").reshape(9, 131)
    data = torch.randn(9, 67, device="npu")
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        compiled = _compile(model, target)
        actual, (wrapper,) = run_and_get_code(compiled, x, data)
        (source,) = wrapper_kernels(wrapper).values()
        before, after = source.split("with T.SimtVF(")
        assert before.count("T.simd.vmadd(") == after.count("T.simd.vmadd(") == 14
        torch.testing.assert_close(actual, model(x, data), rtol=1e-6, atol=1e-6)
        with torch.compiler.set_stance("fail_on_recompile"):
            x.neg_()
            torch.testing.assert_close(
                compiled(x, data), model(x, data), rtol=1e-6, atol=1e-6
            )


def test_cropped_gather_still_checks_all_input_indices(offline_codegen):
    def crop(x, ids):
        return torch.nn.functional.pad(torch.gather(x, 1, ids), (-1, 1))

    args = (torch.empty(2, 8), torch.empty(2, 7, dtype=torch.int64))
    read, pad = wrapper_kernels(offline_codegen(crop, args, "ascend")).values()
    assert "T.device_assert(" in read and "if local < valid:" in read
    assert "T.SimtVF(" not in pad


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_generated_indices_feed_checked_reads_and_gelu(target):
    model = _generated_gather
    x = torch.randn(9, 67, device="npu")
    bits = torch.randint(-100, 100, (9, 131), dtype=torch.int64, device="npu")
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        compiled = _compile(model, target)
        actual, (wrapper,) = run_and_get_code(compiled, x, bits)
        (source,) = wrapper_kernels(wrapper).values()
        assert source.count("T.SimdVF(") == 2
        assert source.count("T.SimtVF(") == 1
        assert (
            source.index("T.SimdVF(")
            < source.index("T.SimtVF(")
            < source.rindex("T.SimdVF(")
        )
        assert "T.device_assert(" in wrapper
        assert "T.simd.vsel(" in wrapper
        assert "torch.ops.aten." not in wrapper
        torch.testing.assert_close(actual, model(x, bits), rtol=1e-6, atol=1e-6)
        with torch.compiler.set_stance("fail_on_recompile"):
            bits.copy_(bits.roll(1, 1))
            torch.testing.assert_close(
                compiled(x, bits), model(x, bits), rtol=1e-6, atol=1e-6
            )


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("padding", [(0, 3), (2, 1)])
def test_pad_broadcast_inputs_and_consumer(target, padding):
    def model(x, bias, after):
        return torch.nn.functional.pad(x + bias, padding, value=-0.25) + after

    # The source allocation and broadcast bias hit column zero at different
    # rows. A split tile must also shift the post-pad bias by the same amount.
    args = tuple(torch.randn(shape, device="npu") for shape in ((5, 67), (67,), (70,)))
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        actual, (wrapper,) = run_and_get_code(_compile(model, target), *args)
        (source,) = wrapper_kernels(wrapper).values()
        assert "T.SimdVF(" in source and "T.SimtVF(" not in source
        torch.testing.assert_close(actual, model(*args), atol=0, rtol=0)


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_masked_low_precision_tile_can_skip_or_clip_dma(target):
    def model(x, after):
        return torch.nn.functional.pad(x, (3, 5), value=-0.25) + after

    # The output width is aligned, but the first row has a split before
    # source index zero and the last row runs past the source allocation.
    x = torch.randn(129, 1016, dtype=torch.bfloat16, device="npu")
    after = torch.randn(129, 1024, dtype=torch.bfloat16, device="npu")
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        actual, (wrapper,) = run_and_get_code(_compile(model, target), x, after)
        (source,) = wrapper_kernels(wrapper).values()
        assert "T.fill(" not in source
        assert source.count("T.simd.update_mask(128, 16)") == 1
        assert " < 0 or " in source and f" > {x.numel()} - valid:" in source
        assert "if 0 <=" in source and "T.min(valid," in source
        torch.testing.assert_close(actual, model(x, after), rtol=0, atol=0)


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_masked_raw_indices_and_pipelined_tiles(target):
    def model(x, ids):
        return torch.nn.functional.pad(torch.gather(x, -1, ids), (3, 5), value=-1.25)

    x = torch.randn(129, 67, device="npu")
    ids = torch.randint(67, (129, 1016), dtype=torch.int32, device="npu")
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        actual, (wrapper,) = run_and_get_code(_compile(model, target), x, ids)
        (source,) = wrapper_kernels(wrapper).values()
        assert "T.Pipelined(" in source
        assert source.count("T.SimtVF(") == 1
        torch.testing.assert_close(actual, model(x, ids), rtol=0, atol=0)


def test_gather_using_gathered_indices_keeps_two_read_phases(offline_codegen):
    def model(x, table, ids):
        indices = torch.gather(table, 1, ids).long()
        return torch.gather(x, 1, indices)

    args = (torch.empty(3, 8), torch.empty(3, 7), torch.empty(3, 6, dtype=torch.int64))
    kernels = wrapper_kernels(offline_codegen(model, args, "ascend"))
    assert len(kernels) == 2
    assert all(src.count("T.SimtVF(") == 1 for src in kernels.values())
