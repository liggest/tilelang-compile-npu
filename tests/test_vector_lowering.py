"""Check that native Vector boundaries preserve CPU and other dtype lowerings."""

from types import SimpleNamespace

import pytest
import sympy
import torch
from torch._inductor import config, ir, lowering
from torch._inductor.utils import run_and_get_code

import tilelang_compile_npu as tlcn
from tilelang_compile_npu.lowering.vector import register_vector_lowerings


def test_vector_dispatch_preserves_other_lowerings(monkeypatch):
    from torch_npu._inductor.lowering_patch import capture_lowering_baseline

    convert = torch.ops.prims.convert_element_type.default
    aten = torch.ops.aten
    unary_ops = (aten.log2.default, aten.ceil.default, aten.exp2.default)
    sqrt_ops = (aten.sqrt.default, torch.ops.prims.sqrt.default)
    baseline = capture_lowering_baseline()
    active = lowering.lowerings.copy()
    monkeypatch.setattr(lowering, "lowerings", active)

    def upstream(*args):
        return "upstream"

    def fallback(op, add_to_fallback_set):
        assert not add_to_fallback_set
        return lambda *args, **kwargs: op

    for op in (convert, *unary_ops, *sqrt_ops):
        monkeypatch.setitem(baseline.lowerings_copy, op, upstream)
        monkeypatch.setitem(active, op, upstream)
    monkeypatch.setattr(lowering, "fallback_handler", fallback)
    register_vector_lowerings()

    def tensor(dtype, device="npu", data=None):
        return SimpleNamespace(
            get_dtype=lambda: dtype, get_device=lambda: torch.device(device), data=data
        )

    fp8, fp32 = torch.float8_e4m3fn, torch.float32
    assert active[convert](tensor(fp8), fp32) == aten._to_copy.default
    assert active[convert](tensor(fp32), fp8) == aten._to_copy.default
    assert active[convert](tensor(fp8, "cpu"), fp32) == "upstream"
    assert active[convert](tensor(torch.uint8), fp32) == "upstream"
    assert active[convert](tensor(torch.float8_e8m0fnu), fp32) == "upstream"
    e8m0 = tensor(torch.float8_e8m0fnu)
    raw_bytes = tensor(
        torch.uint8, data=ir.DtypeView(data=e8m0, target_dtype=torch.uint8)
    )
    assert active[convert](raw_bytes, fp32) == aten._to_copy.default
    for op in unary_ops:
        assert active[op](tensor(fp32)) == op
        assert active[op](tensor(torch.bfloat16)) == "upstream"
        assert active[op](tensor(fp32, "cpu")) == "upstream"
    for op in sqrt_ops:
        assert active[op](tensor(fp32)) == "upstream"
        assert active[op](tensor(torch.bfloat16, "cpu")) == "upstream"


def test_short_row_unrolling_is_disabled_only_in_npu_lowerings(monkeypatch):
    from torch_npu._inductor.lowering_patch import capture_lowering_baseline

    baseline = capture_lowering_baseline()
    active = lowering.lowerings.copy()
    monkeypatch.setattr(lowering, "lowerings", active)
    aten = torch.ops.aten
    ops = (aten.amin.default, aten.amax.default, aten.sum.dim_IntList, aten.mean.dim)

    def upstream(x, *args, **kwargs):
        return config.unroll_reductions_threshold

    for op in ops:
        monkeypatch.setitem(baseline.lowerings_copy, op, upstream)
        active[op] = upstream
    register_vector_lowerings()
    with config.patch(unroll_reductions_threshold=8):
        for op in ops:
            assert (
                active[op](SimpleNamespace(get_device=lambda: torch.device("npu"))) == 0
            )
            assert (
                active[op](SimpleNamespace(get_device=lambda: torch.device("cpu"))) == 8
            )
            assert config.unroll_reductions_threshold == 8


def test_two_pass_variance_is_scoped_to_supported_npu_rows(monkeypatch):
    from torch_npu._inductor.lowering_patch import capture_lowering_baseline

    baseline = capture_lowering_baseline()
    active = lowering.lowerings.copy()
    monkeypatch.setattr(lowering, "lowerings", active)
    ops = (torch.ops.aten.var_mean.correction, torch.ops.aten.var.correction)

    def upstream(x, dim, *, correction=None, keepdim=False):
        return "upstream", dim, correction, keepdim

    for op in ops:
        monkeypatch.setitem(baseline.lowerings_copy, op, upstream)
        active[op] = upstream
    register_vector_lowerings()

    def tensor(device="npu", width=768, dtype=torch.float32):
        return SimpleNamespace(
            get_device=lambda: torch.device(device),
            get_size=lambda: [7, width],
            get_dtype=lambda: dtype,
        )

    for op in ops:
        for x, dim, correction in (
            (tensor("cpu"), [-1], 0),
            (tensor(), [0], 0),
            (tensor(), [0, 1], 0),
            (tensor(), None, 1),
            (tensor(), [-1], 2),
            (tensor(width=1), [-1], 1),
            (tensor(width=4097), [-1], 0),
            (tensor(dtype=torch.float64), [-1], 0),
        ):
            assert active[op](x, dim, correction=correction, keepdim=True) == (
                "upstream",
                dim,
                correction,
                True,
            )


def test_layer_norm_precision_policy_survives_backend_switches(monkeypatch):
    from torch._inductor import decomposition

    from tilelang_compile_npu.lowering.layer_norm import register_layer_norm_precision

    def upstream(*args):
        return "upstream"

    op = torch.ops.aten.native_layer_norm.default
    monkeypatch.setattr(decomposition, "_native_layer_norm", upstream)
    monkeypatch.setattr(decomposition, "decompositions", {op: upstream})
    monkeypatch.setattr(lowering, "lowerings", lowering.lowerings.copy())
    register_layer_norm_precision()
    registered = decomposition.decompositions[op]
    register_layer_norm_precision()
    assert decomposition.decompositions[op] is registered

    def call(device, dtype):
        x = SimpleNamespace(device=torch.device(device), dtype=dtype)
        return registered(x, [768], None, None, 1e-5)

    monkeypatch.setenv("TORCHINDUCTOR_NPU_BACKEND", "tilelang")
    with config.patch(emulate_precision_casts=False):
        assert call("npu", torch.float16) == "upstream"
    with config.patch(emulate_precision_casts=True):
        assert call("npu", torch.float16) is NotImplemented
        assert call("npu", torch.bfloat16) is NotImplemented
        assert call("npu", torch.float32) == "upstream"
        assert call("cpu", torch.float16) == "upstream"
        monkeypatch.setenv("TORCHINDUCTOR_NPU_BACKEND", "default")
        assert call("npu", torch.float16) == "upstream"


@pytest.mark.parametrize(
    "op", [torch.ops.aten.mean.dim, torch.ops.aten.sum.dim_IntList]
)
def test_row_sum_precision_policy_only_affects_last_axis_npu_rows(monkeypatch, op):
    from torch_npu._inductor.lowering_patch import capture_lowering_baseline

    baseline = capture_lowering_baseline()
    active = lowering.lowerings.copy()
    monkeypatch.setattr(lowering, "lowerings", active)

    def upstream(*args, **kwargs):
        return "upstream"

    def fallback(target, add_to_fallback_set):
        assert not add_to_fallback_set
        return lambda *args, **kwargs: target

    monkeypatch.setitem(baseline.lowerings_copy, op, upstream)
    active[op] = upstream
    monkeypatch.setattr(lowering, "fallback_handler", fallback)
    monkeypatch.setattr(
        lowering, "sum_", lambda x, dim, keepdim, *, dtype: (dim, keepdim, dtype)
    )
    monkeypatch.setattr(lowering, "mul", lambda total, scale: (total, scale))
    monkeypatch.setattr(lowering, "to_dtype", lambda x, dtype: x)
    register_vector_lowerings()

    def tensor(width, device="npu", dtype=torch.float32):
        return SimpleNamespace(
            get_device=lambda: torch.device(device),
            get_size=lambda: [8, width],
            get_dtype=lambda: dtype,
        )

    with config.patch(emulate_precision_casts=True):
        for width in (0, 1, sympy.Symbol("width")):
            assert active[op](tensor(width), [-1]) == "upstream"
        for width in (2, 7, 8, 25, 64):
            expected = (([-1], False, torch.float32), 1.0 / width)
            if op == torch.ops.aten.sum.dim_IntList:
                expected = "upstream"
            assert active[op](tensor(width), [-1]) == expected
        # Without real IR and layout metadata, strict lowering defers to NPU.
        for width in (
            9,
            16,
            24,
            65,
            96,
            127,
            128,
            129,
            256,
            sympy.Integer(257),
            768,
            1024,
            4096,
        ):
            assert active[op](tensor(width), [-1]) is op
            assert active[op](tensor(width), dim=[1], keepdim=True) is op
        if op == torch.ops.aten.mean.dim:
            assert active[op](tensor(96, dtype=torch.bfloat16), [-1]) == (
                ([-1], False, torch.float32),
                1.0 / 96,
            )
            assert active[op](tensor(768, dtype=torch.bfloat16), [-1]) is op
        else:
            assert active[op](tensor(768, dtype=torch.bfloat16), [-1]) == "upstream"
        assert active[op](tensor(96, dtype=torch.float64), [-1]) == "upstream"
        assert active[op](tensor(768), [0]) == "upstream"
        assert active[op](tensor(768), [0, 1]) == "upstream"
        assert active[op](tensor(768, "cpu"), [-1]) == "upstream"
    with config.patch(emulate_precision_casts=False):
        for width in (16, 768, 1024, 4096):
            expected = (([1], True, torch.float32), 1.0 / width)
            if op == torch.ops.aten.sum.dim_IntList:
                expected = "upstream"
            assert active[op](tensor(width), dim=[1], keepdim=True) == expected


def _compile_strict(fn, target):
    tlcn.install()
    return torch.compile(
        fn,
        backend="inductor",
        dynamic=False,
        fullgraph=True,
        options={
            "npu_backend": "tilelang",
            "tilelang_options": {"target": target},
            "emulate_precision_casts": True,
        },
    )


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    "rows,width",
    [
        (37, 7),
        (37, 9),
        (37, 16),
        (37, 21),
        (37, 24),
        (37, 25),
        (128, 96),
        (128, 127),
        (6721, 127),  # a two-vector row may still span multiple parts
        (6721, 122),
        (37, 129),
        (37, 768),
        (128, 1024),
        (144, 1024),
        (256, 1024),
        (281, 409),
        (128, 4096),
        (512, 4096),
        (8, 2048),  # two local 16-vector blocks
        (7, 2041),  # 8-element padding changes the tree
        (1, 3073),  # non-power-of-two tail before local folding
        (8, 4096),
        (512, 1000),  # a final unpaired slice
        (979, 1326),  # partial final core with a different pre-merge
        (944, 2097),  # one group of four slices
        (7097, 3599),  # 65 slices, 64 local sums
    ],
)
def test_strict_row_sums_match_eager(target, rows, width, tmp_path, monkeypatch):
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))

    def reductions(x):
        return x.sum(-1), x.square().mean(-1, keepdim=True)

    x = torch.randn(rows, width, generator=torch.Generator().manual_seed(42)).npu()
    with config.patch(force_disable_caches=True), torch.inference_mode():
        compiled = _compile_strict(reductions, target)
        actual, (wrapper,) = run_and_get_code(compiled, x)
        torch.testing.assert_close(actual, reductions(x), rtol=0, atol=0)
    assert "torch.ops.aten.mean." not in wrapper
    assert "torch.ops.aten.sum." not in wrapper
    assert "T.simd.vcadd(" in wrapper
    assert "T.simd.vmuls(" in wrapper
    assert "T.simd.vdiv(" not in wrapper
    if width <= 64 or width > 128:
        assert ("tree_data" in wrapper) == (9 <= width <= 24 or width > 128)


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_fused_means_and_sum_share_scratch(target):
    from test_row_fusion import single_kernel_source

    def mixed(x):
        return x.mean(-1), x.square().mean(-1), x.sum(-1)

    x = torch.randn(4, 32, 1024, generator=torch.Generator().manual_seed(11)).npu()
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        actual, (wrapper,) = run_and_get_code(_compile_strict(mixed, target), x)
        torch.testing.assert_close(actual, mixed(x), rtol=0, atol=0)
    source = single_kernel_source(wrapper)
    assert source.count("tree_data = T.alloc_shared") == 1
    assert source.count("T.simd.vsts(tree_data[offset]") == 3
    assert "accumulator = identity" not in source


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_sum_rounding_before_bf16_cast(target):
    def fn(x):
        return x.sum(-1).bfloat16()

    # A serial FP32 accumulation changes the rounded BF16 result in row 93.
    x = torch.randn(281, 409, generator=torch.Generator().manual_seed(782)).npu()
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        actual, (wrapper,) = run_and_get_code(_compile_strict(fn, target), x)
        torch.testing.assert_close(actual, fn(x), rtol=0, atol=0)
    assert "tree_data" in wrapper


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_vector_all_axis_reductions_use_the_row_tree(target):
    def fn(x):
        return x.sum(), x.mean(), x.sum(dim=[]), x.mean(-1, keepdim=True)

    x = torch.randn(1024, generator=torch.Generator().manual_seed(782)).npu()
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        actual, (wrapper,) = run_and_get_code(_compile_strict(fn, target), x)
        torch.testing.assert_close(actual, fn(x), rtol=0, atol=0)
    assert "tree_data" in wrapper
    assert "accumulator = identity" not in wrapper
    assert "torch.ops.aten." not in wrapper


@pytest.mark.npu
def test_decomposed_softmax_keeps_its_own_reduction():
    def fn(x):
        return x.softmax(-1)

    x = torch.randn(128, 1024, generator=torch.Generator().manual_seed(782)).npu()
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        actual, (wrapper,) = run_and_get_code(_compile_strict(fn, "ascend"), x)
        torch.testing.assert_close(actual, fn(x))
    assert "T.simd.vcadd(" in wrapper
    assert "tree_data" not in wrapper


@pytest.mark.npu
@pytest.mark.parametrize("width", [1024, 8192])
def test_strict_unsupported_layout_or_width_uses_native_sum_and_mean(width):
    def fn(x):
        return x.sum(-1), x.mean(-1)

    x = torch.randn(8, width, generator=torch.Generator().manual_seed(782)).npu()
    if width == 1024:
        x = x[:, ::2]
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        actual, (wrapper,) = run_and_get_code(_compile_strict(fn, "ascend"), x)
        torch.testing.assert_close(actual, fn(x), rtol=0, atol=0)
    assert "torch.ops.aten.sum.dim_IntList(" in wrapper
    assert "torch.ops.aten.mean.dim(" in wrapper
    assert "tree_data" not in wrapper
