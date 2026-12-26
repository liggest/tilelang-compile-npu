"""Pointwise device tests, selectable with pytest -m npu.

All cases compile in the pytest process. run_and_get_code resets Dynamo between
shapes, so the add boundary matrix does not exhaust its recompile limit.
"""

import json
import traceback
from unittest import mock

import pytest
import torch

import tilelang_compile_npu as tlcn
from tilelang_compile_npu.codegen.kernel import TileLangKernel

pytestmark = pytest.mark.npu

TARGETS = ("ascend", "pto")
BLOCK_SIZE = TileLangKernel.block_size
# The template test covers every valid mask length. End-to-end cases cover
# empty/scalar input, one tile boundary and a many-round final tail.
ADD_LENGTHS = (0, 1, BLOCK_SIZE - 1, BLOCK_SIZE, BLOCK_SIZE + 1, 2**20 + 1)
OPERATIONS = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "reverse_sub": lambda a, b: b - a,
    "mul": lambda a, b: a * b,
    "maximum": torch.maximum,
    "minimum": torch.minimum,
    "relu": lambda a: torch.relu(a),
    "composite": lambda a, b: torch.relu((a - b) * 0.25),
}


@pytest.fixture(autouse=True)
def _device_context(monkeypatch, tmp_path):
    from torch._inductor import config

    tlcn.install()
    # Each test must exercise the compile helper, even after a previous case
    # compiled identical source. No subprocess or process-wide counters needed.
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    with config.patch(force_disable_caches=True), torch.inference_mode():
        yield


def _tensor(shape, dtype=torch.float32):
    return torch.randn(shape, device="npu", dtype=dtype)


def _check(
    fn,
    inputs,
    target,
    tmp_path,
    *,
    signed_zero=False,
    exact=False,
    tilelang_options=None,
    inductor_options=None,
):
    from torch._inductor.utils import run_and_get_code

    from tilelang_compile_npu import compiler

    expected = fn(*inputs)  # Eager reference uses the same NPU and input values.
    compiled = torch.compile(
        fn,
        backend="inductor",
        options={
            "npu_backend": "tilelang",
            "tilelang_options": {"target": target, **(tilelang_options or {})},
            **(inductor_options or {}),
        },
        dynamic=False,
        fullgraph=True,
    )
    original_compile = compiler.compile_kernel
    sources, effective_options, launches = [], [], []

    def observe(source, *compile_args, **options):
        index = len(sources)
        sources.append(source)
        effective_options.append(options)
        (tmp_path / f"kernel_{index}.py").write_text(source)
        (tmp_path / "effective_options.json").write_text(
            json.dumps(effective_options, indent=2, default=repr) + "\n"
        )
        kernel = original_compile(source, *compile_args, **options)

        def call(*tensors):
            launches.append(tensors)
            return kernel(*tensors)

        return call

    with mock.patch.object(compiler, "compile_kernel", side_effect=observe) as helper:
        actual, wrappers = run_and_get_code(compiled, *inputs)

    for index, wrapper in enumerate(wrappers):
        (tmp_path / f"wrapper_{index}.py").write_text(wrapper)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.device == expected.device
    assert actual.is_contiguous()
    # CPU copies synchronize execution before comparing the real device result.
    actual_cpu, expected_cpu = actual.cpu(), expected.cpu()
    torch.testing.assert_close(
        actual_cpu,
        expected_cpu,
        rtol=0 if exact else 1e-5,
        atol=0 if exact else 1e-6,
        equal_nan=True,
    )
    if signed_zero:
        zeros = expected_cpu == 0
        torch.testing.assert_close(
            torch.signbit(actual_cpu[zeros]), torch.signbit(expected_cpu[zeros])
        )

    if expected.numel() == 0:
        assert helper.call_count == 0
        assert not launches
        assert all("_tlcn_compile_kernel" not in code for code in wrappers)
    else:
        assert sources, "Nonempty pointwise execution must compile TileLang source"
        assert len(launches) == 1
        assert len(launches[0]) == len(inputs) + 1
        assert {id(tensor) for tensor in launches[0]} == {
            id(tensor) for tensor in (*inputs, actual)
        }, "Expected original input tensors and exactly the wrapper's returned output"
        assert any("_tlcn_compile_kernel" in code for code in wrappers)
        for source, options in zip(sources, effective_options, strict=True):
            assert "import tilelang.ascend.language as T" in source
            assert "@T.prim_func" in source
            assert "T.Tensor(" in source
            assert options["target"] == target
    return compiled


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("numel", ADD_LENGTHS)
def test_add_boundaries(target, numel, tmp_path):
    _check(OPERATIONS["add"], (_tensor((numel,)), _tensor((numel,))), target, tmp_path)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("numel", (65, 2**20 + 64, 2**20 + 65))
def test_mixed_dense_tail(target, numel, tmp_path):
    shape = (numel,)
    inputs = _tensor(shape, torch.bfloat16), _tensor(shape)
    _check(lambda x, y: x.float() + y, inputs, target, tmp_path, exact=True)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
@pytest.mark.parametrize("length", (7, 127, 128, 129))
def test_low_precision_add_boundaries(target, dtype, length, tmp_path):
    inputs = _tensor((length,), dtype), _tensor((length,), dtype)
    _check(OPERATIONS["add"], inputs, target, tmp_path, exact=True)
    source = (tmp_path / "kernel_0.py").read_text()
    assert '"UNPK_B16"' in source and '"PK_B32"' in source


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_low_precision_bias_with_explicit_round_trip(target, dtype, tmp_path):
    def fn(x, bias):
        wide = x.float()
        rounded = (wide + bias.float()).to(x.dtype)
        return ((rounded.float() - wide) + bias.float() * 0.25).relu().to(x.dtype)

    # At these values an FP32 sum followed by no low-precision rounding
    # produces a different answer in every lane, including the row tails.
    x = torch.ones((2, 3, 129), dtype=dtype, device="npu")
    eps = torch.finfo(dtype).eps
    bias = (torch.arange(129, device="npu") % 2 + 1).to(dtype) * (eps / 8)
    _check(fn, (x, bias), target, tmp_path, exact=True)
    source = (tmp_path / "kernel_0.py").read_text()
    assert source.count("sat=False") == 2


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
@pytest.mark.parametrize("fn", (torch.sqrt, torch.exp))
def test_low_precision_unary_all_bit_patterns(target, dtype, fn, tmp_path):
    x = torch.arange(65536, dtype=torch.int32).short().view(dtype)
    _check(fn, (x.npu(),), target, tmp_path, exact=True, signed_zero=True)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("strict", (False, True))
def test_fused_sqrt_distinguishes_bfloat16_from_explicit_fp32(target, strict, tmp_path):
    def fn(x):
        value = x.abs()
        return value.sqrt().float() - value.float().sqrt()

    # BF16 sqrt flushes these subnormal inputs, FP32 sqrt preserves them.
    x = torch.arange(1, 128, dtype=torch.int16).view(torch.bfloat16)
    x = torch.cat((x, -x, torch.tensor([2.0], dtype=x.dtype))).npu()
    _check(
        fn,
        (x,),
        target,
        tmp_path,
        exact=True,
        inductor_options={"emulate_precision_casts": strict},
    )


@pytest.mark.parametrize("target", TARGETS)
def test_fp32_exp_underflow_matches_npu(target, tmp_path):
    x = torch.linspace(-105.0, -80.0, 4097)
    _check(torch.exp, (x.npu(),), target, tmp_path, exact=True)


@pytest.mark.parametrize("target", TARGETS)
def test_rsqrt_matches_npu_rounding_and_subnormals(target, tmp_path):
    x = torch.rand(4097, generator=torch.Generator().manual_seed(17))
    x[:7] = torch.tensor([0.0, -0.0, 1e-40, -1.0, torch.inf, -torch.inf, torch.nan])
    _check(torch.rsqrt, (x.npu(),), target, tmp_path, exact=True, signed_zero=True)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_fused_residual_preserves_eager_precision(target, dtype, tmp_path):
    def fn(x, delta):
        return (x + delta) - x

    x = torch.ones(129, dtype=dtype, device="npu")
    delta = torch.full_like(x, torch.finfo(dtype).eps / 4)
    # Rounding the intermediate sum erases delta in every lane. The same
    # expression evaluated entirely in FP32 would return delta instead.
    assert torch.count_nonzero(fn(x, delta)) == 0
    assert torch.equal(fn(x.float(), delta.float()).to(dtype), delta)
    _check(
        fn,
        (x, delta),
        target,
        tmp_path,
        exact=True,
        inductor_options={"emulate_precision_casts": True},
    )


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
@pytest.mark.parametrize(
    "wide", (False, True), ids=("eager-boundaries", "explicit-fp32")
)
def test_fused_quick_gelu_respects_compute_dtype(target, dtype, wide, tmp_path):
    def fn(x):
        value = x.float() if wide else x
        return (value * torch.sigmoid(1.702 * value)).to(x.dtype)

    x = torch.linspace(-4, 4, 129).to(device="npu", dtype=dtype)
    _check(
        fn,
        (x,),
        target,
        tmp_path,
        exact=True,
        inductor_options={"emulate_precision_casts": True},
    )
    source = (tmp_path / "kernel_0.py").read_text()
    # All stages still run in one kernel. An explicit FP32 region needs
    # only the final downcast, while eager low-precision math needs three.
    assert source.count("sat=False") == (1 if wide else 3)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("per_core", (BLOCK_SIZE, TileLangKernel.max_tile_size))
@pytest.mark.parametrize("delta", (-1, 0, 1), ids=("before", "at", "after"))
def test_add_grid_boundary(target, per_core, delta, tmp_path):
    cores = torch.npu.get_device_properties(torch.npu.current_device()).vector_core_num
    numel = cores * per_core + delta
    _check(OPERATIONS["add"], (_tensor((numel,)), _tensor((numel,))), target, tmp_path)

    source = (tmp_path / "kernel_0.py").read_text()
    # One extra element can use two SIMD registers per tile. Only crossing
    # the maximum DMA tile size requires a second, pipelined round.
    grid = cores // 2 + 1 if delta > 0 and per_core == BLOCK_SIZE else cores
    assert f"with T.Kernel({grid})" in source
    pipeline = delta > 0 and per_core == TileLangKernel.max_tile_size
    loop = "T.Pipelined(2, num_stages=2)" if pipeline else "T.serial(1)"
    assert f"for iteration in {loop}" in source


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("numel", (65, 1025))
@pytest.mark.parametrize(
    "operation", ("sub", "reverse_sub", "mul", "relu", "composite")
)
def test_arithmetic_tails(target, numel, operation, tmp_path):
    inputs = (_tensor((numel,)),)
    if operation != "relu":
        inputs += (_tensor((numel,)),)
    _check(OPERATIONS[operation], inputs, target, tmp_path)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("shape", ((5, 13), (1, 5, 13)))
def test_contiguous_ranks(target, shape, tmp_path):
    _check(OPERATIONS["add"], (_tensor(shape), _tensor(shape)), target, tmp_path)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("shape", ((2, 3, 65), (2, 1, 3, 129)))
def test_last_dimension_bias(target, shape, tmp_path):
    _check(OPERATIONS["add"], (_tensor(shape), _tensor((shape[-1],))), target, tmp_path)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "rows,width,dtype",
    [(128, 128, torch.float32), (257, 16, torch.bfloat16), (57, 1025, torch.float16)],
)
def test_flattened_bias(target, rows, width, dtype, tmp_path):
    def fn(x, bias, z):
        # Keep the eager rounding point in the inlined low-precision graph.
        added = (x.float() + bias.float()).to(x.dtype)
        return added.reshape(-1) * z

    x = _tensor((rows, width), dtype)
    bias = _tensor((width,), dtype)
    z = _tensor((rows * width,), dtype)
    _check(fn, (x, bias, z), target, tmp_path, exact=True)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    ("dtype", "width"), [(torch.float32, 16), (torch.bfloat16, 32)]
)
def test_packed_narrow_bias_with_tail_rows(target, dtype, width, tmp_path):
    def fn(x, bias):
        return (x + bias).relu()

    x, bias = _tensor((257, width), dtype), _tensor((width,), dtype)
    _check(fn, (x, bias), target, tmp_path, exact=True)
    source = (tmp_path / "kernel_0.py").read_text()
    assert "bias_offset = 0" in source
    assert source.count(f"extent={width}") == BLOCK_SIZE // width - 1
    assert "T.Pipelined(" not in source


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("width", (24, 129))
def test_per_row_scalar_broadcast(target, width, tmp_path):
    x = _tensor((1, 13, width))
    scale = torch.arange(1, 14, device="npu", dtype=torch.float32).view(1, 13, 1)
    _check(torch.mul, (x, scale), target, tmp_path, exact=True)
    source = (tmp_path / "kernel_0.py").read_text()
    assert "[row:row + 1]" in source and "T.simd.vdupv" in source


@pytest.mark.parametrize("target", TARGETS)
def test_repeat_interleave_group_scale(target, tmp_path):
    def fn(x, scale):
        return x * scale.repeat_interleave(32, dim=-1)

    x = _tensor((1, 13, 64))
    scale = torch.arange(1, 27, device="npu", dtype=torch.float32).view(1, 13, 2)
    _check(fn, (x, scale), target, tmp_path, exact=True)
    source = (tmp_path / "kernel_0.py").read_text()
    assert "base // 32" in source and "T.simd.vdupv" in source


@pytest.mark.parametrize("target", TARGETS)
def test_device_scalar_scale(target, tmp_path):
    a = _tensor((2**20 + 1,))
    scale = torch.tensor(-0.25, device="npu", dtype=torch.float32)
    assert scale.ndim == 0
    compiled = _check(OPERATIONS["mul"], (a, scale), target, tmp_path)
    # Prologue loads are per invocation, including when the same scalar is mutated.
    scale.fill_(0.5)
    torch.testing.assert_close(compiled(a, scale).cpu(), (a * scale).cpu())


@pytest.mark.parametrize("target", TARGETS)
def test_python_constants(target, tmp_path):
    def fn(a):
        return torch.relu((1.5 - a) * 0.25 + 2.0)

    _check(fn, (_tensor((65,)),), target, tmp_path)
    source = (tmp_path / "kernel_0.py").read_text()
    assert "T.simd.vmuls(" in source and "T.simd.vadds(" in source


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
def test_literal_arithmetic_with_special_values(target, dtype, tmp_path):
    def fn(a):
        # The zero multiplier exposes the sign on either side of the sum.
        return ((a.float() + 0.1) * -0.0).to(a.dtype)

    values = [-0.0, 0.0, -1.0, 1.0, float("inf"), -float("inf"), float("nan")]
    values = torch.tensor((values * 19)[:129], device="npu", dtype=dtype)
    _check(fn, (values,), target, tmp_path, exact=True, signed_zero=True)
    source = (tmp_path / "kernel_0.py").read_text()
    assert "T.simd.vadds(" in source and ", 0.10000000149011612, mask)" in source
    assert "T.simd.vmuls(" in source and ", -0.0, mask)" in source


@pytest.mark.parametrize("target", TARGETS)
def test_rank_zero_arithmetic(target, tmp_path):
    a = torch.tensor(6.0, device="npu", dtype=torch.float32)
    b = torch.tensor(-2.0, device="npu", dtype=torch.float32)
    _check(lambda a, b: (a - b) * 0.25 + 0.5, (a, b), target, tmp_path)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "shape", [(2, 3, 65), None], ids=("short-rows", "pipelined-rows")
)
def test_composite_bias_and_device_scalar(target, shape, tmp_path):
    def fn(a, b, bias, scale):
        return torch.relu((a - b) * scale + bias + 0.125)

    pipelined = shape is None
    if pipelined:
        cores = torch.npu.get_device_properties(
            torch.npu.current_device()
        ).vector_core_num
        shape = (cores, 3, 1025)
    inputs = (
        _tensor(shape),
        _tensor(shape),
        _tensor((shape[-1],)),
        torch.tensor(0.25, device="npu", dtype=torch.float32),
    )
    _check(fn, inputs, target, tmp_path)
    if pipelined:
        source = (tmp_path / "kernel_0.py").read_text()
        # Two register-aligned tiles cover 1025 elements with minimal padding.
        assert 'T.alloc_shared((576,), "float32")' in source
        assert "T.Pipelined(" in source


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("width", (65, 1024))
def test_bias_reuse_across_pipelined_rows(target, width, tmp_path):
    cores = torch.npu.get_device_properties(torch.npu.current_device()).vector_core_num
    shape = (2 * cores + 1, width)
    # Reuse a full or padded bias tile over multiple rows on each core.
    # Only the valid prefix of a padded bias participates in the result.
    inputs = (
        _tensor(shape),
        _tensor(shape),
        _tensor((width,)),
        torch.tensor(0.7, device="npu", dtype=torch.float32),
    )

    def fn(a, residual, bias, scale):
        return torch.relu((a + residual + bias) * scale) * 0.5 + residual

    compiled = _check(fn, inputs, target, tmp_path)
    inputs[2].add_(0.5)
    inputs[3].fill_(0.25)
    torch.testing.assert_close(compiled(*inputs).cpu(), fn(*inputs).cpu())


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "operation", ("add", "sub", "mul", "relu", "composite", "maximum", "minimum")
)
def test_special_values(target, operation, tmp_path):
    # Repeat across a full tile and its tail. Both signs of zero and both NaN
    # operand positions are compared against eager on this same NPU.
    a = [float("nan"), float("inf"), -float("inf"), 0.0, -0.0, -0.0, 1.0, -1.0]
    b = [1.0, -float("inf"), float("inf"), -0.0, -0.0, 1.0, float("nan"), 0.0]
    limits = torch.finfo(torch.float32)
    a += [limits.max, -limits.max, limits.tiny, -limits.tiny, limits.eps, -limits.eps]
    b += [limits.max, limits.max, 0.5, 0.5, -limits.eps, limits.eps]
    left = torch.tensor((a * 5)[:65], device="npu", dtype=torch.float32)
    right = torch.tensor((b * 5)[:65], device="npu", dtype=torch.float32)
    inputs = (left,) if operation == "relu" else (left, right)
    extrema = {"maximum": "vmax", "minimum": "vmin"}
    _check(
        OPERATIONS[operation],
        inputs,
        target,
        tmp_path,
        signed_zero=True,
        exact=operation in extrema,
    )
    if operation in extrema:
        source = (tmp_path / "kernel_0.py").read_text()
        assert f"T.simd.{extrema[operation]}(" in source
        assert "T.simd.vcmp(" not in source and "T.simd.vsel(" not in source


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("fn", [torch.neg, torch.sqrt, torch.log])
def test_unary_math_special_values(target, fn, tmp_path):
    limits = torch.finfo(torch.float32)
    values = [
        torch.nan,
        torch.inf,
        -torch.inf,
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        2.0,
        limits.max,
        limits.tiny,
        limits.tiny / 2,
        -limits.tiny / 2,
    ]
    x = torch.tensor(values).repeat(5).npu()
    _check(fn, (x,), target, tmp_path, signed_zero=True)


@pytest.mark.parametrize("target", TARGETS)
def test_silu_fuses_negation_into_one_kernel(target, tmp_path):
    _check(torch.nn.functional.silu, (_tensor((7, 129)),), target, tmp_path)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "unsupported", ("noncontiguous", "offset", "expanded", "dtype")
)
def test_unsupported_layouts_and_dtype(target, unsupported):
    from torch._inductor.utils import run_and_get_code

    if unsupported == "noncontiguous":
        a = _tensor((130,))[::2]
        assert not a.is_contiguous()
    elif unsupported == "offset":
        a = _tensor((66,))[1:]
        assert a.is_contiguous() and a.storage_offset() != 0
    elif unsupported == "expanded":
        a = _tensor((1,)).expand(65)
        assert a.stride() == (0,)
    else:
        a = torch.randint(0, 10, (65,), device="npu", dtype=torch.int16)
    b = a.clone() if unsupported == "dtype" else _tensor(a.shape)
    compiled = torch.compile(
        OPERATIONS["add"],
        backend="inductor",
        options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
        dynamic=False,
        fullgraph=True,
    )
    with pytest.raises(Exception) as caught:
        run_and_get_code(compiled, a, b)
        torch.npu.synchronize()

    # Dynamo/Inductor wrap codegen errors. Check their origin and type without
    # pinning a diagnostic from the earlier add-only implementation.
    error, seen = caught.value, set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, NotImplementedError) and any(
            "tilelang_compile_npu/codegen/" in frame.filename
            for frame in traceback.extract_tb(error.__traceback__)
        ):
            break
        error = error.__cause__ or error.__context__
    else:
        pytest.fail(f"Expected a TileLang codegen rejection, got: {caught.value}")


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("kind", ("identity", "view"))
def test_native_view_and_identity_launch_no_tilelang(target, kind, tmp_path):
    from torch._inductor.utils import run_and_get_code

    from tilelang_compile_npu import compiler

    a = _tensor((65,))
    fn = (lambda a: a) if kind == "identity" else (lambda a: a.view(5, 13))
    compiled = torch.compile(
        fn,
        backend="inductor",
        options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
        dynamic=False,
        fullgraph=True,
    )
    with mock.patch.object(compiler, "compile_kernel") as helper:
        actual, wrappers = run_and_get_code(compiled, a)
    torch.testing.assert_close(actual.cpu(), fn(a).cpu(), rtol=0, atol=0)
    assert actual.shape == fn(a).shape
    assert actual.data_ptr() == a.data_ptr()
    assert helper.call_count == 0
    assert all("_tlcn_compile_kernel" not in source for source in wrappers)
    for index, source in enumerate(wrappers):
        (tmp_path / f"wrapper_{index}.py").write_text(source)


@pytest.mark.parametrize("target", TARGETS)
def test_fp32_overflow_python_constant(target, tmp_path):
    _check(lambda a: a + 3.5e38, (_tensor((65,)),), target, tmp_path)


@pytest.mark.parametrize("target", TARGETS)
def test_compile_pass_config_enum(target, tmp_path):
    from tilelang.transform.pass_config import PassConfigKey

    _check(
        OPERATIONS["relu"],
        (_tensor((65,)),),
        target,
        tmp_path,
        tilelang_options={"pass_configs": {PassConfigKey.TL_SIMPLIFY: {}}},
    )
    options = json.loads((tmp_path / "effective_options.json").read_text())
    assert options[0]["pass_configs"]["tl.Simplify"] == {}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "op", [torch.eq, torch.ne, torch.gt, torch.ge, torch.lt, torch.le]
)
def test_comparison_bool_output(target, op, tmp_path):
    # NaN in either operand and +/-0 must obey eager comparison semantics.
    values = [float("nan"), -float("inf"), float("inf"), -0.0, 0.0, 1.0, -3.0]
    x = torch.tensor((values * 19)[:129], device="npu")
    y = x.flip(0)
    _check(op, (x, y), target, tmp_path, exact=True)
    source = (tmp_path / "kernel_0.py").read_text()
    assert "T.simd.vcmp(" in source and "PK4_B32" in source


@pytest.mark.parametrize("target", TARGETS)
def test_internal_predicate_chain(target, tmp_path):
    def fn(x, y):
        valid = (x > 0) & (y <= 1)
        special = torch.isnan(x) | torch.isinf(y)
        return torch.where(valid ^ ~special, x, y)

    values = [float("nan"), 0.0, -0.0, 1.0, -float("inf"), float("inf"), -2.0]
    x = torch.tensor((values * 19)[:129], device="npu")
    y = x.flip(0)
    _check(fn, (x, y), target, tmp_path, signed_zero=True, exact=True)
    source = (tmp_path / "kernel_0.py").read_text()
    assert "T.simd.vsel(" in source and "PK4_B32" not in source


@pytest.mark.parametrize("target", TARGETS)
def test_logical_float_and_bool_operands(target, tmp_path):
    def fn(x, y, mask):
        either = torch.logical_or(x, y)
        both = torch.logical_and(x, y)
        return torch.logical_xor(
            either, torch.where(mask, both, torch.logical_not(mask))
        )

    values = [float("nan"), -float("inf"), float("inf"), -0.0, 0.0, 1.0, -3.0]
    x = torch.tensor((values * 19)[:129], device="npu")
    y = x.flip(0)
    _check(fn, (x, y, x > 0), target, tmp_path, exact=True)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "mask_shape,width",
    [((), 65), ((257, 1), 65), ((32,), 32), ((65,), 65), ((257, 65), 65)],
)
def test_where_bool_broadcast_and_tails(target, mask_shape, width, tmp_path):
    mask = torch.randint(0, 2, mask_shape, dtype=torch.bool).npu()
    x, y = _tensor((257, width), torch.float16), _tensor((257, width), torch.float16)
    _check(torch.where, (mask, x, y), target, tmp_path, exact=True)


@pytest.mark.parametrize("target", TARGETS)
def test_bool_cast_roundtrip(target, tmp_path):
    values = [float("nan"), -float("inf"), float("inf"), -0.0, 0.0, 1.0, -3.0]
    x = torch.tensor((values * 19)[:129], device="npu")
    _check(lambda x: x.bool().float(), (x,), target, tmp_path, exact=True)
