"""SIMD integral rounding, sign, and compensated floating-point remainders."""

import math

import pytest
import torch
from test_matmul_epilogue import offline_codegen as offline_codegen
from test_matmul_epilogue import wrapper_kernels
from test_ops import OpsHarness, execute
from test_row_fusion import single_kernel_source
from torch._inductor import config
from torch._inductor.utils import run_and_get_code

import tilelang_compile_npu as tlcn
from tilelang_compile_npu.codegen.kernel import _VectorProgram
from tilelang_compile_npu.codegen.ops import TileLangOpsHandler
from tilelang_compile_npu.codegen.simd_rounding import _residue

TARGETS = ("ascend", "pto")
FLOATS = (torch.float32, torch.float16, torch.bfloat16)


def unary(x):
    return x.floor(), x.ceil(), x.trunc(), x.round(), x.sign()


def residues(x, y):
    return torch.fmod(x, y), torch.remainder(x, y)


def scalar_residues(x):
    return x.fmod(2), x.remainder(-2), x.fmod(0.1), x.remainder(0.1)


def scale_bytes(x):
    exponent = (x.abs() / 448.0).log2().ceil()
    code = (exponent.clamp(-127, 127) + 127).to(torch.uint8)
    scale = (code.float() - 127).exp2()
    return exponent, code, scale, x / scale


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("dtype", FLOATS)
def test_unary_fusion_and_shared_cast(offline_codegen, target, dtype):
    def fn(x, y):
        return unary(x + y)

    args = (torch.empty(3, 65, dtype=dtype),) * 2
    src = single_kernel_source(offline_codegen(fn, args, target))
    for mode in ("F", "C", "Z", "R"):
        assert src.count(f'round="ROUND_{mode}"') == 1
    assert "T.simd.vor(" in src
    if dtype != torch.float32:
        # Round x+y to the declared input precision before the first comparison.
        add = src.index("T.simd.vadd(")
        narrow = src.index(f'"{str(dtype).split(".")[-1]}"', add)
        assert add < narrow < src.index("T.simd.vabs(")


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("shape", [(3, 65), (65,), (3, 1), ()])
def test_broadcast_and_shared_residue(offline_codegen, target, shape):
    args = (torch.empty(3, 65), torch.empty(shape))
    src = single_kernel_source(offline_codegen(residues, args, target))
    # Two outputs reuse one compensated residue in the pointwise program.
    assert src.count("T.simd.vdiv(") == 13
    assert src.count("T.simd.vmadd(") + src.count("T.simd.vmula(") == 13
    assert src.count('precision="ftz_true"') == 13


@pytest.mark.parametrize("target", TARGETS)
def test_power_of_two_divisor_needs_no_divides(offline_codegen, target):
    wrapper = offline_codegen(
        lambda x: residues(x, -2.0), (torch.empty(3, 65),), target
    )
    src = single_kernel_source(wrapper)
    assert "T.simd.vdiv(" not in src
    assert 'round="ROUND_Z"' in src


def test_compensated_residue_across_full_exponent_range():
    # math.fmod avoids overflowing a single-precision quotient. Include the
    # smallest subnormal divisor and quotients rounding across an integer.
    x = torch.tensor([2.0**25, torch.finfo(torch.float32).max, 1.0, 2.0**-125])
    y = torch.tensor([3.0, 2.0**-149, 3.0 * 2.0**-149, 2.0**-126])
    powers = torch.arange(-149, 128, dtype=torch.float32).exp2()
    a = torch.cat((x, torch.full_like(powers, torch.finfo(torch.float32).max)))
    b = torch.cat((y, powers.nextafter(torch.zeros_like(powers)).clamp_min(2.0**-149)))
    h = OpsHarness()
    reg = _residue(h.ops, h.load("a", None), h.load("b", None))
    for left, right in zip(a.split(64), b.split(64), strict=True):
        n = len(left)
        inputs = {
            k: torch.nn.functional.pad(t, (0, 64 - n), value=1.0)
            for k, t in (("a", left), ("b", right))
        }
        value, _ = execute(h, inputs, result=reg, valid=n)
        expected = torch.tensor(
            [
                math.fmod(u, v)
                for u, v in zip(left.tolist(), right.tolist(), strict=True)
            ]
        )
        assert torch.equal(value[:n], expected)


def test_residue_pressure_and_staging():
    program = _VectorProgram()
    ops = TileLangOpsHandler(
        emit=program.emit, record=program.record, load=None, store=None
    )
    x, y = (ops.load_vector(name, torch.float32) for name in ("a", "b"))
    result = ops.remainder(x, y)
    schedule = program.schedule(outputs=[x, y, result])
    assert schedule.pressure.allows_unroll(1, reduction=False)
    for name in (x, y):
        with pytest.raises(NotImplementedError, match="dependent indirect reads"):
            program.schedule(outputs=[result], unavailable=[name])


@pytest.mark.parametrize("fn", [torch.fmod, torch.remainder])
@pytest.mark.parametrize("case", ["integer", "mixed", "transpose", "broadcast"])
def test_unsupported_residues_stay_native(offline_codegen, fn, case):
    x, y = torch.empty(3, 65), torch.empty(3, 65)
    if case == "integer":
        x, y = x.int(), y.int()
    elif case == "mixed":
        y = y.half()
    elif case == "transpose":
        y = torch.empty(65, 3).t()
    else:
        x, y = torch.empty(2, 3, 65), torch.empty(2, 1, 65)
    wrapper = offline_codegen(fn, (x, y), "ascend")
    assert f"torch.ops.aten.{fn.__name__}.Tensor(" in wrapper
    assert not wrapper_kernels(wrapper)


def test_boolean_sign_copies_even_for_a_fused_predicate(offline_codegen):
    for fn, dtype in (
        (torch.sign, torch.bool),
        (lambda x: (x > 0).sign(), torch.float32),
    ):
        wrapper = offline_codegen(fn, (torch.empty(65, dtype=dtype),), "ascend")
        assert "PK4_B32" in single_kernel_source(wrapper)


def test_rounding_in_row_and_matmul(offline_codegen):
    x, w = torch.empty(64, 64), torch.empty(64, 64)
    row = single_kernel_source(
        offline_codegen(lambda x: x.round().amax(-1), (x,), "ascend")
    )
    assert 'round="ROUND_R"' in row and "T.simd.vcmax(" in row
    mm = single_kernel_source(
        offline_codegen(lambda x, w: (x @ w).floor(), (x, w), "ascend")
    )
    assert 'round="ROUND_F"' in mm and "T.gemm(" in mm


def _samples(dtype):
    generator = torch.Generator().manual_seed(260)
    if dtype == torch.float32:
        x, y = torch.randint(
            -(2**31), 2**31, (2, 65536), generator=generator, dtype=torch.int32
        ).view(dtype)
    else:
        x = torch.arange(65536, dtype=torch.int32).short().view(dtype)
        y = x[torch.randperm(len(x), generator=generator)]
    edge = torch.tensor(
        [
            0.0,
            -0.0,
            2.0**-149,
            2.0**-126,
            2.0**-24,
            0.5,
            1.0,
            1.5,
            2.5,
            3.0,
            2.0**23,
            2.0**25,
            torch.finfo(dtype).max,
            torch.inf,
            torch.nan,
        ],
        dtype=dtype,
    )
    edge = torch.cat(
        [
            edge,
            edge.nextafter(torch.zeros_like(edge)),
            edge.nextafter(torch.full_like(edge, math.inf)),
        ]
    )
    edge = torch.cat([edge, -edge])
    a, b = torch.meshgrid(edge, edge, indexing="ij")
    # Include the large-quotient counterexample and an incomplete final vector.
    return torch.cat((a.flatten(), x, x[:1])), torch.cat((b.flatten(), y, y[:1]))


def _check(target, fn, *args):
    tlcn.install()
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        inputs = tuple(x.npu() for x in args)
        compiled = torch.compile(
            fn,
            fullgraph=True,
            dynamic=False,
            options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
        )
        actual, (wrapper,) = run_and_get_code(compiled, *inputs)
        for batch in range(2):
            if batch:
                # Preserve input strides while changing data across SIMD lanes.
                inputs = tuple(torch.empty_like(x).copy_(x.roll(1)).npu() for x in args)
                with torch.compiler.set_stance("fail_on_recompile"):
                    actual = compiled(*inputs)
            for result, eager in zip(actual, fn(*inputs), strict=True):
                result, eager = result.cpu(), eager.cpu()
                torch.testing.assert_close(
                    result, eager, atol=0, rtol=0, equal_nan=True
                )
                zero = eager == 0
                assert torch.equal(result[zero].signbit(), eager[zero].signbit())
    return wrapper


@pytest.mark.npu
@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("dtype", FLOATS)
def test_rounding_and_remainders_on_npu(target, dtype):
    x, y = _samples(dtype)
    single_kernel_source(_check(target, unary, x))
    single_kernel_source(_check(target, residues, x, y))
    single_kernel_source(_check(target, scalar_residues, x))


@pytest.mark.npu
@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_preserve_rounding_boundary_in_fused_chain(target, dtype):
    x = torch.tensor([0.5, 1.0, 1.5, -0.5, -1.0, -1.5, 0.0], dtype=dtype).repeat(31)
    y = torch.full_like(x, torch.finfo(dtype).eps / 8)

    def fused(a, b):
        return unary(a + b)

    single_kernel_source(_check(target, fused, x, y))


@pytest.mark.npu
@pytest.mark.parametrize("target", TARGETS)
def test_scale_encoding_on_npu(target):
    values = torch.arange(-149, 128, dtype=torch.float32).exp2() * 448.0
    samples = [values]
    for direction in (-math.inf, math.inf):
        neighbour = values
        for _ in range(2):
            neighbour = neighbour.nextafter(torch.full_like(values, direction))
            samples.append(neighbour)
    x = torch.cat(
        [*samples, torch.tensor([0.0, -0.0, torch.nan, torch.inf, -torch.inf])]
    )
    wrapper = _check(target, scale_bytes, x)
    assert (
        "torch.ops.aten.log2.default(" in wrapper
        and "torch.ops.aten.exp2.default(" in wrapper
    )
    assert wrapper.count("torch.ops.aten._to_copy.default(") == 2
    assert "torch.ops.aten.ceil.default(" not in wrapper
    assert any('round="ROUND_C"' in s for s in wrapper_kernels(wrapper).values())


@pytest.mark.npu
@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_sign_preserves_wide_integer_precision(target, dtype):
    info = torch.iinfo(dtype)
    x = torch.tensor([info.min, -1, 0, 1, info.max], dtype=dtype).repeat(13)
    single_kernel_source(_check(target, lambda x: (x.sign(),), x))


def exceptional_rounding(x):
    return (
        x.round(decimals=2),
        x.round(decimals=-2),
        (x + 1).round(decimals=2),
        x.round(decimals=1) + 1,
    )


def select_and_round(x, y):
    return x[0].ceil(), x[0].fmod(y[0])


def test_round_decimals_decomposition_is_scoped(monkeypatch):
    from types import SimpleNamespace

    from torch._inductor import decomposition
    from torch._inductor.fx_passes import post_grad

    from tilelang_compile_npu.triton_decomposition_compat import (
        register_tilelang_decompositions,
    )

    # Initialize torch_npu before substituting its backend environment.
    tlcn.install()

    def upstream(x, *, decimals):
        return decimals

    op = torch.ops.aten.round.decimals
    table = {op: upstream}
    noop = {op: (post_grad.int_noop, 0)}
    monkeypatch.setattr(post_grad, "noop_registry", noop)
    monkeypatch.setattr(decomposition, "decompositions", table)
    monkeypatch.setattr(decomposition, "round_dec", upstream)
    monkeypatch.setenv("TORCHINDUCTOR_NPU_BACKEND", "tilelang")
    register_tilelang_decompositions()
    cpu = SimpleNamespace(device=torch.device("cpu"))
    npu = SimpleNamespace(device=torch.device("npu"))
    npu.dtype = cpu.dtype = torch.int32
    assert noop[op][0](npu, decimals=2) is False
    assert noop[op][0](cpu)
    assert table[op](npu, decimals=2) is NotImplemented
    assert table[op](cpu, decimals=2) == 2
    monkeypatch.setenv("TORCHINDUCTOR_NPU_BACKEND", "default")
    assert table[op](npu, decimals=2) == 2
    assert noop[op][0](npu)
    custom = table[op] = object()
    register_tilelang_decompositions()
    assert table[op] is custom


@pytest.mark.parametrize("target", TARGETS)
def test_select_and_special_scalar_fallback(offline_codegen, target):
    x = torch.empty(201)
    wrapper = offline_codegen(select_and_round, (x, x.clone()), target)
    assert not wrapper_kernels(wrapper)
    assert "aten.ceil.default(" in wrapper and "aten.fmod.Tensor(" in wrapper
    wrapper = offline_codegen(
        lambda x: (x.fmod(2.0**-149), x.fmod(2.0**-126)), (x,), target
    )
    assert wrapper.count("aten.fmod.Scalar(") == 1
    assert wrapper_kernels(wrapper)


@pytest.mark.npu
@pytest.mark.parametrize("target", TARGETS)
def test_native_scalar_views_and_transposed_inputs(target):
    x = torch.linspace(-100, 100, 195)
    y = x.roll(3)
    assert not wrapper_kernels(_check(target, select_and_round, x, y))
    x, y = x.view(3, 65).T, y.view(3, 65).T
    assert not wrapper_kernels(_check(target, unary, x))
    assert not wrapper_kernels(_check(target, lambda x: (x.ceil().round(),), x))
    assert not wrapper_kernels(_check(target, residues, x, y))


@pytest.mark.npu
@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("dtype", [*FLOATS, torch.int64])
def test_native_round_decimals(target, dtype):
    x = torch.tensor([-887.5, -1.195, 0.005, 0.5, 13.625, 351], dtype=dtype)
    wrapper = _check(target, exceptional_rounding, x)
    assert wrapper.count("aten.round.decimals(") == 4


@pytest.mark.npu
@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_fmod_subnormal_divisor(target, dtype):
    x = torch.tensor([0.0, -0.0, 2.0**25, -1.0, 2.0**-126], dtype=dtype)
    wrapper = _check(target, lambda x: (x.fmod(2.0**-149), x.fmod(-1.0e-40)), x)
    assert wrapper.count("aten.fmod.Scalar(") == 2


@pytest.mark.npu
@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_residue_overloads(target, dtype):
    def fused(a, b):
        return (
            torch.remainder(1.0, a + b),
            torch.ops.prims.fmod.default(a + b, a),
            torch.ops.prims.ceil.default(a + b),
            torch.ops.prims.sign.default(a + b),
        )

    a = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=dtype).repeat(18)
    b = torch.full_like(a, torch.finfo(dtype).eps / 8)
    _check(target, fused, a, b)


@pytest.mark.parametrize("target", TARGETS)
def test_scalar_scale_pruning_and_bounded_rounding(offline_codegen, target):
    x = torch.empty(65)
    src = single_kernel_source(
        offline_codegen(lambda x: residues(x, 3.0), (x,), target)
    )
    assert "T.simd.vdiv(" not in src and "T.simd.vcvt(" not in src
    assert src.count("T.simd.vmadd(") + src.count("T.simd.vmula(") == 6
    assert "12582912.0" in src


def test_scalar_reciprocal_across_exponents():
    from tilelang_compile_npu.codegen.simd_rounding import _scalar_residue

    # Exercise both sides of transitions in the number of scales, the
    # subnormal reciprocal case, and values immediately around a multiple.
    maximum = torch.finfo(torch.float32).max
    for exponent in (-125, -94, -93, -92, -6, -5, -4, 0, 104, 105, 106, 126, 127):
        b = math.ldexp(1.5, exponent)
        values = torch.tensor([maximum, b, 2.5 * b, 3.5 * b, (2**22 - 0.5) * b])
        values = torch.cat(
            (
                values,
                values.nextafter(torch.full_like(values, math.inf)),
                values.nextafter(torch.zeros_like(values)),
            )
        )
        values = values[values.isfinite() & (values >= b)]
        h = OpsHarness()
        result = _scalar_residue(h.ops, h.load("a", None), b)
        actual, _ = execute(
            h,
            {"a": torch.nn.functional.pad(values, (0, 64 - len(values)))},
            result=result,
            valid=len(values),
        )
        expected = torch.tensor([math.fmod(v, b) for v in values.tolist()])
        assert torch.equal(actual[: len(values)], expected)


@pytest.mark.npu
@pytest.mark.parametrize("target", TARGETS)
def test_scalar_residue_extremes_on_npu(target):
    def fn(x):
        return (
            x.fmod(3.0),
            x.remainder(-360.0),
            x.fmod(1.5 * 2.0**-125),
            x.remainder(1.5 * 2.0**126),
        )

    x, _ = _samples(torch.float32)
    single_kernel_source(_check(target, fn, x))
