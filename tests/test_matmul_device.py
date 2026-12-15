"""End-to-end Cube matrix multiply on the caller's current NPU stream."""

from importlib.metadata import version
from unittest.mock import patch

import pytest
import torch
from torch._inductor import config
from torch._inductor.utils import run_and_get_code

import tilelang_compile_npu as tlcn
from tilelang_compile_npu import compiler

pytestmark = pytest.mark.npu


@pytest.fixture(autouse=True)
def tilelang_compile_context(monkeypatch, tmp_path):
    tlcn.install()
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    with config.patch(force_disable_caches=True), torch.inference_mode():
        yield


def compile_mm(fn, target):
    return torch.compile(
        fn,
        backend="inductor",
        options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
        fullgraph=True,
        dynamic=False,
    )


def direct_mm(x, y):
    return torch.mm(x, y)


def transpose_mm(x, weight):
    return torch.mm(x, weight.t())


def scale_then_transpose_mm(x, weight, scale):
    return torch.mm(x, (weight * scale).t())


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "m,n,layout",
    [
        pytest.param(32, 64, "nn", id="aligned-nn"),
        pytest.param(32, 64, "input-transpose", id="aligned-input-transpose"),
        pytest.param(32, 64, "graph-transpose", id="aligned-graph-transpose"),
        pytest.param(8, 64, "graph-transpose", id="small-m8"),
        pytest.param(1, 64, "input-transpose", id="small-m1"),
        pytest.param(3, 16, "graph-transpose", id="small-odd-m"),
    ],
)
def test_compiled_cube_mm(m, n, layout, dtype, target, tmp_path):
    from tilelang import tvm

    rng = torch.Generator().manual_seed(81)
    a_cpu = (torch.randint(-63, 91, (m, 64), generator=rng) / 256).to(dtype)
    weight_shape = (64, n) if layout == "nn" else (n, 64)
    weight_cpu = (torch.randint(-79, 113, weight_shape, generator=rng) / 256).to(dtype)
    expected_weight = weight_cpu if layout == "nn" else weight_cpu.t()
    expected = (a_cpu.float() @ expected_weight.float()).to(dtype)
    fn = transpose_mm if layout == "graph-transpose" else direct_mm
    compiled = compile_mm(fn, target)
    actual_compile = compiler.compile_kernel
    launches = []

    def observe(source, *compile_args, **options):
        (tmp_path / "kernel.py").write_text(source)
        assert options["target"] == target
        assert "T.Kernel(" in source
        assert "T.gemm(" in source
        assert "T.copy(acc" in source
        assert "T.MixedKernel(" not in source
        assert "T.SimdVF(" not in source
        try:
            kernel = actual_compile(source, *compile_args, **options)
        except tvm.error.InternalError as error:
            known_error = (
                "PTO L0C-to-GM currently supports quant_pre 0 (no conversion) "
                "or 16 (float32-to-bfloat16), got 1"
            )
            if (
                target == "pto"
                and dtype == torch.float16
                and version("tilelang") == "0.1.16"
                and str(error).strip().endswith(known_error)
            ):
                pytest.xfail(
                    "TileLang 0.1.16 rejects PTO FP32-to-FP16 L0C-to-GM stores (#4132)"
                )
            raise

        def launch(left, right, output):
            launches.append((left, right, output, torch.npu.current_stream()))
            return kernel(left, right, output)

        return launch

    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        a = a_cpu.npu()
        weight = weight_cpu.npu()
        rhs = weight.t() if layout == "input-transpose" else weight
        with patch.object(compiler, "compile_kernel", side_effect=observe) as helper:
            output, wrappers = run_and_get_code(compiled, a, rhs)
        # Read the output on this same stream before waiting on it.
        result = output.clone()
        done = stream.record_event()
    for index, wrapper in enumerate(wrappers):
        (tmp_path / f"wrapper_{index}.py").write_text(wrapper)
    done.synchronize()

    assert helper.call_count == len(launches) == 1
    left, right, out, launch_stream = launches[0]
    assert launch_stream == stream
    assert left is a and out is output
    assert right.data_ptr() == weight.data_ptr()
    assert right.shape == weight_shape and right.is_contiguous()
    assert output.shape == (m, n) and output.is_contiguous()
    assert output.dtype == dtype
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_scaled_rhs_transpose_reuses_vector_output_in_cube(target, tmp_path):
    rng = torch.Generator().manual_seed(43)
    dtype = torch.bfloat16
    x = (torch.randint(-15, 16, (32, 64), generator=rng) / 32).to(dtype)
    weight = (torch.randint(-15, 16, (48, 64), generator=rng) / 32).to(dtype)
    scale = (torch.arange(64) % 7 / 8).to(dtype)
    expected = (x.float() @ (weight * scale).float().t()).to(dtype)
    actual_compile = compiler.compile_kernel
    launches = []

    def observe(source, *compile_args, **options):
        kernel = actual_compile(source, *compile_args, **options)

        def launch(*args):
            launches.append(("T.gemm(" in source, args))
            return kernel(*args)

        return launch

    # Check storage reuse across two launches. With prologue fusion the
    # scaled weight can stay on chip and there is no intermediate to inspect.
    with (
        config.patch(prologue_fusion=False),
        patch.object(compiler, "compile_kernel", side_effect=observe),
    ):
        output, (wrapper,) = run_and_get_code(
            compile_mm(scale_then_transpose_mm, target),
            x.npu(),
            weight.npu(),
            scale.npu(),
        )

    (tmp_path / "wrapper.py").write_text(wrapper)
    assert [is_cube for is_cube, _ in launches] == [False, True]
    scaled_weight = launches[0][1][-1]
    cube_weight = launches[1][1][1]
    assert cube_weight.data_ptr() == scaled_weight.data_ptr()
    assert cube_weight.shape == (48, 64) and cube_weight.is_contiguous()
    assert "torch.ops.aten.mm.default(" not in wrapper
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("transpose_rhs", [False, True])
def test_fp32_mm_rounds_only_the_accumulation(transpose_rhs, tmp_path):
    from test_matmul_epilogue import wrapper_kernels

    rng = torch.Generator().manual_seed(59)
    a = (torch.randn((13, 256), generator=rng) / 8).npu()
    b_shape = (24, 256) if transpose_rhs else (256, 24)
    b = (torch.randn(b_shape, generator=rng) / 8).npu()
    fn = transpose_mm if transpose_rhs else direct_mm
    expected = fn(a, b)
    sources = []
    for target in ("ascend", "pto"):
        result, (wrapper,) = run_and_get_code(compile_mm(fn, target), a, b)
        (source,) = wrapper_kernels(wrapper).values()
        assert "T.set_hf32_mode(None)" in source
        assert "torch.ops.aten.mm.default(" not in wrapper
        assert result.dtype == torch.float32 and result.shape == (13, 24)
        torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-7)
        sources.append(source)
        (tmp_path / f"{target}_wrapper.py").write_text(wrapper)
    assert sources[0] == sources[1]


def linear_sigmoid(x, weight, bias):
    return torch.nn.functional.linear(x, weight, bias).sigmoid()


def scaled_rhs_relu(x, weight, scale):
    return torch.mm(x, (weight * scale).t()).relu()


def scaled_addmm(x, weight, bias):
    return torch.addmm(bias, x, weight.t(), alpha=0.3, beta=-0.7)


def residual_sigmoid(x, weight, residual):
    return (torch.mm(x, weight.t()) + residual).sigmoid()


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    "fn,m,n,k,prologue",
    [
        (linear_sigmoid, 256, 64, 128, False),
        (linear_sigmoid, 256, 1, 32, False),
        (residual_sigmoid, 48, 7, 32, False),
        (scaled_addmm, 64, 19, 64, False),
        (scaled_rhs_relu, 64, 32, 64, True),
        (scaled_addmm, 48, 64, 64, False),
    ],
)
def test_fp32_fused_matmul(fn, m, n, k, prologue, target, monkeypatch):
    from test_matmul_epilogue import wrapper_kernels

    monkeypatch.setattr(torch.npu.matmul, "allow_hf32", False)
    rng = torch.Generator().manual_seed(59)
    x = (torch.randn((m, k), generator=rng) / 8).npu()
    weight = (torch.randn((n, k), generator=rng) / 8).npu()
    operand_shape = (m, n) if fn is residual_sigmoid else (k if prologue else n,)
    operand = (torch.randn(operand_shape, generator=rng) / 8).npu()
    expected = fn(x, weight, operand)
    actual, (wrapper,) = run_and_get_code(compile_mm(fn, target), x, weight, operand)
    (source,) = wrapper_kernels(wrapper).values()
    assert "T.MixedKernel(" in source
    assert "T.set_hf32_mode(None)" in source
    assert "T.dual_copy(acc" in source
    assert ("pre1_staged" in source) == prologue
    if n % 16:
        assert f"T.simd.update_mask({n}, 32)" in source
        assert f"[:valid_rows, :{n}]" in source
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("case", ["unaligned-fp32", "unaligned", "offset"])
def test_compiled_mm_uses_native_fallback(case, tmp_path):
    m, k, n = (32, 63, 64) if case.startswith("unaligned") else (32, 64, 64)
    dtype = torch.float32 if case == "unaligned-fp32" else torch.float16
    if case == "offset":
        a = torch.randn(m * k + 1, device="npu", dtype=dtype)[1:].view(m, k)
        assert a.is_contiguous() and a.storage_offset() == 1
    else:
        a = torch.randn(m, k, device="npu", dtype=dtype)
    b = torch.randn(k, n, device="npu", dtype=dtype)
    expected = direct_mm(a, b)

    with patch.object(compiler, "compile_kernel") as helper:
        actual, wrappers = run_and_get_code(compile_mm(direct_mm, "ascend"), a, b)
    helper.assert_not_called()
    for index, wrapper in enumerate(wrappers):
        (tmp_path / f"wrapper_{index}.py").write_text(wrapper)
    assert any("torch.ops.aten.mm.default(" in wrapper for wrapper in wrappers)
    torch.testing.assert_close(actual, expected)
