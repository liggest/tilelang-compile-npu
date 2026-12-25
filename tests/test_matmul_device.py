"""End-to-end Cube matrix multiply on the caller's current NPU stream."""

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from test_matmul import compile_cube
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
@pytest.mark.parametrize(
    "m,k,dtype,stages",
    [
        (32, 240, torch.float32, 8),
        (16, 513, torch.bfloat16, 2),
        (16, 4096, torch.bfloat16, 4),
    ],
)
@pytest.mark.parametrize("bias", [False, True])
def test_pipelined_gram(target, m, k, dtype, stages, bias):
    from test_matmul_epilogue import wrapper_kernels

    def fn(x, c):
        return torch.addmm(c, x, x.t()).relu() if bias else torch.mm(x, x.t())

    rng = torch.Generator().manual_seed(45)
    x = torch.randint(-4, 5, (m, k), generator=rng).to(dtype)
    c = torch.randint(-4, 5, (m,), generator=rng).to(dtype)
    result, (wrapper,) = run_and_get_code(compile_mm(fn, target), x.npu(), c.npu())
    (source,) = wrapper_kernels(wrapper).values()
    assert "for step in T.Pipelined(" in source and f"num_stages={stages}" in source
    assert "T.copy(a_l1, b_l0)" in source and "b_l1" not in source
    assert ("T.dual_copy(acc" in source) == bias
    torch.testing.assert_close(
        result.cpu(), fn(x.float(), c.float()).to(dtype), rtol=0, atol=0
    )


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("k,stages", [(16, 4), (64, 2)])
def test_addmm_pipeline_across_outputs(target, k, stages):
    from test_matmul_epilogue import wrapper_kernels

    def fn(a, b, c):
        return torch.addmm(c, a, b, alpha=0.5, beta=-1).relu()

    rng = torch.Generator().manual_seed(48)
    args = tuple(
        torch.randint(-4, 5, shape, generator=rng).float()
        for shape in [(512, k), (k, 512), (512,)]
    )
    result, (wrapper,) = run_and_get_code(
        compile_mm(fn, target), *(arg.npu() for arg in args)
    )
    (source,) = wrapper_kernels(wrapper).values()
    assert (
        f"for iteration in T.Pipelined((283 - bx) // 28, num_stages={stages})" in source
    )
    assert "T.dual_copy(acc" in source and "T.simd.vrelu(" in source
    torch.testing.assert_close(result.cpu(), fn(*args), rtol=0, atol=0)


@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_mm_pipeline_retiles_k_tail(target):
    from test_matmul_epilogue import wrapper_kernels

    rng = torch.Generator().manual_seed(12)
    a = torch.randint(-4, 5, (256, 513), generator=rng).float()
    b = torch.randint(-4, 5, (513, 512), generator=rng).float()
    result, (wrapper,) = run_and_get_code(
        compile_mm(torch.mm, target), a.npu(), b.npu()
    )
    (source,) = wrapper_kernels(wrapper).values()
    assert "for step in T.Pipelined(5, num_stages=2)" in source
    torch.testing.assert_close(result.cpu(), a @ b, rtol=0, atol=0)


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    "m,n,dtype", [(192, 1296, torch.float32), (256, 1536, torch.bfloat16)]
)
def test_pipelined_projection(target, m, n, dtype):
    # Integer-valued products stay exactly representable during accumulation.
    rng = torch.Generator().manual_seed(5)
    x = torch.randint(-4, 5, (m, 512), generator=rng).to(dtype)
    weight = torch.randint(-4, 5, (n, 512), generator=rng).to(dtype)
    expected = (x.float() @ weight.float().t()).to(dtype)
    compiled = compile_mm(transpose_mm, target)
    actual, (wrapper,) = run_and_get_code(compiled, x.npu(), weight.npu())
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    assert "num_stages=2" in wrapper
    assert "torch.ops.aten.mm.default(" not in wrapper


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "m,n,k,layout",
    [
        pytest.param(32, 64, 64, "nn", id="aligned-nn"),
        pytest.param(32, 64, 64, "input-transpose", id="aligned-input-transpose"),
        pytest.param(32, 64, 64, "graph-transpose", id="aligned-graph-transpose"),
        pytest.param(8, 64, 64, "graph-transpose", id="small-m8"),
        pytest.param(1, 64, 64, "input-transpose", id="small-m1"),
        pytest.param(3, 16, 64, "graph-transpose", id="small-odd-m"),
        pytest.param(32, 64, 63, "nn", id="tail-k63"),
        pytest.param(3, 16, 2, "input-transpose", id="short-k2"),
        pytest.param(13, 48, 513, "graph-transpose", id="tail-k513"),
        pytest.param(50, 128, 512, "input-transpose", id="partial-m"),
        pytest.param(32, 63, 63, "nn", id="partial-n"),
        pytest.param(65, 77, 257, "graph-transpose", id="partial-mnk"),
    ],
)
def test_compiled_cube_mm(m, n, k, layout, dtype, target, tmp_path):
    rng = torch.Generator().manual_seed(81)
    a_cpu = (torch.randint(-63, 91, (m, k), generator=rng) / 256).to(dtype)
    weight_shape = (k, n) if layout == "nn" else (n, k)
    weight_cpu = (torch.randint(-79, 113, weight_shape, generator=rng) / 256).to(dtype)
    expected_weight = weight_cpu if layout == "nn" else weight_cpu.t()
    expected = (a_cpu.float() @ expected_weight.float()).to(dtype)
    fn = transpose_mm if layout == "graph-transpose" else direct_mm
    compiled = compile_mm(fn, target)
    launches = []

    def observe(source, *compile_args, **options):
        (tmp_path / "kernel.py").write_text(source)
        assert options["target"] == target
        assert "T.Kernel(" in source
        assert "T.gemm(" in source
        assert "T.copy(acc" in source
        assert "T.MixedKernel(" not in source
        assert "T.SimdVF(" not in source
        kernel = compile_cube(source, *compile_args, dtype=dtype, **options)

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
@pytest.mark.parametrize("k", [64, 63])
def test_scaled_rhs_transpose_reuses_vector_output_in_cube(target, k, tmp_path):
    rng = torch.Generator().manual_seed(43)
    dtype = torch.bfloat16
    x = (torch.randint(-15, 16, (32, k), generator=rng) / 32).to(dtype)
    weight = (torch.randint(-15, 16, (48, k), generator=rng) / 32).to(dtype)
    scale = (torch.arange(k) % 7 / 8).to(dtype)
    expected = (x.float() @ (weight * scale).float().t()).to(dtype)
    actual_compile = compiler.compile_kernel
    launches = []

    def observe(source, *compile_args, **options):
        kernel = actual_compile(source, *compile_args, **options)

        def launch(*args):
            launches.append(("T.gemm(" in source, args))
            return kernel(*args)

        return launch

    # Force a split for both full and partial K tiles to check buffer reuse.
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
    assert cube_weight.shape == (48, k) and cube_weight.is_contiguous()
    assert "torch.ops.aten.mm.default(" not in wrapper
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("transpose_rhs", [False, True])
@pytest.mark.parametrize("k", [63, 256, 257])
def test_fp32_mm_rounds_only_the_accumulation(transpose_rhs, k, tmp_path):
    from test_matmul_epilogue import wrapper_kernels

    rng = torch.Generator().manual_seed(59)
    a = (torch.randn((13, k), generator=rng) / 8).npu()
    b_shape = (24, k) if transpose_rhs else (k, 24)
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
        (linear_sigmoid, 256, 64, 13, False),
        (linear_sigmoid, 256, 1, 32, False),
        (residual_sigmoid, 48, 7, 32, False),
        (scaled_addmm, 64, 19, 64, False),
        (scaled_rhs_relu, 64, 32, 64, True),
        (scaled_addmm, 48, 64, 64, False),
        (scaled_addmm, 48, 64, 257, False),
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


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_addmm_with_short_odd_m_and_k_tail(target, dtype):
    from test_matmul_epilogue import wrapper_kernels

    rng = torch.Generator().manual_seed(92)
    args = tuple(
        (torch.randint(-8, 9, shape, generator=rng) / 8).to(dtype).npu()
        for shape in [(32,), (13, 257), (257, 32)]
    )
    result, (wrapper,) = run_and_get_code(compile_mm(torch.addmm, target), *args)
    (source,) = wrapper_kernels(wrapper).values()
    assert "T.MixedKernel(" in source and "T.gemm(" in source
    torch.testing.assert_close(result, torch.addmm(*args), rtol=0, atol=0)


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    "op,m,n,k,dtype",
    [
        ("mm", 17, 64, 63, torch.float32),
        ("mm", 17, 24, 63, torch.float32),
        ("mm", 65, 77, 257, torch.bfloat16),
        ("mm", 65, 2049, 257, torch.float32),
        ("bmm", 65, 77, 257, torch.bfloat16),
        ("bmm", 17, 65, 63, torch.float32),
        ("addmm", 50, 128, 512, torch.float16),
        ("addmm", 50, 55, 257, torch.bfloat16),
        ("addmm", 17, 24, 63, torch.float32),
        ("mm", 50, 3072, 768, torch.float32),
        ("mm", 65, 2048, 257, torch.float32),
        ("mm", 68, 768, 768, torch.float32),
        ("mm", 33, 64, 96, torch.float32),
        ("mm", 65, 128, 512, torch.bfloat16),
        ("bmm", 129, 768, 257, torch.float32),
        ("addmm", 50, 768, 768, torch.float32),
        ("addmm", 33, 64, 96, torch.float32),
        ("residual", 97, 768, 256, torch.float32),
        ("residual", 129, 128, 257, torch.bfloat16),
    ],
)
def test_output_tile_boundaries(target, op, m, n, k, dtype):
    from test_matmul_epilogue import wrapper_kernels

    def fn(a, weight, c, scale):
        if op == "mm":
            return torch.mm(a, weight)
        if op == "bmm":
            return torch.bmm(a, weight.transpose(-1, -2))
        if op == "addmm":
            return torch.addmm(c, a, weight.t())
        return (torch.mm(a, weight.t()) + c).relu() * scale

    rng = torch.Generator().manual_seed(80)
    batch = (3,) if op == "bmm" else ()
    shapes = [
        (*batch, m, k),
        (k, n) if op == "mm" else (*batch, n, k),
        (m, n) if op == "residual" else (n,),
        (m, 1),
    ]
    args = [torch.randint(-2, 3, shape, generator=rng).to(dtype) for shape in shapes]
    result, (wrapper,) = run_and_get_code(
        compile_mm(fn, target), *(x.npu() for x in args)
    )
    (source,) = wrapper_kernels(wrapper).values()
    assert "T.gemm(" in source
    assert ("T.dual_copy(acc" in source) == (op in ("residual", "addmm"))
    torch.testing.assert_close(result.cpu(), fn(*args), rtol=0, atol=0)


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    "m,n,dtype",
    [
        (50, 1344, torch.float32),
        (50, 3072, torch.float32),
        (50, 3072, torch.float16),
        (68, 768, torch.float32),
        (129, 768, torch.float32),
        (65, 640, torch.bfloat16),
        (97, 688, torch.float32),
    ],
)
def test_epilogue_output_guards(m, n, dtype, target):
    check_epilogue_output_guards(m, n, dtype, target)


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    "m,n,dtype,ordinary_rhs",
    [(128, 3072, torch.float16, False), (496, 512, torch.bfloat16, True)],
)
def test_aligned_epilogue_output_guards(m, n, dtype, ordinary_rhs, target):
    check_epilogue_output_guards(m, n, dtype, target, ordinary_rhs=ordinary_rhs)


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    "m,n,tm,tn,dtype,ordinary_rhs",
    [
        (65, 96, 64, 64, torch.float32, True),  # 64 + 32 columns, one final row.
        (96, 192, 96, 96, torch.float16, False),
        (112, 160, 112, 112, torch.float16, False),
        (128, 256, 128, 128, torch.float16, False),
        (50, 3072, 64, 112, torch.float16, False),
        (50, 3072, 64, 112, torch.bfloat16, False),
        (65, 144, 64, 128, torch.float32, False),
        (64, 3072, 64, 112, torch.float16, False),
    ],
)
def test_forced_epilogue_output_guards(
    m, n, tm, tn, dtype, ordinary_rhs, target, monkeypatch
):
    from tilelang_compile_npu.codegen import matmul_tiling

    # Exercise the transfer independently of the device's automatic tiling.
    def force_tile(plan, **kwargs):
        return replace(plan, tile_m=tm, tile_n=tn, tile_k=64)

    monkeypatch.setattr(matmul_tiling, "_plan_output_tiles", force_tile)
    source = check_epilogue_output_guards(
        m, n, dtype, target, ordinary_rhs=ordinary_rhs
    )
    assert f"T.alloc_l0c(({tm}, {tn})," in source
    assert f"T.alloc_l0a(({tm}, 64)," in source
    if ordinary_rhs:
        assert "b_l1[:valid_n, :], transpose=True" in source


def check_epilogue_output_guards(m, n, dtype, target, *, ordinary_rhs=False):
    from test_matmul_epilogue import scaled_inputs, scaled_outputs, wrapper_kernels

    def ordinary(a, b, bias, residual, scale):
        return scaled_outputs(a, b.T, bias, residual, scale)

    cpu_args = scaled_inputs(m, n, dtype)
    if ordinary_rhs:
        a, weight, *rest = cpu_args
        cpu_args = (a, weight.T.contiguous(), *rest)
    fn = ordinary if ordinary_rhs else scaled_outputs
    args = tuple(x.npu() for x in cpu_args)
    expected = fn(*args)
    guards = []
    compile_kernel = compiler.compile_kernel

    def observe(source, *compile_args, **options):
        kernel = compile_kernel(source, *compile_args, **options)

        def launch(*buffers):
            guarded = list(buffers)
            for i, buf in enumerate(buffers):
                if any(buf.data_ptr() == x.data_ptr() for x in args):
                    continue
                storage = buf.new_full((buf.numel() + 128,), float("nan"))
                guarded[i] = storage[64:-64].view_as(buf)
                guards.append((storage, buf))
            kernel(*guarded)
            for storage, buf in guards:
                buf.copy_(storage[64:-64].view_as(buf))

        return launch

    with patch.object(compiler, "compile_kernel", side_effect=observe):
        actual, (wrapper,) = run_and_get_code(compile_mm(fn, target), *args)
    (source,) = wrapper_kernels(wrapper).values()
    assert "T.dual_copy(acc" in source
    assert source.count("l2_cache_ctrl=") == len(guards) == 2
    for storage, _ in guards:
        assert storage[:64].isnan().all() and storage[-64:].isnan().all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    return source


def test_compiled_mm_uses_native_fallback_for_offset(tmp_path):
    m, k, n = 32, 63, 64
    dtype = torch.float16
    a = torch.randn(m * k + 1, device="npu", dtype=dtype)[1:].view(m, k)
    assert a.is_contiguous() and a.storage_offset() == 1
    b = torch.randn(k, n, device="npu", dtype=dtype)
    expected = direct_mm(a, b)

    with patch.object(compiler, "compile_kernel") as helper:
        actual, wrappers = run_and_get_code(compile_mm(direct_mm, "ascend"), a, b)
    helper.assert_not_called()
    for index, wrapper in enumerate(wrappers):
        (tmp_path / f"wrapper_{index}.py").write_text(wrapper)
    assert any("torch.ops.aten.mm.default(" in wrapper for wrapper in wrappers)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    "m,n,k,steps,stages,inner",
    [
        (128, 1024, 3072, 24, 3, 1),
        (128, 1024, 1024, 8, 3, 1),
        (16, 768, 3072, 12, 4, 2),
        (16, 2304, 3072, 12, 4, 2),
        (32, 1024, 4096, 16, 4, 2),
        (16, 768, 3328, 13, 4, 2),
    ],
)
def test_long_bf16_projection(target, m, n, k, steps, stages, inner):
    from test_matmul_epilogue import wrapper_kernels

    rng = torch.Generator().manual_seed(81)
    x, w = (
        torch.randint(-3, 4, (rows, k), generator=rng).bfloat16() for rows in (m, n)
    )
    compiled = compile_mm(transpose_mm, target)
    result, (wrapper,) = run_and_get_code(compiled, x.npu(), w.npu())
    (source,) = wrapper_kernels(wrapper).values()
    assert "T.gemm(" in source
    if torch.npu.get_device_properties(0).cube_core_num == 28:
        assert f"T.Pipelined({steps}, num_stages={stages})" in source
        if inner > 1:
            assert f"T.unroll({inner})" in source
        else:
            assert "T.unroll(" not in source
    torch.testing.assert_close(
        result.cpu(), (x.float() @ w.float().t()).bfloat16(), rtol=0, atol=0
    )
    with torch.compiler.set_stance("fail_on_recompile"):
        x, w = (
            (torch.randn(rows, k, generator=rng) / 16).bfloat16() for rows in (m, n)
        )
        result = compiled(x.npu(), w.npu())
    torch.testing.assert_close(
        result.cpu(), (x.float() @ w.float().t()).bfloat16(), rtol=0.005, atol=0.005
    )
