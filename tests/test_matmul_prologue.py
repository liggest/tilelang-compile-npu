"""Native RHS LoopBody fusion and the two-AIV to Cube handoff."""

import ast
import os
from unittest.mock import patch

import pytest
import torch
from test_matmul_epilogue import lower_kernel_source, wrapper_kernels
from test_matmul_epilogue import offline_codegen as offline_codegen
from torch._inductor import config
from torch._inductor.codecache import PyCodeCache
from torch._inductor.loop_body import LoopBody
from torch._inductor.scheduler import Scheduler
from torch._inductor.utils import run_and_get_code

import tilelang_compile_npu as tlcn
from tilelang_compile_npu import compiler
from tilelang_compile_npu.scheduling import TileLangScheduling


def scaled_mm(x, weight, scale):
    return torch.mm(x, (weight * scale).T)


def escaped_rhs(x, weight, scale):
    rhs = weight * scale
    return torch.mm(x, rhs.T), rhs


def unsupported_add(x, weight, scale):
    return torch.mm(x, (weight + scale).T)


def inputs(k, m=32):
    rng = torch.Generator().manual_seed(43)
    x = (torch.randint(-15, 16, (m, k), generator=rng) / 32).bfloat16()
    weight = (torch.randint(-63, 64, (32, k), generator=rng) / 128).bfloat16()
    scale = (torch.randint(-113, 114, (k,), generator=rng) / 64).bfloat16()
    # A halfway BF16 product, followed by cancellation after rounding.
    x[0, :] = 0
    x[0, :2] = torch.tensor([1.0, -1.0])
    weight[0, :2] = torch.tensor([1.5, 1.515625])
    scale[:2] = torch.tensor([1.0078125, 1.0])
    return x, weight, scale


def check_reference(args):
    x, weight, scale = args
    wide_rhs = weight.float() * scale.float()
    rhs = wide_rhs.bfloat16().float()
    expected = (x.float() @ rhs.T).bfloat16()
    torch.testing.assert_close(scaled_mm(*args), expected, rtol=0, atol=0)
    assert expected[0, 0] == 0
    assert (x.float() @ wide_rhs.T).bfloat16()[0, 0] != 0
    for start in range(0, x.shape[1], 32):
        omitted = rhs.clone()
        omitted[:, start : start + 32] = 0
        assert torch.any((x.float() @ omitted.T).bfloat16() != expected)
    return expected


def check_fused_wrapper(wrapper, k, m=32):
    ((kernel, source),) = wrapper_kernels(wrapper).items()
    call = next(
        node
        for node in ast.walk(ast.parse(wrapper))
        if isinstance(node, ast.FunctionDef) and node.name == "call"
    )
    calls = [
        node
        for node in ast.walk(call)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    (launch,) = [node for node in calls if node.func.id == kernel]
    assert len(launch.args) == 4
    (allocate,) = [node for node in calls if node.func.id.startswith("empty_strided")]
    assert ast.literal_eval(allocate.args[0]) == (m, 32)
    assert "T.MixedKernel(1)" in source
    assert f"T.Pipelined({k // 32}, num_stages=1)" in source
    rounded = source.index(', "bfloat16", mask=mask, sat=False)')
    assert source.index("T.simd.vmul(") < rounded < source.index("T.simd.vsts(")
    assert source.index("T.simd.vsts(") < source.index("T.dual_copy(scaled_ub, b_l1)")
    assert source.index("T.dual_copy(scaled_ub, b_l1)") < source.index(
        "T.gemm(a_l0, b_l0, acc, transpose_B=True, clear_accum=step == 0)"
    )
    return source


@pytest.mark.parametrize("k", [96, 64])
def test_matmul_prologue_source(k, offline_codegen, monkeypatch, tmp_path):
    args = inputs(k)
    check_reference(args)
    native_check = Scheduler.check_prologue_fusion_heuristics_fusable
    codegen_template = TileLangScheduling.codegen_template
    vetoes = []

    def observe(scheduling, template_node, epilogue_nodes, prologue_nodes):
        assert not epilogue_nodes
        (producer,) = prologue_nodes
        assert isinstance(producer._body, LoopBody)
        assert "ops.mul(" in producer._body.debug_str()
        assert not native_check(
            scheduling.scheduler,
            producer,
            template_node,
            lambda reason, *args: vetoes.append(reason),
        )
        return codegen_template(
            scheduling, template_node, epilogue_nodes, prologue_nodes
        )

    monkeypatch.setattr(TileLangScheduling, "codegen_template", observe)
    sources = []
    for target in ("ascend", "pto"):
        wrapper = offline_codegen(scaled_mm, args, target)
        (tmp_path / f"{target}-wrapper.py").write_text(wrapper)
        source = check_fused_wrapper(wrapper, k)
        sources.append(source)
        code = lower_kernel_source(PyCodeCache.load(source).main, target)
        if target == "ascend":
            (tmp_path / "ascend.cpp").write_text(code)
            assert code.count("asc_copy_ub2l1(") == 2
            assert "asc_sync_intra_wait(PIPE_MTE1, 1)" in code
            assert "asc_sync_intra_wait(PIPE_MTE1, 17)" in code
            assert "asc_copy_l0c2gm(" in code and "asc_copy_ub2gm" not in code
        else:
            mlir = PyCodeCache.load(code).main_kernel.compile().mlir_text()
            (tmp_path / "pto.mlir").write_text(mlir)
            assert mlir.count("pto.mte_ub_l1 ") == 2
            assert "pto.wait_intra_block <PIPE_MTE1>, 1" in mlir
            assert "pto.wait_intra_block <PIPE_MTE1>, 17" in mlir
            assert "pto.mad " in mlir and "pto.mte_l0c_gm " in mlir
            assert "pto.mte_ub_gm " not in mlir
    assert sources[0] == sources[1]
    (tmp_path / "frontend.py").write_text(sources[0])
    assert (
        vetoes
        == [
            "prologue fusion that must be upcast to fp32 not profitable for low precision templates"
        ]
        * 2
    )


@pytest.mark.parametrize("case", ["escape", "add", "dense-scale", "disabled"])
def test_matmul_prologue_split_source(case, offline_codegen):
    args = inputs(96)
    if case == "dense-scale":
        args = (*args[:2], args[2].expand_as(args[1]).clone())
    fn = {"escape": escaped_rhs, "add": unsupported_add}.get(case, scaled_mm)
    with config.patch(prologue_fusion=case != "disabled"):
        wrapper = offline_codegen(fn, args, "ascend")
    pointwise, cube = wrapper_kernels(wrapper).values()
    assert "T.SimdVF(" in pointwise and "T.gemm(" in cube
    assert "T.MixedKernel(" not in wrapper


@pytest.mark.npu
@pytest.mark.skipif(os.getenv("TLCN_RUN_NPU") != "1", reason="requires NPU opt-in")
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    ("fn", "k"),
    [(scaled_mm, 96), (scaled_mm, 64), (escaped_rhs, 96), (unsupported_add, 96)],
)
def test_compiled_matmul_prologue(fn, k, target, monkeypatch, tmp_path):
    tlcn.install()
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    actual_compile = compiler.compile_kernel
    launches = []

    def observe(source, *compile_args, **options):
        kernel = actual_compile(source, *compile_args, **options)

        def launch(*args):
            launches.append((source, args))
            return kernel(*args)

        return launch

    cpu_args = inputs(k)
    expected = check_reference(cpu_args) if fn is scaled_mm else fn(*cpu_args)
    compiled = torch.compile(
        fn,
        fullgraph=True,
        options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
    )
    with config.patch(force_disable_caches=True), torch.inference_mode():
        args = tuple(arg.to("npu:0") for arg in cpu_args)
        with patch.object(compiler, "compile_kernel", side_effect=observe):
            actual, (wrapper,) = run_and_get_code(compiled, *args)
    (tmp_path / "wrapper.py").write_text(wrapper)
    result = (
        tuple(tensor.cpu() for tensor in actual)
        if isinstance(actual, tuple)
        else actual.cpu()
    )
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    if fn is scaled_mm:
        ((source, (x, weight, scale, output)),) = launches
        assert source == check_fused_wrapper(wrapper, k)
        assert x.data_ptr() == args[0].data_ptr()
        assert weight is args[1] and scale is args[2] and output is actual
    else:
        ((pointwise, pointwise_args), (cube, cube_args)) = launches
        assert "T.SimdVF(" in pointwise and "T.gemm(" in cube
        assert "T.MixedKernel(" not in wrapper
        assert pointwise_args[-1].data_ptr() == cube_args[1].data_ptr()
        if fn is escaped_rhs:
            assert pointwise_args[-1] is actual[1]
