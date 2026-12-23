"""Cube buffering across output tiles or successive steps of a reduction."""

import pytest
import torch
from test_matmul_epilogue import offline_codegen as offline_codegen
from test_matmul_epilogue import wrapper_kernels
from torch._inductor.codecache import PyCodeCache

from tilelang_compile_npu.codegen.matmul import matmul_source, plan_matmul


@pytest.mark.parametrize("op", ["mm", "addmm", "bmm"])
def test_k_pipeline_keeps_one_accumulator(offline_codegen, op):
    shape = (5,) if op == "bmm" else ()
    a = torch.empty(*shape, 32, 1024)
    b = torch.empty(*shape, 1024, 32)
    args = (torch.empty(32), a, b) if op == "addmm" else (a, b)
    (source,) = wrapper_kernels(
        offline_codegen(getattr(torch, op), args, "pto")
    ).values()
    assert "for step in T.Pipelined(4, num_stages=2)" in source
    assert "clear_accum=step == 0" in source
    assert "T.annotate_buffer_versions({a_l1: 2, b_l1: 2, a_l0: 2, b_l0: 2})" in source
    assert source.count("T.Pipelined(") == 1
    assert ("T.dual_copy(acc" in source) == (op == "addmm")


@pytest.mark.parametrize("op,tiles", [("mm", 128), ("addmm", 256)])
def test_output_pipeline_versions_accumulator(offline_codegen, op, tiles):
    a, b = torch.empty(512, 32), torch.empty(32, 512)
    args = (torch.empty(512), a, b) if op == "addmm" else (a, b)
    (source,) = wrapper_kernels(
        offline_codegen(getattr(torch, op), args, "ascend")
    ).values()
    assert (
        f"for iteration in T.Pipelined(({tiles + 27} - bx) // 28, num_stages=2)"
        in source
    )
    assert "acc: 2" in source and "clear_accum=True" in source
    assert ("T.dual_copy(acc" in source) == (op == "addmm")


@pytest.mark.parametrize("op", ["mm", "bmm"])
def test_cube_pipeline_trims_k_to_fit_two_l0_tiles(offline_codegen, op):
    shape = (3,) if op == "bmm" else ()
    args = (torch.empty(*shape, 32, 513), torch.empty(*shape, 513, 64))
    (source,) = wrapper_kernels(
        offline_codegen(getattr(torch, op), args, "pto")
    ).values()
    assert "b_l0 = T.alloc_l0b((64, 128)" in source
    assert "for step in T.Pipelined(5, num_stages=2)" in source
    assert "valid_k = T.min(513 - kk, 128)" in source
    assert "acc: " not in source


@pytest.mark.parametrize(
    "batch,n,k,dtype,stages",
    [
        (15, 16, 13, torch.float32, 1),
        (16, 16, 13, torch.float32, 2),
        (39, 16, 13, torch.float32, 2),  # One block still has only four tiles.
        (40, 16, 13, torch.float32, 3),
        (56, 16, 13, torch.float32, 4),
        (96, 16, 13, torch.bfloat16, 4),
        (96, 32, 13, torch.float32, 4),
        (96, 16, 17, torch.float32, 4),  # 4 KiB after K alignment.
        (96, 16, 33, torch.float32, 2),
        (96, 16, 33, torch.bfloat16, 4),
        (96, 64, 129, torch.float32, 1),
        (96, 64, 129, torch.bfloat16, 2),
    ],
)
def test_bmm_depth_uses_shortest_block_and_aligned_tiles(batch, n, k, dtype, stages):
    plan = plan_matmul(
        (batch, 8, k),
        (batch, k, n),
        lhs_stride=(8 * k, k, 1),
        rhs_stride=(k * n, n, 1),
        dtype=dtype,
        max_blocks=8,
    )
    source = matmul_source(plan)
    if stages == 1:
        assert "T.Pipelined(" not in source
        assert "T.annotate_buffer_versions" not in source
    else:
        assert f"num_stages={stages}" in source
        assert "for step in " not in source


@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_deep_bmm_lowering(offline_codegen, target):
    from tilelang.engine.lower import lower

    fn, args = torch.bmm, (torch.empty(256, 14, 13), torch.empty(256, 13, 15))
    versions = "a_l1: 4, b_l1: 4, a_l0: 4, b_l0: 4, acc: 4"
    stages = 4
    ((_, source),) = wrapper_kernels(offline_codegen(fn, args, target)).items()
    assert f"T.annotate_buffer_versions({{{versions}}})" in source
    assert f"T.Pipelined((283 - bx) // 28, num_stages={stages})" in source
    assert "if tile <" not in source
    code = lower(
        PyCodeCache.load(source).main,
        target=target,
        enable_host_codegen=False,
        enable_device_compile=False,
    ).kernel_source
    if target == "ascend":
        assert "asc_mmad(" in code
    else:
        assert "pto.mad " in PyCodeCache.load(code).main_kernel.compile().mlir_text()
