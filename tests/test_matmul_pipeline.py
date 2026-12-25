"""Cube buffering across output tiles or successive steps of a reduction."""

from unittest.mock import patch

import pytest
import torch
from test_bmm import gram
from test_matmul_epilogue import lower_kernel_source, wrapper_kernels
from test_matmul_epilogue import offline_codegen as offline_codegen
from torch._inductor.codecache import PyCodeCache

from tilelang_compile_npu.codegen.matmul import matmul_source
from tilelang_compile_npu.codegen.matmul_tiling import finalize_matmul, plan_matmul
from tilelang_compile_npu.codegen.resources import CubeCapacity


def test_fusion_and_emission_share_target_cube_capacity(offline_codegen):
    def graph(a, b):
        return (a @ b).relu()

    args = (torch.empty(512, 32), torch.empty(32, 512))
    capacity = CubeCapacity(l0c_bytes=32 * 32 * 4)
    sources = []
    for target in ("ascend", "pto"):
        with patch(
            "tilelang_compile_npu.lowering.matmul.cube_capacity", return_value=capacity
        ) as query:
            (source,) = wrapper_kernels(offline_codegen(graph, args, target)).values()
        query.assert_called_once_with("Ascend950DT")
        assert "T.dual_copy(acc" in source
        assert "T.Pipelined(" not in source
        sources.append(source)
    assert sources[0] == sources[1]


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


@pytest.mark.parametrize("op", ["mm", "addmm", "bmm"])
@pytest.mark.parametrize("shared,stages", [(False, 2), (True, 4)])
def test_long_k_pipeline_counts_actual_loads(offline_codegen, op, shared, stages):
    def fn(a, b, bias):
        rhs = (a if shared else b).transpose(-1, -2)
        if op == "addmm":
            return torch.addmm(bias, a, rhs)
        return getattr(torch, op)(a, rhs)

    shape = (3,) if op == "bmm" else ()
    a = torch.empty(*shape, 32, 2048, dtype=torch.bfloat16)
    args = (a, torch.empty_like(a), torch.empty(32, dtype=a.dtype))
    (source,) = wrapper_kernels(offline_codegen(fn, args, "ascend")).values()
    assert f"for step in T.Pipelined(8, num_stages={stages})" in source
    assert ("b_l1" not in source) == shared
    assert "acc: " not in source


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
    plan = finalize_matmul(plan)
    assert plan.stages == stages
    source = matmul_source(plan)
    if stages == 1:
        assert "T.Pipelined(" not in source
        assert "T.annotate_buffer_versions" not in source
    else:
        assert f"num_stages={stages}" in source
        assert "for step in " not in source


@pytest.mark.parametrize("batch,stages", [(88, 6), (104, 7), (120, 8), (241, 8)])
def test_shared_bmm_uses_one_event_per_stage(batch, stages):
    plan = plan_matmul(
        (batch, 16, 32),
        (batch, 32, 16),
        lhs_stride=(512, 32, 1),
        rhs_stride=(512, 1, 32),
        dtype=torch.float32,
        max_blocks=8,
        same_storage=True,
    )
    plan = finalize_matmul(plan)
    assert plan.stages == stages
    source = matmul_source(plan)
    assert f"num_stages={stages}" in source
    assert "b_l1" not in source


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("shared", [False, True])
def test_deep_bmm_lowering(offline_codegen, shared, target):
    from tilelang.engine.lower import lower

    if shared:
        fn, args = gram, (torch.empty(256, 5, 16),)
        versions = "a_l1: 5, a_l0: 5, b_l0: 5, acc: 5"
        stages = 5
    else:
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


@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_long_bf16_projection_uses_three_stages(offline_codegen, target):
    a = torch.empty(128, 3072, dtype=torch.bfloat16)
    weight = torch.empty(1024, 3072, dtype=torch.bfloat16)
    (src,) = wrapper_kernels(
        offline_codegen(lambda x, w: torch.mm(x, w.t()), (a, weight), target)
    ).values()
    assert "T.Pipelined(24, num_stages=3)" in src
    assert "a_l1: 3, b_l1: 3, a_l0: 3, b_l0: 3" in src
    assert "T.Kernel(26)" in src and "T.unroll(" not in src


@pytest.mark.parametrize(
    "m,n,k,tr,stages",
    [
        (160, 896, 512, True, 2),  # Too short to amortize a third stage
        (128, 1024, 896, True, 2),
        (128, 1024, 1024, True, 3),
        (128, 1024, 1920, True, 3),  # 15 steps
        (128, 1024, 2048, True, 3),
        (128, 1024, 4096, True, 3),
        (128, 1024, 3072, False, 2),
        (128, 3072, 3072, True, 2),  # Two L0 versions fit
        (512, 1024, 3072, True, 2),  # More than one wave
    ],
)
def test_long_bf16_pipeline_limits(m, n, k, tr, stages):
    initial = plan_matmul(
        (m, k),
        (k, n),
        lhs_stride=(k, 1),
        rhs_stride=(1, k) if tr else (n, 1),
        dtype=torch.bfloat16,
        max_blocks=28,
    )
    plan = finalize_matmul(initial)
    assert plan.stages == stages
    assert plan.stages * plan.tile_k * max(plan.tile_m, plan.tile_n) * 2 <= 65536
    assert plan.l1_k is None


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    "m,n,k,tk,width,stages",
    [
        (16, 768, 3072, 128, 256, 4),
        (16, 2304, 3072, 128, 256, 4),  # Uneven second wave
        (32, 1024, 4096, 128, 256, 4),
        (16, 768, 3328, 128, 256, 4),
    ],
)
def test_bf16_projection_lowering(offline_codegen, target, m, n, k, tk, width, stages):
    a = torch.empty(m, k, dtype=torch.bfloat16)
    w = torch.empty(n, k, dtype=torch.bfloat16)
    (src,) = wrapper_kernels(
        offline_codegen(lambda x, w: torch.mm(x, w.t()), (a, w), target)
    ).values()
    ratio = width // tk
    assert f"b_l1 = T.alloc_l1((64, {width})" in src
    assert f"b_l0 = T.alloc_l0b((64, {tk})" in src
    assert f"T.Pipelined({k // width}, num_stages={stages})" in src
    assert f"T.unroll({ratio})" in src
    assert f"clear_accum=step * {ratio} + inner == 0" in src
    assert "acc: " not in src
    code = lower_kernel_source(PyCodeCache.load(src).main, target)
    if target == "ascend":
        assert "asc_mmad(" in code and f", {m}, {tk}, 64," in code
    else:
        ir = PyCodeCache.load(code).main_kernel.compile().mlir_text()
        assert "pto.mad " in ir and "pto.mad_acc " in ir


@pytest.mark.parametrize("cores", [28, 32, 36])
@pytest.mark.parametrize(
    "m,n,k,tr,schedule",
    [
        (16, 768, 3072, True, (128, 256, 4)),
        (16, 1024, 4096, True, (128, 256, 4)),
        (32, 768, 3072, True, (128, 256, 4)),
        (32, 1024, 4096, True, (128, 256, 4)),
        (16, 512, 2048, True, (128, 256, 4)),
        (16, 768, 3328, True, (128, 256, 4)),
        (16, 768, 1792, True, (256, None, 2)),
        (16, 769, 3072, True, (256, None, 2)),
        (16, 768, 3072, False, (256, None, 2)),
        (16, 4032, 4096, True, (128, 256, 4)),
        (64, 768, 3072, True, (256, None, 2)),
    ],
)
def test_bf16_l1_transfer_limits(m, n, k, tr, schedule, cores):
    initial = plan_matmul(
        (m, k),
        (k, n),
        lhs_stride=(k, 1),
        rhs_stride=(1, k) if tr else (n, 1),
        dtype=torch.bfloat16,
        max_blocks=cores,
    )
    plan = finalize_matmul(initial)
    assert (plan.tile_k, plan.l1_k, plan.stages) == schedule
    if plan.l1_k:
        assert k % plan.l1_k == plan.l1_k % plan.tile_k == 0
        assert plan.l1_k * (plan.tile_m + plan.tile_n) * 2 * plan.stages <= 512 * 1024
        assert plan.tile_k * max(plan.tile_m, plan.tile_n) * 2 * plan.stages <= 65536
        assert finalize_matmul(initial, epilogue=True).l1_k is None
        assert finalize_matmul(initial, prologue_slots=(0,)).l1_k is None


@pytest.mark.parametrize(
    "dtype,batched",
    [(torch.float16, False), (torch.float32, False), (torch.bfloat16, True)],
)
def test_projection_schedule_leaves_other_cube_paths_unchanged(dtype, batched):
    batch = (1,) if batched else ()
    m, n, k = 16, 768, 3072
    plan = finalize_matmul(
        plan_matmul(
            (*batch, m, k),
            (*batch, k, n),
            lhs_stride=(m * k, k, 1) if batched else (k, 1),
            rhs_stride=(n * k, 1, k) if batched else (1, k),
            dtype=dtype,
            max_blocks=28,
        )
    )
    assert plan.l1_k is None and plan.stages == 2
    assert plan.tile_k == (128 if dtype == torch.float32 else 256)


@pytest.mark.parametrize("cores,stages", [(28, 3), (32, 3), (36, 2)])
def test_projection_follows_device_output_tiling(cores, stages):
    # On 36 cores this shape retains the smaller, multi-wave output tiles.
    plan = finalize_matmul(
        plan_matmul(
            (128, 1024),
            (1024, 1024),
            lhs_stride=(1024, 1),
            rhs_stride=(1, 1024),
            dtype=torch.bfloat16,
            max_blocks=cores,
        )
    )
    assert plan.stages == stages
    assert (plan.tile_count <= cores) == (stages == 3)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("batched", [False, True])
def test_non_aligned_mnk_has_identical_target_source(offline_codegen, dtype, batched):
    batch = (3,) if batched else ()
    op = torch.bmm if batched else torch.mm
    args = (
        torch.empty(*batch, 65, 257, dtype=dtype),
        torch.empty(*batch, 257, 77, dtype=dtype),
    )
    sources = []
    for target in ("ascend", "pto"):
        (source,) = wrapper_kernels(offline_codegen(op, args, target)).values()
        assert "valid_m = T.min(65 - row, 64)" in source
        assert "valid_n = T.min(77 - col, 64)" in source
        assert "valid_k = T.min(257 - kk," in source
        assert "T.fill(b_l1[valid_n:64, :], 0)" in source
        assert "T.copy(acc[:valid_m, :valid_n]" in source
        sources.append(source)
    assert sources[0] == sources[1]
