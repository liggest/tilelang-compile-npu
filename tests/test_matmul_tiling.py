"""Static matmul planning before and after fusion, without an NPU."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import cann_cann
import pytest
import torch

from tilelang_compile_npu.codegen.matmul_tiling import (
    finalize_matmul,
    plan_matmul,
)
from tilelang_compile_npu.codegen.resources import CubeCapacity, cube_capacity


def initial_plan(m, n, k, *, cores=28, transpose_rhs=False, dtype=torch.float32):
    plan = plan_matmul(
        (m, k),
        (k, n),
        lhs_stride=(k, 1),
        rhs_stride=(1, k) if transpose_rhs else (n, 1),
        dtype=dtype,
        max_blocks=cores,
    )
    assert plan is not None
    return plan


def test_cube_capacity_uses_only_the_target_soc():
    with patch.object(cann_cann, "platform_config") as query:
        assert cube_capacity("") == CubeCapacity()
        query.assert_not_called()
        query.return_value.ai_core_spec = SimpleNamespace(
            l0_a_size=32768, l0_b_size=65536, l0_c_size=131072, l1_size=1048576
        )
        assert cube_capacity("target") == CubeCapacity(32768, 65536, 131072, 1048576)
        query.assert_called_once_with(npu_name="target")


def test_cube_capacity_keeps_available_limits_when_others_are_missing():
    with patch.object(cann_cann, "platform_config") as query:
        query.return_value.ai_core_spec = SimpleNamespace(
            l0_a_size=None, l0_b_size=-1, l0_c_size=131072, l1_size=0
        )
        assert cube_capacity("partial") == CubeCapacity(l0c_bytes=131072)
        query.side_effect = cann_cann.PlatformConfigNotFoundError()
        assert cube_capacity("unknown") == CubeCapacity()


@pytest.mark.parametrize("a,b,tk", [(32768, 65536, 128), (65536, 32768, 64)])
def test_l0_capacity_follows_each_operand(a, b, tk):
    initial = initial_plan(32, 64, 1024)
    cube = CubeCapacity(l0a_bytes=a, l0b_bytes=b)
    plan = finalize_matmul(replace(initial, cube=cube))
    assert (plan.tile_k, plan.stages) == (tk, 2)


def test_l0c_rotates_for_outputs_but_not_k_steps():
    cube = CubeCapacity(l0c_bytes=32 * 64 * 4)
    outputs = initial_plan(512, 512, 32)
    assert finalize_matmul(outputs).stages == 2
    assert finalize_matmul(replace(outputs, cube=cube)).stages == 1
    reduction = initial_plan(32, 64, 1024)
    assert finalize_matmul(replace(reduction, cube=cube)).stages == 2
    with pytest.raises(NotImplementedError, match="Cube memory"):
        finalize_matmul(replace(reduction, cube=CubeCapacity(l0c_bytes=8191)))


def test_fused_output_search_respects_l1_and_accumulator_capacity():
    initial = initial_plan(128, 3072, 1024, dtype=torch.bfloat16)
    for cube in (CubeCapacity(l1_bytes=65536), CubeCapacity(l0c_bytes=16384)):
        plan = finalize_matmul(replace(initial, cube=cube), epilogue=True)
        inputs = (plan.tile_m + plan.tile_n) * plan.tile_k * plan.dtype.itemsize
        assert inputs * plan.stages <= cube.l1_bytes
        assert plan.tile_m * plan.tile_n * 4 <= cube.l0c_bytes


@pytest.mark.parametrize(
    "cores,tn,blocks", [(24, 128, 24), (28, 112, 28), (32, 96, 32), (36, 96, 32)]
)
def test_output_tiles_follow_device_capacity(cores, tn, blocks):
    plan = finalize_matmul(initial_plan(50, 3072, 768, cores=cores))
    assert (plan.tile_m, plan.tile_n, plan.blocks) == (64, tn, blocks)
    assert plan.max_blocks == cores


@pytest.mark.parametrize(
    "m,n,k,transpose",
    [(32, 64, 1024, False), (64, 64, 1024, True), (128, 1024, 513, True)],
)
def test_projection_keeps_original_output_tiles(m, n, k, transpose):
    initial = initial_plan(m, n, k, transpose_rhs=transpose)
    plan = finalize_matmul(initial)
    assert (plan.tile_m, plan.tile_n, plan.blocks) == (
        initial.tile_m,
        initial.tile_n,
        initial.blocks,
    )


def test_plan_records_actual_k_and_stages_after_fusion():
    initial = initial_plan(32, 64, 1024, transpose_rhs=True)
    cube = finalize_matmul(initial)
    post = finalize_matmul(initial, epilogue=True)
    pre = finalize_matmul(initial, prologue_slots={1})
    assert (cube.tile_n, cube.tile_k, cube.stages, cube.blocks) == (64, 128, 2, 1)
    assert (post.tile_n, post.tile_k, post.stages, post.blocks) == (32, 256, 2, 2)
    assert (pre.tile_n, pre.tile_k, pre.stages, pre.blocks) == (32, 32, 1, 2)
    assert (initial.tile_n, initial.tile_k, initial.stages, initial.blocks) == (
        64,
        256,
        None,
        1,
    )


@pytest.mark.parametrize("cores,tm,tn", [(28, 48, 96), (32, 48, 80), (36, 48, 64)])
def test_tail_rows_use_device_capacity(cores, tm, tn):
    plan = finalize_matmul(initial_plan(129, 768, 768, cores=cores))
    assert (plan.tile_m, plan.tile_n) == (tm, tn)
    assert plan.has_m_tail and plan.tiles_m == 3
    assert plan.tile_count == plan.blocks


def test_wide_row_bias_uses_one_mad():
    plan = finalize_matmul(
        initial_plan(512, 512, 512, dtype=torch.bfloat16),
        epilogue=True,
        row_bias_addmm=True,
    )
    assert (plan.tile_m, plan.tile_n, plan.tile_k, plan.stages) == (64, 64, 512, 1)


@pytest.mark.parametrize(
    "cores,n,k,tn,tiles,stages",
    [
        (28, 3072, 1024, 128, 48, 2),
        (32, 3072, 1024, 96, 64, 2),
        (28, 1024, 3072, 80, 26, 3),
        (32, 1024, 3072, 64, 32, 3),
    ],
)
def test_fused_bf16_projection_balances_output_waves(cores, n, k, tn, tiles, stages):
    initial = initial_plan(
        128, n, k, cores=cores, transpose_rhs=True, dtype=torch.bfloat16
    )
    plan = finalize_matmul(initial, epilogue=True)
    assert (plan.tile_m, plan.tile_n, plan.tile_k) == (64, tn, 128)
    assert (plan.tile_count, plan.stages, plan.l1_k) == (tiles, stages, None)
    assert plan.has_n_tail == (n % tn != 0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("n,tiles", [(3072, 48), (4096, 64)])
def test_repeated_vector_handoffs_favor_full_tiles(dtype, transpose, n, tiles):
    initial = initial_plan(128, n, 768, transpose_rhs=transpose, dtype=dtype)
    plan = finalize_matmul(initial, epilogue=True)
    assert (plan.tile_m, plan.tile_n, plan.tile_count) == (64, 128, tiles)
    assert plan.has_full_output_tiles
    assert plan.tile_k == (64 if dtype == torch.float32 else 128)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("steps,tn", [(4, 128), (8, 128), (16, 112)])
def test_clipping_cost_is_amortized_over_k_steps(dtype, steps, tn):
    tk = 64 if dtype == torch.float32 else 128
    initial = initial_plan(128, 3072, steps * tk, transpose_rhs=True, dtype=dtype)
    plan = finalize_matmul(initial, epilogue=True)
    assert (plan.tile_m, plan.tile_n, plan.tile_k) == (64, tn, tk)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("transpose", [False, True])
def test_single_wave_epilogue_rotates_only_k_operands(dtype, transpose):
    initial = initial_plan(128, 1024, 3072, transpose_rhs=transpose, dtype=dtype)
    plan = finalize_matmul(initial, epilogue=True)
    assert (plan.tile_m, plan.tile_n, plan.tile_k) == (64, 80, 128)
    assert plan.stages == 3 and plan.l1_k is None


def test_epilogue_with_partial_k_keeps_default_tile():
    initial = initial_plan(128, 3072, 1040, transpose_rhs=True, dtype=torch.bfloat16)
    plan = finalize_matmul(initial, epilogue=True)
    assert (plan.tile_m, plan.tile_n, plan.tile_k) == (32, 32, initial.tile_k)


@pytest.mark.parametrize("n,tn,stages", [(1024, 80, 3), (3072, 112, 2)])
def test_bias_seed_shares_l0_with_rotating_operands(n, tn, stages):
    initial = initial_plan(128, n, 3072, transpose_rhs=True, dtype=torch.bfloat16)
    plan = finalize_matmul(replace(initial, initialize_bias=True), epilogue=True)
    assert (plan.tile_m, plan.tile_n, plan.tile_k, plan.stages) == (64, tn, 128, stages)
    assert max(plan.tile_m, plan.tile_n) * (stages * plan.tile_k + 16) * 2 <= 65536


def test_partial_m_can_feed_both_vector_stages():
    initial = initial_plan(50, 768, 768, transpose_rhs=True)
    assert initial.supports_epilogue
    assert all(initial.supports_prologue(slot) for slot in (0, 1))
    plan = finalize_matmul(initial, epilogue=True)
    assert (plan.tile_m, plan.tile_n, plan.blocks) == (64, 32, 24)
    mixed = finalize_matmul(initial, prologue_slots={0, 1}, epilogue=True)
    assert mixed.tile_m in (32, 64) and mixed.tile_n in (32, 64)
    assert mixed.l1_k is None and mixed.stages == 1


def test_fp32_prologue_requires_enough_rows_per_operand():
    initial = initial_plan(32, 16, 512, transpose_rhs=True)
    assert initial.supports_prologue(0)
    assert not initial.supports_prologue(1)
    initial = initial_plan(16, 32, 64, transpose_rhs=True)
    assert not initial.supports_prologue(0)
    assert initial.supports_prologue(1)
    mixed = finalize_matmul(initial, prologue_slots={1}, epilogue=True)
    assert (mixed.tile_m, mixed.tile_n) == (16, 32)
    with pytest.raises(NotImplementedError, match="prologue tile"):
        finalize_matmul(initial, prologue_slots={0, 1})


@pytest.mark.parametrize("cores", [28, 32, 36])
@pytest.mark.parametrize("m,n,k", [(16, 16, 13), (48, 768, 768)])
def test_fp32_ordinary_rhs_splits_k_independently_of_m_and_n(cores, m, n, k):
    initial = initial_plan(m, n, k, cores=cores)
    assert initial.tile_m == 16 and initial.supports_prologue(1)
    cube = finalize_matmul(initial)
    mixed = finalize_matmul(initial, prologue_slots={1})
    assert mixed.tile_k == 32
    assert initial.stages is None and finalize_matmul(initial) == cube


@pytest.mark.parametrize("cores", [28, 32, 36])
@pytest.mark.parametrize("m,n", [(50, 768), (50, 1344), (129, 768), (50, 3072)])
def test_epilogue_keeps_cube_tiles(m, n, cores):
    initial = initial_plan(m, n, 768, cores=cores, transpose_rhs=True)
    cube = finalize_matmul(initial)
    assert finalize_matmul(initial, epilogue=True) == cube
    assert initial.stages is None


def test_single_padded_n_tile_keeps_static_valid_width():
    plan = finalize_matmul(initial_plan(32, 24, 128), epilogue=True)
    assert plan.tiles_n == 1 and plan.tile_n == 32


def test_small_k_preserves_default_width_and_single_padded_tile_fallback():
    full = initial_plan(16, 32, 64)
    assert full.tile_n == 32
    assert finalize_matmul(full, epilogue=True).tile_n == 16
    padded = initial_plan(16, 24, 64)
    assert padded.tile_n == 32
    assert not padded.supports_epilogue


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_padded_n_only_fuses_with_a_single_fixed_width(dtype):
    single = initial_plan(50, 55, 512, dtype=dtype)
    single = finalize_matmul(single, epilogue=True)
    assert single.tile_n == 64 and single.tiles_n == 1
    multi = initial_plan(65, 77, 257, dtype=dtype)
    assert finalize_matmul(multi).tiles_n == 2
    assert not multi.supports_epilogue
    with pytest.raises(NotImplementedError, match="epilogue tile"):
        finalize_matmul(multi, epilogue=True)
    pre = finalize_matmul(multi, prologue_slots={0, 1})
    assert pre.has_n_tail and pre.stages == 1


@pytest.mark.parametrize("cores", [28, 32, 36])
@pytest.mark.parametrize("slots", [{0}, {1}, {0, 1}])
def test_input_tiles_balance_producer_reuse(cores, slots):
    initial = initial_plan(
        128, 256, 512, cores=cores, transpose_rhs=True, dtype=torch.bfloat16
    )
    cube = finalize_matmul(initial)
    mixed = finalize_matmul(initial, prologue_slots=slots, epilogue=True)
    assert mixed.tile_count <= cores
    assert mixed.tile_m in (16, 32, 64) and mixed.tile_n in (16, 32, 64)
    if slots == {0}:
        assert mixed.tile_n >= mixed.tile_m
    elif slots == {1}:
        assert mixed.tile_m >= mixed.tile_n
    assert mixed.l1_k is None and finalize_matmul(initial) == cube


def test_producer_never_splits_nz_at_row_24():
    initial = initial_plan(33, 64, 63, transpose_rhs=True)
    assert initial.tile_m == 48
    pre = finalize_matmul(initial, prologue_slots={0})
    assert pre.tile_m == 32 and pre.has_m_tail
    assert pre.tile_k == 32 and pre.stages == 1


@pytest.mark.parametrize(
    "m,k,tk,stages",
    [
        (128, 512, 64, 2),
        (128, 320, 64, 2),
        (128, 257, 64, 1),
        (128, 511, 64, 1),
        (128, 513, 64, 2),
        (128, 1023, 64, 2),
        (129, 512, 64, 1),
        (127, 1023, 64, 1),
        (127, 257, 64, 1),
        (128, 255, 32, 1),
    ],
)
def test_prologue_k_pipeline_requires_full_output_tiles(m, k, tk, stages):
    initial = initial_plan(m, 256, k, transpose_rhs=True, dtype=torch.bfloat16)
    plan = finalize_matmul(initial, prologue_slots={0, 1}, epilogue=True)
    assert (plan.tile_k, plan.stages, plan.l1_k) == (tk, stages, None)
