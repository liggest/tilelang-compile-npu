"""Static matmul planning before and after fusion, without an NPU."""

import pytest
import torch

from tilelang_compile_npu.codegen.matmul_tiling import (
    _supports_vector_tile,
    finalize_matmul,
    plan_matmul,
)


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


def test_partial_m_allows_epilogue_but_not_prologue():
    initial = initial_plan(50, 768, 768, transpose_rhs=True)
    assert initial.supports_fp32_epilogue
    assert not any(initial.supports_prologue(slot) for slot in (0, 1))
    plan = finalize_matmul(initial, epilogue=True)
    assert (plan.tile_m, plan.tile_n, plan.blocks) == (64, 32, 24)
    with pytest.raises(NotImplementedError, match="prologue tile"):
        finalize_matmul(initial, prologue_slots={0})


def test_fp32_prologue_requires_enough_rows_per_operand():
    initial = initial_plan(32, 16, 512, transpose_rhs=True)
    assert initial.supports_prologue(0)
    assert not initial.supports_prologue(1)


def test_vector_tile_requires_both_compatible_copy_and_static_row_width():
    assert _supports_vector_tile(64, 64, 128)
    assert not _supports_vector_tile(48, 64, 128)  # PTO source stride
    assert not _supports_vector_tile(64, 48, 96)  # Last UB row needs padding
    assert not _supports_vector_tile(64, 64, 96)  # Second tile needs a shorter mask


def test_single_padded_n_tile_keeps_static_valid_width():
    plan = finalize_matmul(initial_plan(32, 24, 128), epilogue=True)
    assert plan.tiles_n == 1 and plan.tile_n == 32


def test_pto_dual_copy_guard_applies_when_tile_search_is_skipped():
    # A small K skips the search. A full N tile can split into two, but a
    # padded one cannot shrink without introducing a variable-width tail.
    full = initial_plan(16, 32, 64)
    assert full.tile_n == 32
    assert finalize_matmul(full, epilogue=True).tile_n == 16
    padded = initial_plan(16, 24, 64)
    assert padded.tile_n == 32
    assert not padded.supports_fp32_epilogue
