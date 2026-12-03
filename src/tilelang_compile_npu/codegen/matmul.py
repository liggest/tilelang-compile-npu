"""Plan a static dense matrix multiply and emit its TileLang Cube source."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import sympy
import torch


@dataclass(frozen=True)
class MatmulPlan:
    m: int
    n: int
    k: int
    dtype: torch.dtype
    rhs_transposed: bool
    tile_m: int
    tile_n: int
    tile_k: int
    blocks: int

    @property
    def rhs_storage_shape(self) -> tuple[int, int]:
        """Shape of the contiguous RHS tensor passed to the generated kernel."""
        return (self.n, self.k) if self.rhs_transposed else (self.k, self.n)


def plan_matmul(
    lhs_shape: Sequence[int],
    rhs_shape: Sequence[int],
    *,
    lhs_stride: Sequence[int],
    rhs_stride: Sequence[int],
    dtype: torch.dtype,
    max_blocks: int,
    lhs_offset: int = 0,
    rhs_offset: int = 0,
) -> MatmulPlan | None:
    """Select a template for logical A[M,K] @ B[K,N] with one common dtype.

    The caller checks that both inputs share a dtype and device and supplies
    the finalized layouts. A rejected layout can stay on Inductor's extern path.
    """
    if dtype not in (torch.float16, torch.bfloat16):
        return None
    if any(
        len(values) != 2 for values in (lhs_shape, rhs_shape, lhs_stride, rhs_stride)
    ):
        return None
    metadata = (
        *lhs_shape,
        *rhs_shape,
        *lhs_stride,
        *rhs_stride,
        lhs_offset,
        rhs_offset,
        max_blocks,
    )
    if not all(isinstance(value, (int, sympy.Integer)) for value in metadata):
        return None
    if lhs_offset != 0 or rhs_offset != 0 or max_blocks <= 0:
        return None

    m, k = map(int, lhs_shape)
    rhs_k, n = map(int, rhs_shape)
    if min(m, n, k) <= 0 or rhs_k != k or n % 16 or k % 16:
        return None
    if m >= 16 and m % 16:
        return None
    if tuple(lhs_stride) != (k, 1):
        return None
    rhs_transposed = tuple(rhs_stride) == (1, k)
    if not rhs_transposed and tuple(rhs_stride) != (n, 1):
        return None

    tile_m = 32 if m % 32 == 0 else 16
    tile_n = next(tile for tile in (64, 32, 16) if n % tile == 0)
    tile_k = 32 if k % 32 == 0 else 16
    tiles = max(1, m // tile_m) * (n // tile_n)
    return MatmulPlan(
        m,
        n,
        k,
        dtype,
        rhs_transposed,
        tile_m,
        tile_n,
        tile_k,
        min(tiles, int(max_blocks)),
    )


def matmul_source(plan: MatmulPlan) -> str:
    """Emit target-independent main(A, B_storage, C) for out_idx=None.

    A and C are contiguous [M,K] and [M,N]. For a logical RHS with strides
    (1,K), pass its contiguous [N,K] transpose view without a copy.
    """
    m, n, k = plan.m, plan.n, plan.k
    tm, tn, tk = plan.tile_m, plan.tile_n, plan.tile_k
    blocks = plan.blocks
    dtype = "float16" if plan.dtype == torch.float16 else "bfloat16"
    valid_m = min(m, tm)
    tiles_n = n // tn
    tile_count = max(1, m // tm) * tiles_n
    rounds = (tile_count + blocks - 1) // blocks

    if plan.rhs_transposed:
        rhs_load = f"T.copy(B[col:col + {tn}, kk:kk + {tk}], b_l1)"
    else:
        rhs_load = f"T.copy(B[kk:kk + {tk}, col:col + {tn}], b_l1, transpose=True)"

    # Small M keeps aligned allocations but transfers and computes only valid
    # rows. The explicit L0 GEMM consumes those logical region extents.
    rows = f"[:{valid_m}, :]" if valid_m < tm else ""

    return f'''import tilelang.ascend.language as T


@T.prim_func
def main(A: T.Tensor({(m, k)}, "{dtype}"),
         B: T.Tensor({plan.rhs_storage_shape}, "{dtype}"),
         C: T.Tensor({(m, n)}, "{dtype}")):
    with T.Kernel({blocks}) as bx:
        a_l1 = T.alloc_l1(({tm}, {tk}), "{dtype}")
        b_l1 = T.alloc_l1(({tn}, {tk}), "{dtype}")
        a_l0 = T.alloc_l0a(({tm}, {tk}), "{dtype}")
        b_l0 = T.alloc_l0b(({tn}, {tk}), "{dtype}")
        acc = T.alloc_l0c(({tm}, {tn}), "float32")
        for iteration in T.serial({rounds}):
            tile = iteration * {blocks} + bx
            if tile < {tile_count}:
                row = tile // {tiles_n} * {tm}
                col = tile % {tiles_n} * {tn}
                for step in T.serial({k // tk}):
                    kk = step * {tk}
                    T.copy(A[row:row + {valid_m}, kk:kk + {tk}], a_l1{rows})
                    {rhs_load}
                    T.copy(a_l1{rows}, a_l0{rows})
                    T.copy(b_l1, b_l0)
                    T.gemm(a_l0{rows}, b_l0, acc{rows}, transpose_B=True, clear_accum=step == 0)
                T.copy(acc{rows}, C[row:row + {valid_m}, col:col + {tn}])
'''
