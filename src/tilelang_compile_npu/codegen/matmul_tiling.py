"""Choose a static matmul template at lowering, then finalize it after fusion."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace

import sympy
import torch
from torch._inductor.utils import ceildiv

from .indexing import FLOAT_DTYPES
from .resources import LANES

# Ascend 950 per-core capacities. Each operand has a separate L0 buffer.
L0_OPERAND_BYTES = 64 * 1024
L0C_BYTES = 256 * 1024
L1_BYTES = 512 * 1024
CUBE_BLOCK = 16
PROLOGUE_TILE = 32


@dataclass(frozen=True)
class MatmulPlan:
    """The template keeps its initial tile until fusion fixes the final schedule."""

    m: int
    n: int
    k: int
    dtype: torch.dtype
    rhs_transposed: bool
    tile_m: int
    tile_n: int
    tile_k: int
    max_blocks: int  # Device capacity, independent of the current output grid.
    batch: int | None = None
    simt_threads: int | None = None
    shared_l1: bool = False
    initialize_bias: bool = False  # Seed FP32 L0C before the first K step.
    stages: int | None = None  # Set by finalize_matmul together with the actual K step.
    l1_k: int | None = None  # Optional GM-to-L1 step spanning multiple MADs.

    @property
    def tiles_m(self) -> int:
        return ceildiv(self.m, self.tile_m)

    @property
    def tiles_n(self) -> int:
        return ceildiv(self.n, self.tile_n)

    @property
    def tile_count(self) -> int:
        if self.simt_threads is not None:
            return ceildiv(self.batch * self.m * self.n, self.simt_threads)
        return (self.batch or 1) * self.tiles_m * self.tiles_n

    @property
    def blocks(self) -> int:
        return min(self.tile_count, self.max_blocks)

    @property
    def has_m_tail(self) -> bool:
        """True when the number of valid rows varies between tiles."""
        return self.m > self.tile_m and self.m % self.tile_m != 0

    def matrix_shape(self, rows: int, cols: int) -> tuple[int, ...]:
        return (rows, cols) if self.batch is None else (self.batch, rows, cols)

    @property
    def output_shape(self) -> tuple[int, ...]:
        return self.matrix_shape(self.m, self.n)

    @property
    def rhs_storage_shape(self) -> tuple[int, ...]:
        """Shape of the contiguous RHS tensor passed to the generated kernel."""
        if self.rhs_transposed:
            return self.matrix_shape(self.n, self.k)
        return self.matrix_shape(self.k, self.n)

    @property
    def has_full_output_tiles(self) -> bool:
        return self.m % self.tile_m == 0 and self.n % self.tile_n == 0

    @property
    def supports_epilogue(self) -> bool:
        # A single padded N tile needs a fixed copy width. It cannot be
        # narrowed to satisfy the PTO check without introducing an N tail.
        if self.dtype == torch.float32 and self.m < CUBE_BLOCK:
            return False
        return self.n % self.tile_n == 0 or (
            self.n < self.tile_n and _supports_dual_copy(self.tile_m, self.tile_n)
        )

    def supports_prologue(self, slot: int) -> bool:
        """The Vector producer stages full tiles or one short first tile."""
        if self.batch is not None or self.k % PROLOGUE_TILE:
            return False
        # The RHS producer and the Vector handoff require complete columns.
        if self.n % CUBE_BLOCK or (self.m >= CUBE_BLOCK and self.m % CUBE_BLOCK):
            return False
        if self.dtype != torch.float32:
            return True
        # FP32 multi-column NZ scatter requires at least 16 rows per AIV.
        return (
            self.has_full_output_tiles
            and self.rhs_transposed
            and self.tile_m >= 2 * CUBE_BLOCK
            and (slot == 0 or self.tile_n >= 2 * CUBE_BLOCK)
        )


def plan_matmul(
    lhs_shape: Sequence[int],
    rhs_shape: Sequence[int],
    *,
    lhs_stride: Sequence[int],
    rhs_stride: Sequence[int],
    dtype: torch.dtype,
    max_blocks: int,
    max_vector_blocks: int = 0,
    lhs_offset: int = 0,
    rhs_offset: int = 0,
    same_storage: bool = False,
) -> MatmulPlan | None:
    """Select a template for A[..., M, K] @ B[..., K, N] with up to one batch axis.

    The caller checks that both inputs share a dtype and device and supplies
    the finalized layouts. A rejected layout can stay on Inductor's extern path.
    """
    if dtype not in FLOAT_DTYPES:
        return None
    rank = len(lhs_shape)
    if rank not in (2, 3) or any(
        len(values) != rank for values in (rhs_shape, lhs_stride, rhs_stride)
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
        max_vector_blocks,
    )
    if not all(isinstance(value, (int, sympy.Integer)) for value in metadata):
        return None
    if lhs_offset != 0 or rhs_offset != 0 or max_blocks <= 0:
        return None

    m, k = map(int, lhs_shape[-2:])
    rhs_k, n = map(int, rhs_shape[-2:])
    batch = None
    if rank == 3:
        # Reinterpret each input as consecutive dense matrices and keep
        # flattened element addresses within the generated int32 indices.
        batch = int(lhs_shape[0])
        if (
            batch <= 0
            or rhs_shape[0] != batch
            or lhs_stride[0] != m * k
            or rhs_stride[0] != k * n
            or batch * max(m * k, k * n, m * n) > torch.iinfo(torch.int32).max
        ):
            return None
    if min(m, n, k) <= 0 or rhs_k != k:
        return None
    if tuple(lhs_stride[-2:]) != (k, 1):
        return None
    rhs_transposed = tuple(rhs_stride[-2:]) == (1, k)
    if not rhs_transposed and tuple(rhs_stride[-2:]) != (n, 1):
        return None

    tile_m = 32 if m % 32 == 0 else 16
    if m >= CUBE_BLOCK and m % CUBE_BLOCK:
        # One padded tile for short matrices, bounded rows for larger ones.
        tile_m = min(64, ceildiv(m, CUBE_BLOCK) * CUBE_BLOCK)
    if n % CUBE_BLOCK:
        # Pad the RHS in L1 and crop the GM store. Keep a power-of-two
        # width for a single padded Vector tile as well as pure Cube.
        tile_n = next((width for width in (16, 32) if n < width), 64)
    else:
        tile_n = next(tile for tile in (64, 32, 16) if n % tile == 0)
    if batch is None and k % 16 == 0:
        # Preserve the existing exact tiling for aligned MM and addmm.
        tile_k = next(tile for tile in (256, 128, 64, 32, 16) if k % tile == 0)
    else:
        # Keep storage aligned. Only the final transfer and MAD use the tail K.
        tile_k = min(256, ceildiv(k, 16) * 16)
    # Both views are dense and zero-offset. For A @ A.T, the two input
    # regions agree at every K step only if all rows fit one output tile.
    shared_l1 = (
        same_storage and rhs_transposed and m == n <= tile_m and tile_m == tile_n
    )
    plan = MatmulPlan(
        m,
        n,
        k,
        dtype,
        rhs_transposed,
        tile_m,
        tile_n,
        tile_k,
        int(max_blocks),
        batch=batch,
        shared_l1=shared_l1,
    )
    return _select_compute_engine(plan, int(max_vector_blocks))


def _select_compute_engine(plan: MatmulPlan, vector_cores: int) -> MatmulPlan:
    m, n, k = plan.m, plan.n, plan.k
    # SIMT avoids staging a padded Cube tile for many tiny products.
    # With a shared load, an eight-stage Cube pipeline pays off even at
    # large batches once there are about 256 multiplies per matrix.
    if (
        plan.batch is None
        or vector_cores <= 0
        or plan.dtype != torch.float32
        or m * n > 32
        or k > CUBE_BLOCK
        or (plan.shared_l1 and m * n * k >= CUBE_BLOCK**2)
    ):
        return plan

    threads = 512
    min_rounds = 16
    if k == CUBE_BLOCK:
        # Crossing the single-pass SIMT limit also adds a serial VF iteration.
        vector_tiles = ceildiv(plan.batch * m * n, threads)
        min_rounds = 64 if plan.shared_l1 or vector_tiles > vector_cores else 32
    if plan.batch < min_rounds * plan.max_blocks:
        return plan
    return replace(plan, simt_threads=threads, max_blocks=vector_cores, shared_l1=False)


def _supports_dual_copy(tm: int, tn: int) -> bool:
    # TileLang 0.1.16 PTO checks src_stride >= n_size even for an M split.
    # For compact NZ the source stride is M rounded up to 16.
    # TODO: Drop this guard once PTO accepts tn > tm as Ascend already does.
    return tn <= tm


def _supports_vector_tile(tm: int, tn: int, n: int) -> bool:
    """Filter new candidates for the shared Ascend and PTO epilogue."""
    if not _supports_dual_copy(tm, tn):
        return False
    # One FP32 register per row. Even a masked row needs a full vld, and
    # the UB padding formula (LANES // tn - 1) counts whole extra rows.
    if LANES % tn:
        return False
    # The mask and the bias, residual and output copies reuse a static
    # valid_n. Only the existing single padded tile can have a short N.
    return n % tn == 0


def _plan_output_tiles(plan: MatmulPlan, *, epilogue: bool) -> MatmulPlan:
    """Balance long reductions across Cube cores, including the last wave."""
    fp32 = plan.dtype == torch.float32
    tk = 64 if fp32 else 128
    partial_m = plan.m % CUBE_BLOCK != 0
    # Keep small products on their existing pipeline. A padded row group
    # can use a narrower output tile to expose enough independent columns.
    work = (plan.batch or 1) * plan.m * plan.n
    min_area = 32**2 if partial_m else 64**2
    if (
        plan.shared_l1
        or plan.m < CUBE_BLOCK
        or (epilogue and plan.n % CUBE_BLOCK)
        or plan.k < 4 * tk
        or (epilogue and not fp32 and not partial_m)
        or (not partial_m and plan.k % tk)
        or work < plan.max_blocks * min_area
    ):
        return plan

    # Two K buffers must fit independently in 64 KiB L0A and L0B. Restrict
    # FP32 M to 64 rows and keep Vector handoffs within one SIMD register.
    width = L0_OPERAND_BYTES // (2 * tk * plan.dtype.itemsize)
    max_m = min(width, 64 if fp32 or epilogue else 128)
    max_m = min(max_m, ceildiv(plan.m, CUBE_BLOCK) * CUBE_BLOCK)
    best = None
    for tm in range(CUBE_BLOCK, max_m + 1, CUBE_BLOCK):
        rows = (plan.batch or 1) * ceildiv(plan.m, tm)
        for tn in range(CUBE_BLOCK, width + 1, CUBE_BLOCK):
            if epilogue and not _supports_vector_tile(tm, tn, plan.n):
                continue
            tiles = rows * ceildiv(plan.n, tn)
            waves = ceildiv(tiles, plan.max_blocks)
            # On the busiest core each wave costs one padded MAD plus two
            # operand transfers. Charge a Cube edge per element transferred.
            cost = waves * (tm * tn + CUBE_BLOCK * (tm + tn))
            tails = int(plan.m % tm != 0) + int(plan.n % tn != 0)
            score = cost, waves, tails, -tm
            if best is None or score < best[0]:
                best = score, tm, tn
    # The aligned 16x16 candidate is legal for every admitted layout.
    assert best is not None
    _, tm, tn = best
    return replace(plan, tile_m=tm, tile_n=tn, tile_k=tk)


def _plan_epilogue(
    plan: MatmulPlan, *, row_bias_addmm: bool, prologue: bool
) -> MatmulPlan:
    # BF16 row bias can consume the entire K in one MAD, with no need
    # for double buffering when every Cube core gets its own output tile.
    full_k = L0_OPERAND_BYTES // (LANES * torch.bfloat16.itemsize)
    if (
        row_bias_addmm
        and not plan.initialize_bias
        and plan.dtype == torch.bfloat16
        and not plan.rhs_transposed
        and plan.k == full_k
        and plan.m % LANES == 0
        and plan.n % LANES == 0
        and (plan.m // LANES) * (plan.n // LANES) >= plan.max_blocks
    ):
        return replace(plan, tile_m=LANES, tile_n=LANES, tile_k=full_k)

    if not prologue:
        plan = _plan_output_tiles(plan, epilogue=True)

    # Paths that skip the search start with a power-of-two width. Halve
    # it to preserve UB padding and divisibility even when M rounds to 48.
    tile_n = plan.tile_n
    while not _supports_dual_copy(plan.tile_m, tile_n):
        tile_n //= 2
    return replace(plan, tile_n=tile_n)


def _l1_input_bytes(plan: MatmulPlan, width: int) -> int:
    rows = plan.tile_m if plan.shared_l1 else plan.tile_m + plan.tile_n
    return rows * width * plan.dtype.itemsize


def _cube_stage_limit(plan: MatmulPlan, tk: int, l1_k: int) -> int:
    # Each L1 load consumes an MTE2-to-MTE1 event. Even a shared load
    # feeds two separate L0 operands, each sized for just one MAD.
    inputs = 1 if plan.shared_l1 else 2
    width = max(plan.tile_m, plan.tile_n) * plan.dtype.itemsize
    # A bias load outside the K pipeline needs its own MTE2/MTE1 event.
    # For a single K step it is scheduled inside the same output-tile loop.
    bias_event = int(plan.initialize_bias and plan.k > l1_k)
    # The K=1 initialization has its own aligned ones and bias tiles even
    # when the two main operands share an L1 allocation.
    reserve_k = CUBE_BLOCK if plan.initialize_bias else 0
    bias_bytes = (plan.tile_m + plan.tile_n) * reserve_k * plan.dtype.itemsize
    return min(
        (8 - bias_event) // inputs,
        (L1_BYTES - bias_bytes) // _l1_input_bytes(plan, l1_k),
        (L0_OPERAND_BYTES - width * reserve_k) // (width * tk),
    )


def _projection_pipeline(plan: MatmulPlan, tk: int) -> MatmulPlan | None:
    """Choose a deeper pipeline without changing the GM-to-L1 transfer size."""
    if (
        plan.batch is not None
        or plan.shared_l1
        or plan.dtype != torch.bfloat16
        or not plan.rhs_transposed
        or plan.m % plan.tile_m
        or plan.k % tk
    ):
        return None

    steps = plan.k // tk
    if tk == 128 and plan.tile_count <= plan.max_blocks:
        # With a single output wave, overlap K steps. Smaller transfers
        # need a longer reduction to amortize the third buffer.
        min_steps = 8 if min(plan.tile_m, plan.tile_n) >= 64 else 16
        if steps >= min_steps and _cube_stage_limit(plan, tk, tk) >= 3:
            return replace(plan, tile_k=tk, stages=3)

    if (
        tk == 256
        and plan.m == plan.tile_m
        and plan.tile_n == 64
        and plan.n % plan.tile_n == 0
        and steps >= 8
    ):
        # Two 64x256 RHS tiles fill L0B. Split each L1 load into two
        # MADs to fit four L0 versions. Wider L1 loads can regress when
        # successive projections read different weights.
        mad_k = tk // 2
        if _cube_stage_limit(plan, mad_k, tk) >= 4:
            return replace(plan, tile_k=mad_k, l1_k=tk, stages=4)
    return None


def _plan_cube_pipeline(plan: MatmulPlan, *, epilogue: bool) -> MatmulPlan:
    """Choose K width and pipeline depth after fusion has fixed the output tile."""
    tk = plan.tile_k
    # Shorten full Cube tiles if necessary to fit two copies in L0A/L0B.
    # Keep the wide single-MAD addmm tile and partial K tiles intact.
    if not epilogue and plan.k >= tk:
        width = max(plan.tile_m, plan.tile_n)
        limit = L0_OPERAND_BYTES // (2 * width * plan.dtype.itemsize)
        tk = min(tk, limit // CUBE_BLOCK * CUBE_BLOCK)

    # Overlap K steps or independent outputs, never both. A partial Vector
    # store can branch on the subcore, so keep it out of the pipelined loop.
    steps = ceildiv(plan.k, tk)
    iterations = steps if steps > 1 else plan.tile_count // plan.blocks
    if iterations < 2 or (steps == 1 and epilogue and not plan.has_full_output_tiles):
        return replace(plan, tile_k=tk, stages=1)

    l1_bytes = _l1_input_bytes(plan, tk)
    stages = 2
    if l1_bytes <= 4 * 1024:
        # Allow two iterations per extra stage for startup and drain.
        stages = max(2, ceildiv(iterations, 2))
    elif steps >= 8 and plan.dtype.itemsize == 2 and l1_bytes <= 16 * 1024:
        stages = 4
    elif not epilogue:
        projection = _projection_pipeline(plan, tk)
        if projection is not None:
            return projection

    stages = min(stages, _cube_stage_limit(plan, tk, tk))
    if steps == 1:
        acc_bytes = plan.tile_m * plan.tile_n * torch.float32.itemsize
        stages = min(stages, L0C_BYTES // acc_bytes)
    return replace(plan, tile_k=tk, stages=stages)


def finalize_matmul(
    plan: MatmulPlan,
    *,
    prologue_slots: Collection[int] = (),
    epilogue: bool = False,
    row_bias_addmm: bool = False,
) -> MatmulPlan:
    """Resolve all tile sizes and buffering once the fused operands are known."""
    assert plan.stages is None, "finalize_matmul requires the initial template plan"
    if plan.batch is not None and (prologue_slots or epilogue):
        raise NotImplementedError("TileLang matmul fusion requires 2D operands")
    if plan.simt_threads is not None:
        return replace(plan, stages=1)
    if epilogue and not plan.supports_epilogue:
        raise NotImplementedError("TileLang unsupported matmul epilogue tile")

    if prologue_slots:
        if not all(plan.supports_prologue(slot) for slot in prologue_slots):
            raise NotImplementedError("TileLang unsupported matmul prologue tile")
        # The Vector producers own the K tile and its synchronization.
        tn = min(plan.tile_n, PROLOGUE_TILE) if 1 in prologue_slots else plan.tile_n
        plan = replace(plan, tile_n=tn, tile_k=PROLOGUE_TILE)

    if epilogue:
        plan = _plan_epilogue(
            plan, row_bias_addmm=row_bias_addmm, prologue=bool(prologue_slots)
        )
    elif not prologue_slots:
        plan = _plan_output_tiles(plan, epilogue=False)

    if prologue_slots:
        return replace(plan, stages=1)
    return _plan_cube_pipeline(plan, epilogue=epilogue)
