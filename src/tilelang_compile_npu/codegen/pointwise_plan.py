"""Plan SIMD tiles or a direct DMA transpose from pointwise accesses."""

from dataclasses import dataclass
from math import gcd, prod

import torch
from torch._inductor.utils import ceildiv

from .indexing import FLOAT_DTYPES, ROW, SCALE_GROUP_SIZE, Access, loop_indices
from .reads import IndirectAccess
from .resources import DMA_ALIGNMENT, LANES, UBAllocation, UBUsage

MAX_TILE_SIZE = 1024  # Baseline limit, including all SIMT and partial-lane paths.
LARGE_TILE_LIMITS = (2048, 4096)
# Tuning thresholds in units of the original DMA loop and one SIMD body.
# Short dense operations regressed on both backends through 64 rounds.
MIN_ROUNDS_FOR_LARGE_TILES = 16
SHORT_DMA_LOOP = 64
SHORT_VECTOR_BODY = 16
MAX_TRANSPOSE_BYTES = 16 * 1024
GROUP_BROADCASTS = ("group_scale", "block_scale")


def scalar_load(access: Access) -> bool:
    return access.kind in ("scalar", "row_scalar", *GROUP_BROADCASTS) or (
        access.row_slice is not None and access.row_slice.stride == 0
    )


@dataclass(frozen=True)
class PointwiseInput:
    name: str
    access: Access
    tile: str
    invariant: bool


@dataclass(frozen=True)
class PointwisePlan:
    output_shape: tuple[int, ...]
    inputs: tuple[PointwiseInput, ...]
    outputs: tuple[str, ...]
    local_values: tuple[str, ...]
    dense_reads: tuple[frozenset[str], ...]
    pack_bias_rows: bool
    width: int
    tile_size: int
    tile_step: int
    tiles_per_row: int
    tile_count: int
    grid: int
    rounds: int
    ub: UBUsage

    @property
    def numel(self) -> int:
        return prod(self.output_shape)

    def has_shared_dense_input(self, split: int) -> bool:
        left = set().union(*self.dense_reads[:split])
        return any(not left.isdisjoint(reads) for reads in self.dense_reads[split:])


def plan_pointwise(
    output_shape: tuple[int, ...],
    reads: tuple[tuple[str, Access, str], ...],
    writes: tuple[tuple[str, Access, str], ...],
    local_values: tuple[str, ...],
    *,
    dense_reads: tuple[frozenset[str], ...],
    max_blocks: int,
    allow_packing: bool,
    ub_capacity_bytes: int | None,
    preserve_rows: bool = False,
    staged: tuple[tuple[str, torch.dtype], ...] = (),
    allow_large_tiles: bool = False,
    vector_ops: int = 0,
) -> PointwisePlan:
    """Distribute whole DMA tiles across cores without adding a round."""
    numel = prod(output_shape)
    accesses = [access for _, access, _ in (*reads, *writes)]
    kinds = {access.kind for access in accesses}
    # Row slices and grouped scales were proved against the output width.
    # A flattened bias can supply a different width only if all reads agree.
    widths = {
        access.numel if access.kind == "bias" else output_shape[-1]
        for access in accesses
        if access.kind not in ("dense", "scalar", "indirect")
    }
    if preserve_rows:
        widths.add(output_shape[-1])
    if len(widths) > 1:
        raise NotImplementedError("TileLang requires a common pointwise row width")
    width = next(iter(widths), numel)
    packed = (
        allow_packing
        and not preserve_rows
        and not any(a.dtype == torch.int64 for a in accesses)
        and "bias" in kinds
        and kinds <= {"dense", "scalar", "bias"}
        and width > 0
        and LANES % width == 0
        and all(
            width * access.dtype.itemsize % DMA_ALIGNMENT == 0
            for access in accesses
            if access.kind != "scalar"
        )
    )
    # The repeated bias always fits in one register. At the minimum tile size
    # packing needs no more storage or pipeline versions than separate rows.
    if packed:
        width = numel
    rows = numel // width if width else 0
    grouped = bool(kinds.intersection(GROUP_BROADCASTS))

    def build(limit: int) -> PointwisePlan:
        """Recompute residency and buffer versions at each actual tile size."""
        smallest = None
        while True:
            tile_size = LANES
            if rows and not grouped:
                # Use the fewest copies required by the tile limit. Split further
                # only if all rows still fit in one round, then balance the tail.
                splits = max(ceildiv(width, limit), max_blocks // rows)
                tile_size = ceildiv(width, splits * LANES) * LANES
            tile_step = SCALE_GROUP_SIZE if grouped else tile_size
            tiles_per_row = ceildiv(width, tile_step)
            count = rows * tiles_per_row
            grid = min(count, max_blocks)
            rounds = ceildiv(count, grid) if grid else 0
            versions = 2 if rounds > 1 else 1
            inputs = []
            allocations = []
            for name, access, tile in reads:
                bias = access.kind == "bias"
                invariant = access.kind == "scalar" or (
                    bias
                    and "masked" not in kinds
                    and (packed or access.numel <= tile_step)
                )
                inputs.append(PointwiseInput(name, access, tile, invariant))
                elements = (
                    LANES if scalar_load(access) or (packed and bias) else tile_size
                )
                allocations.append(
                    UBAllocation(
                        tile, elements, access.dtype, 1 if invariant else versions
                    )
                )
                if isinstance(access, IndirectAccess) and access.checked:
                    allocations.append(
                        UBAllocation(
                            f"{tile}_invalid", DMA_ALIGNMENT // 4, torch.int32, versions
                        )
                    )
            allocations.extend(
                UBAllocation(tile, tile_size, access.dtype, versions)
                for _, access, tile in writes
            )
            allocations.extend(
                UBAllocation(tile, tile_size, dtype, versions) for tile, dtype in staged
            )
            ub = UBUsage(tuple(allocations))
            if ub_capacity_bytes is None or ub.total_bytes <= ub_capacity_bytes:
                break
            # A smaller tile can add a second pipeline version or evict the bias.
            # Recompute both, retaining the cheapest allocation for diagnostics.
            if smallest is None or ub.total_bytes < smallest.total_bytes:
                smallest = ub
            if tile_size == LANES:
                smallest.check(ub_capacity_bytes)
            limit = tile_size - LANES

        return PointwisePlan(
            output_shape=output_shape,
            inputs=tuple(inputs),
            outputs=tuple(name for name, _, _ in writes),
            local_values=local_values,
            dense_reads=dense_reads,
            pack_bias_rows=packed,
            width=width,
            tile_size=tile_size,
            tile_step=tile_step,
            tiles_per_row=tiles_per_row,
            tile_count=count,
            grid=grid,
            rounds=rounds,
            ub=ub,
        )

    baseline = build(MAX_TILE_SIZE)
    if not allow_large_tiles or ub_capacity_bytes is None:
        return baseline
    if preserve_rows or staged or packed:
        return baseline
    if not _regular_simd_access(baseline, writes):
        return baseline
    if numel < MIN_ROUNDS_FOR_LARGE_TILES * max_blocks * MAX_TILE_SIZE:
        return baseline
    # Short vector bodies need more rounds to amortize larger transfers.
    # A column bias can save a DMA or a tail fill on every row, whereas a
    # flat dense input only ever saves one tail fill for the entire kernel.
    short = baseline.rounds <= SHORT_DMA_LOOP and vector_ops <= SHORT_VECTOR_BODY
    if "bias" not in kinds and (short or vector_ops <= len(writes)):
        # Even long memory-bound loops can lose bandwidth with larger DMAs
        # when there is only one arithmetic instruction per output.
        return baseline
    plan = _choose_large_tile(baseline, build, rows, max_blocks)
    if short and width % baseline.tile_size == 0 and plan.tile_size < width:
        return baseline
    return plan


def _regular_simd_access(plan: PointwisePlan, writes) -> bool:
    """Every rolling load must read complete vectors initialized by its DMA."""
    if plan.width <= MAX_TILE_SIZE or plan.width % LANES or plan.numel % plan.width:
        return False
    if not writes or any(a.kind != "dense" for _, a, _ in writes):
        return False
    reads = [item.access for item in plan.inputs]
    kinds = {a.kind for a in reads}
    if "dense" not in kinds or not kinds <= {"dense", "bias", "scalar"}:
        return False
    return all(
        a.dtype in FLOAT_DTYPES and a.row_slice is None
        for a in reads + [a for _, a, _ in writes]
    )


def _peak_elements(plan: PointwisePlan) -> int:
    """Exact busiest-core work for regular tiles, in O(grid) even for tall rows."""
    size, grid, splits = plan.tile_size, plan.grid, plan.tiles_per_row
    padding = splits * size - plan.width
    if not padding:
        return plan.rounds * size
    rounds, extra = divmod(plan.tile_count, grid)
    work = [(rounds + (core < extra)) * size for core in range(grid)]
    # Only the final tile of each row is short. Its owner repeats after
    # grid / gcd(splits, grid) rows under cyclic distribution.
    period = grid // gcd(splits, grid)
    rows = plan.tile_count // splits
    for row in range(min(rows, period)):
        owner = ((row + 1) * splits - 1) % grid
        work[owner] -= padding * (1 + (rows - 1 - row) // period)
    return max(work)


def _choose_large_tile(baseline, build, rows, max_blocks) -> PointwisePlan:
    candidates = {}
    for limit in LARGE_TILE_LIMITS:
        plan = build(limit)
        candidates.setdefault(plan.tile_size, plan)
        # Fill the last round more evenly without introducing another round.
        splits = plan.rounds * max_blocks // rows
        balanced = ceildiv(plan.width, splits * LANES) * LANES
        if (
            baseline.tile_size < balanced < plan.tile_size
            and balanced not in candidates
        ):
            plan = build(balanced)
            candidates.setdefault(plan.tile_size, plan)

    peak = _peak_elements(baseline)
    best = baseline
    best_score = None
    for plan in candidates.values():
        bound = plan.rounds * plan.tile_size
        if (
            plan.tile_size <= baseline.tile_size
            or plan.grid < baseline.grid
            or plan.rounds >= baseline.rounds
            or plan.tile_count > baseline.tile_count
            or bound > baseline.rounds * baseline.tile_size
        ):
            continue
        work = _peak_elements(plan)
        if work > peak:
            continue
        score = (plan.rounds, work, bound, plan.tile_count, plan.ub.total_bytes)
        if best_score is None or score < best_score:
            best, best_score = plan, score
    return best


@dataclass(frozen=True)
class TransposePlan:
    """One synchronous DMA strip for [..., M, N, D] → [..., N, M, D]."""

    shape: tuple[int, ...]
    tile_count: int
    grid: int
    ub: UBUsage

    @property
    def rounds(self) -> int:
        return ceildiv(self.tile_count, self.grid)


def plan_transpose(
    read: Access,
    write: Access,
    tile: str,
    *,
    sizevars,
    max_blocks: int,
    ub_capacity_bytes: int | None,
) -> TransposePlan | None:
    """Try a 2D DMA strip for a direct copy, falling back to SIMD if needed."""
    if (
        read.row_slice is None
        or read.row_slice.stride != 1
        or read.dtype != write.dtype
        or read.dtype not in FLOAT_DTYPES
        or len(read.shape) < 3
        or read.numel > torch.iinfo(torch.int32).max
        or write.kind != "dense"
    ):
        return None
    *prefix, m, n, d = read.shape
    if write.shape != (*prefix, n, m, d) or d * read.dtype.itemsize % DMA_ALIGNMENT:
        return None
    strip = UBAllocation(tile, m * d, read.dtype)
    if strip.bytes > MAX_TRANSPOSE_BYTES or (
        ub_capacity_bytes is not None and strip.bytes > ub_capacity_bytes
    ):
        return None
    # Shapes alone would also admit reversed rows and shuffled batches.
    batches = prod(prefix)
    count = batches * n
    batch, col, row = loop_indices((batches, n, m), ROW)
    expected = ((batch * m + row) * n + col) * d
    delta = expected - read.row_slice.start
    if sizevars.simplify_with_ranges(delta, {ROW: count * m}) != 0:
        return None
    return TransposePlan(read.shape, count, min(count, max_blocks), UBUsage((strip,)))
