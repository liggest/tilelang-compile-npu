"""Predict the eager FP32 ReduceSum and ReduceMean partition for contiguous rows on Ascend 950.

Only the order of addition matters here. The TileLang kernel still owns a
whole row. It need not use the same number of cores or the same UB layout.
The reference is opbase 9.2, ReduceOpTiling's default AR (last axis) path.
"""

from dataclasses import dataclass

_CACHE_LINE = 64  # FP32 elements in 256 bytes
_BLOCK = 8  # FP32 elements in a UB data block
_MIN_UTILIZATION = 0.95


@dataclass(frozen=True)
class SumPartition:
    parts: int
    span: int
    parts_per_core: int


def _ceil(n, d):
    return (n + d - 1) // d


def _utilization(row_blocks, parts, cores):
    work = row_blocks * parts
    active = work // _ceil(work, cores)
    if active > row_blocks:
        active -= active % row_blocks
    return active / cores


def _input_capacity(width, ub_bytes):
    # FP32 ReduceSum and ReduceMean use four input buffers, two result buffers and
    # a 16 KiB reduction cache. Both buffer sizes are multiples of 256 B.
    available = ub_bytes - 16 * 1024
    result = available // (4 * width + 2)
    result = max(512, min(16 * 1024, result // 256 * 256))
    return (available - 2 * result) // (4 * 256) * _CACHE_LINE


def plan_sum(
    rows: int, width: int, *, cores: int, ub_bytes: int
) -> SumPartition | None:
    """Return the logical R-axis partition, independent of codegen support."""
    if min(rows, width, cores, ub_bytes) <= 0:
        return None
    capacity = _input_capacity(width, ub_bytes)
    if capacity < _CACHE_LINE:
        return None
    if width <= _CACHE_LINE:
        return SumPartition(1, width, 1)

    # ComputeUnitA tries up to 512 bytes of row statistics. Above 95%
    # utilization, prefer the smallest height that attains the best rate.
    height = 1
    best = _MIN_UTILIZATION
    lines = _ceil(width, _CACHE_LINE)
    for h in range(1, min(rows, 512 // 4, capacity) + 1):
        rate = _utilization(_ceil(rows, h), lines, cores)
        if rate > best:
            height, best = h, rate
            if best == 1:
                break

    # Once whole rows fit, adjusting the height cannot change the R tree.
    limit = capacity // height
    if _ceil(width, _BLOCK) * _BLOCK <= limit:
        return SumPartition(1, width, 1)
    blocks = _ceil(rows, height)
    span = limit // _BLOCK * _BLOCK
    # The scalar search also tries 65..71, which align down to one line.
    for size in range(span, _CACHE_LINE - 1, -_BLOCK):
        if _utilization(blocks, _ceil(width, size), cores) > _MIN_UTILIZATION:
            span = size
            break

    # Prefer an evenly dividing span if it still uses half of the budget.
    for divisor in range(span, max(2, limit // 2) - 1, -1):
        if width % divisor == 0:
            span = divisor // _BLOCK * _BLOCK
            break
    if not span:
        return None

    parts = _ceil(width, span)
    work = blocks * parts
    active = _ceil(work, _ceil(work, cores))
    core_groups = _ceil(active, blocks)
    if core_groups * blocks > cores:
        core_groups = max(1, cores // blocks)
    return SumPartition(parts, span, _ceil(parts, core_groups))
