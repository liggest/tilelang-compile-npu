"""Scan a contiguous FP32 row in aligned segments on one Vector core."""

from dataclasses import dataclass, replace

import torch

from .indexing import ROW
from .resources import LANES, UBUsage

MAX_SEGMENT_WIDTH = 4096


@dataclass(frozen=True)
class RowSegments:
    width: int
    # Each scan ends in a complete reduction or writes visible vector outputs.
    # Replaying a vector producer in another scan avoids a row-sized workspace.
    passes: tuple[tuple[int, ...], ...]


def _scan(plan, targets):
    """Trace vector dependencies up to the statistics saved by earlier scans."""
    needed = set(targets)
    for index in reversed(range(len(plan.phases))):
        if index in needed:
            needed.update(
                dep
                for dep in plan.phases[index].wait_for
                if plan.phases[dep].output.elements != 1
            )
    return tuple(sorted(needed))


def reduction_scans(plan) -> tuple[tuple[int, ...], ...]:
    """Return the reduction scans shared by the wide-row and segmented paths."""
    reductions = [i for i, p in enumerate(plan.phases) if p.reduction_kind]
    if (
        len(plan.input_tiles) != 1
        or plan.input_tiles[0].elements != plan.width
        or plan.input_tiles[0].row_slice.start
        != (ROW * plan.width if plan.rows > 1 else 0)
        or any(t.dtype != torch.float32 for t in plan.ub.allocations)
        or any(p.elements == 1 for p in plan.phases)
        or not 1 <= len(reductions) <= 2
    ):
        return ()
    passes = tuple(_scan(plan, (i,)) for i in reductions)
    if len(reductions) == 2 and not any(
        reductions[0] in plan.phases[i].wait_for for i in passes[1]
    ):
        return ()
    return passes


def plan_segments(plan, scans, capacity: int):
    outputs = set(plan.output_tiles)
    stores = [
        i
        for i, p in enumerate(plan.phases)
        if p.output in outputs and p.output.elements != 1
    ]
    if stores:
        scans += (_scan(plan, stores),)

    # Each scalar tile already has exactly enough space to keep the full
    # 64-lane FP32 accumulator between segments. No extra partial sums are needed.
    scalars = {p.output.name for p in plan.phases if p.reduction_kind}
    fixed = sum(t.bytes for t in plan.ub.allocations if t.name in scalars)
    vectors = len(plan.ub.allocations) - len(scalars)
    groups = (capacity - fixed) // (vectors * LANES * torch.float32.itemsize)
    width = min(MAX_SEGMENT_WIDTH, max(groups, 1) * LANES)
    ub = UBUsage(
        tuple(
            t if t.name in scalars else replace(t, elements=width)
            for t in plan.ub.allocations
        )
    )
    ub.check(capacity)
    return replace(plan, ub=ub, segments=RowSegments(width, scans))


def render_segments(source, plan, inputs, outputs):
    (read,) = plan.input_tiles
    param = inputs[read.buffer.name]
    segments = plan.segments
    step = segments.width
    count = (plan.width + step - 1) // step
    for scan in segments.passes:
        last = plan.phases[scan[-1]]
        if last.reduction_kind:
            identity, _, finish = last.reduction_ops
            tile = last.output.name
            source.writeline("with T.SimdVF():")
            with source.indent():
                source.writeline("full_mask = T.simd.pset(32)")
                source.writeline(
                    f'init = T.simd.vdup({identity}, "float32", full_mask)'
                )
                source.writeline(f"T.simd.vsts({tile}[0], init, full_mask)")
        source.writeline(f"for segment in T.serial({count}):")
        with source.indent():
            source.writeline(f"start = row * {plan.width} + segment * {step}")
            source.writeline(f"valid = T.min({step}, {plan.width} - segment * {step})")
            source.writeline(
                f"T.copy({param}_flat[start:start + valid], {read.name}[:valid])"
            )
            for index in scan:
                plan.phases[index].render(source, segmented=True)
            if not last.reduction_kind:
                for write in plan.output_tiles:
                    if write.elements != 1:
                        dst = outputs[write.buffer.name]
                        source.writeline(
                            f"T.copy({write.name}[:valid], {dst}_flat[start:start + valid])"
                        )
        if last.reduction_kind:
            # Horizontal reduction happens once after all segments, preserving
            # the lane accumulation order of the whole-row implementation.
            source.writeline("with T.SimdVF():")
            with source.indent():
                source.writeline("full_mask = T.simd.pset(32)")
                source.writeline(f"partial = T.simd.vld({tile}[0])")
                source.writeline(f"total = T.simd.{finish}(partial, full_mask)")
                source.writeline("out_mask = T.simd.update_mask(1, 32)")
                source.writeline(f"T.simd.vsts({tile}[0], total, out_mask)")
    for write in plan.output_tiles:
        if write.elements == 1:
            dst = outputs[write.buffer.name]
            source.writeline(f"T.copy({write.name}[:1], {dst}_flat[row:row + 1])")
