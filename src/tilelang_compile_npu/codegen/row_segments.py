"""Scan a contiguous row in aligned segments on one Vector core."""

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
                if not plan.phases[dep].reduction_kind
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
        or any(p.elements == 1 for p in plan.phases)
        or not 1 <= len(reductions) <= 2
    ):
        return ()
    if any(t.dtype != torch.float32 for t in plan.ub.allocations):
        # Typed output and carry storage support a single dense scan.
        if len(plan.phases) != 1 or not plan.phases[0].reduction_kind:
            return ()
        if plan.phases[0].reduction_kind not in (
            "any",
            "argmax",
            "argmin",
            "argmin_with_value",
            "argmax_with_value",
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
        if not p.reduction_kind and p.output in outputs and p.output.elements != 1
    ]
    if stores:
        scans += (_scan(plan, stores),)

    # Keep complete lanes between segments. Only a single FP32 state
    # may reuse the padded scalar result tile.
    reductions = [p for p in plan.phases if p.reduction_kind]
    scalars = {r.tile.name for p in reductions for r in p.results}
    if plan.product:
        scalars.add(plan.product.scratch().name)
    scratch = tuple(t for p in reductions for t in p.carry[1])
    fixed = sum(t.bytes for t in plan.ub.allocations if t.name in scalars)
    fixed += sum(t.bytes for t in scratch)
    per_element = sum(
        t.dtype.itemsize * t.versions
        for t in plan.ub.allocations
        if t.name not in scalars
    )
    groups = (capacity - fixed) // (per_element * LANES)
    width = min(MAX_SEGMENT_WIDTH, max(groups, 1) * LANES)
    ub = UBUsage(
        tuple(
            t if t.name in scalars else replace(t, elements=width)
            for t in plan.ub.allocations
        )
        + scratch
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
        if last.reduction_kind and not last.product:
            carries, _ = last.carry
            source.writeline("with T.SimdVF():")
            with source.indent():
                source.writeline("full_mask = T.simd.pset(32)")
                for slot, tile in zip(last.spec.slots, carries, strict=True):
                    source.writeline(f"init_{slot.name} = {slot.broadcast()}")
                    source.writeline(
                        f"T.simd.vsts({tile}[0], init_{slot.name}, full_mask)"
                    )
        source.writeline(f"for segment in T.serial({count}):")
        with source.indent():
            source.writeline(f"start = row * {plan.width} + segment * {step}")
            source.writeline(f"valid = T.min({step}, {plan.width} - segment * {step})")
            source.writeline(
                f"T.copy({param}_flat[start:start + valid], {read.name}[:valid])"
            )
            for index in scan:
                plan.phases[index].render(source, segment_width=step)
            if not last.reduction_kind:
                for write in plan.output_tiles:
                    if write.elements != 1:
                        dst = outputs[write.buffer.name]
                        source.writeline(
                            f"T.copy({write.name}[:valid], {dst}_flat[start:start + valid])"
                        )
        if last.product:
            last.product.render(source, last.destinations())
        elif last.reduction_kind:
            # Horizontal reduction happens once after all segments, preserving
            # the lane accumulation order of the whole-row implementation.
            source.writeline("with T.SimdVF():")
            with source.indent():
                source.writeline("full_mask = T.simd.pset(32)")
                for slot, tile in zip(last.spec.slots, carries, strict=True):
                    source.writeline(f"{slot.name} = T.simd.vld({tile}[0])")
                if len(last.spec.slots) > 1:
                    source.writeline(f"identity = {last.spec.slots[0].broadcast()}")
                    source.writeline(f"sentinel = {last.spec.slots[1].broadcast()}")
                last.spec.finish(
                    source,
                    last.destinations(),
                    width=plan.width,
                    indexed_value=last.indexed_value,
                )
    for write in plan.output_tiles:
        if write.elements == 1:
            dst = outputs[write.buffer.name]
            source.writeline(f"T.copy({write.name}[:1], {dst}_flat[row:row + 1])")
