"""Emit eager-ordered FP32 sums within a fused row, using only local storage."""

from dataclasses import dataclass

import torch
from torch._inductor import ir
from torch._inductor.utils import ceildiv

from ..sum_plan import SumPartition
from .resources import LANES, UBAllocation
from .simd_program import emit_ub_zero

_BLOCK = 8  # FP32 values in a 32-byte data block
_LOCAL = 16  # Vectors folded together by Ascend C ReduceSum AR


@dataclass(frozen=True, kw_only=True)
class GroupedSum(ir.Reduction):
    # Scope the ordering constraint to one reduction, not to its whole kernel.
    tree: "SumTree"


def _local_count(parts):
    # LinearComputeR adds the tail onto the preceding power-of-two prefix.
    # Even an exact power of two first merges its two halves.
    return max(1, (1 << (parts - 1).bit_length()) // 2)


@dataclass(frozen=True)
class SumTree:
    width: int
    partition: SumPartition

    @property
    def groups(self):
        return ceildiv(self.partition.parts, self.partition.parts_per_core)

    @property
    def slots(self):
        # Adjacent scalar lanes are combined first by vcadd. Reserve a
        # power-of-two slice for each core, including a partial last core.
        return (1 << (self.groups - 1).bit_length()) * _local_count(
            self.partition.parts_per_core
        )

    @property
    def staging_size(self):
        plan = self.partition
        # A block-aligned start can fall inside a vector. Include the last
        # physical load, even for the 8-lane loads of a short row.
        if self.width <= 3 * _BLOCK:
            return 2 * LANES
        end = (plan.parts - 1) * plan.span + ceildiv(plan.span, LANES) * LANES
        return ceildiv(end, LANES) * LANES

    def scratch(self):
        yield UBAllocation("tree_data", self.staging_size, torch.float32)
        if self.slots > 1:
            yield UBAllocation("tree_parts", LANES, torch.float32)

    def store(self, value):
        return f"T.simd.vsts(tree_data[offset], {value}, mask)"

    def initialize(self, source):
        # Only valid lanes are overwritten in later iterations.
        plan = self.partition
        if plan.parts * plan.span > self.width or self.width <= 3 * _BLOCK:
            start = self.width // LANES * LANES
            emit_ub_zero(
                source, "tree_data", torch.float32, start, self.staging_size - start
            )
        if self.slots > 1 and (
            self.groups & (self.groups - 1) or plan.parts % plan.parts_per_core
        ):
            emit_ub_zero(source, "tree_parts", torch.float32, 0, LANES)

    def render(self, source, body, dest):
        # Evaluate any fused producer once, in its original aligned order.
        source.splice(f"""
            with T.SimdVF():
                for chunk in T.serial({ceildiv(self.width, LANES)}):
                    offset = chunk * {LANES}
                    mask = T.simd.update_mask(T.min({LANES}, {self.width} - offset), 32)
        """)
        with source.indent(2):
            source.splice(body)
        if self.width <= 3 * _BLOCK:
            self._short(source, dest)
            return

        step = self.partition.parts_per_core
        whole, tail = divmod(self.partition.parts, step)
        self._groups(source, dest, 0, whole, step)
        if tail:
            self._groups(source, dest, whole, 1, tail)
        if self.slots > 1:
            source.splice(f"""
                with T.SimdVF():
                    selected = T.simd.update_mask({self.slots}, 32)
                    one = T.simd.update_mask(1, 32)
                    total = T.simd.vcadd(T.simd.vld(tree_parts[0]), selected)
                    T.simd.vsts({dest}, total, one)
            """)

    def _short(self, source, dest):
        # GroupReduceVf folds two or three data blocks before the 8-lane sum.
        source.splice(f"""
            with T.SimdVF():
                block = T.simd.update_mask({_BLOCK}, 32)
                one = T.simd.update_mask(1, 32)
                first = T.simd.vld(tree_data[0])
                second = T.simd.vld(tree_data[{_BLOCK}])
                partial = T.simd.vadd(first, second, block)
        """)
        with source.indent():
            value = "partial"
            if self.width > 2 * _BLOCK:
                source.writeline(f"third = T.simd.vld(tree_data[{2 * _BLOCK}])")
                source.writeline("combined = T.simd.vadd(partial, third, block)")
                value = "combined"
            source.writeline(f"total = T.simd.vcadd({value}, block)")
            source.writeline(f"T.simd.vsts({dest}, total, one)")

    def _groups(self, source, dest, start, groups, count):
        # First merge matching elements of paired slices, then compute the
        # local horizontal sums. The final group may need a different split.
        local = _local_count(count)
        paired = count - local
        span = self.partition.span
        step = self.partition.parts_per_core
        group_range = f"{start}, {start + groups}" if start else str(groups)
        for begin, end, partner in ((0, paired, local * span), (paired, local, 0)):
            if begin == end:
                continue
            source.splice(f"""
                with T.SimdVF():
                    full = T.simd.pset(32)
                    one = T.simd.update_mask(1, 32)
                    for group in T.serial({group_range}):
            """)
            # Keep a single loop when there is just one subtotal per core.
            if local > 1:
                with source.indent(2):
                    source.writeline(f"for part in T.serial({begin}, {end}):")
            with source.indent(3 if local > 1 else 2):
                pos = f"group * {step * span}"
                if local > 1:
                    pos += f" + part * {span}"
                source.writeline(f"pos = {pos}")
                value = _LocalSum(source, span, partner).render()
                source.writeline(f"subtotal = T.simd.vcadd({value}, full)")
                if self.slots == 1:
                    source.writeline(f"T.simd.vsts({dest}, subtotal, one)")
                else:
                    index = self._slot(local)
                    source.writeline(
                        f'T.simd.vsts(tree_parts[{index}], subtotal, one, "ONEPT_B32")'
                    )

    def _slot(self, local):
        # Reverse only the group bits. vcadd now combines adjacent local
        # sums, then combines groups at decreasing distances.
        stride = _local_count(self.partition.parts_per_core)
        bits = (self.groups - 1).bit_length()
        terms = ["part"] if local > 1 else []
        terms.extend(
            f"(group // {1 << i} % 2) * {stride << (bits - 1 - i)}" for i in range(bits)
        )
        return " + ".join(terms)


class _LocalSum:
    """Build a balanced vector expression in the order used by ReduceSum AR."""

    def __init__(self, source, span, partner):
        self.source = source
        self.span = span
        self.partner = partner

    def _add(self, name, left, right):
        self.source.writeline(f"{name} = T.simd.vadd({left}, {right}, full)")
        return name

    def _load(self, index):
        offset = index * LANES
        name = f"part{offset}"
        self.source.writeline(f"{name} = T.simd.vld(tree_data[pos + {offset}])")
        if self.partner:
            other = f"part{offset + self.partner}"
            self.source.writeline(
                f"{other} = T.simd.vld(tree_data[pos + {offset + self.partner}])"
            )
            self._add(name, name, other)
        if self.span - offset < LANES:
            self.source.splice(f"""
                tail = T.simd.update_mask({self.span - offset}, 32)
                zero = T.simd.vdup(0.0, "float32", full)
                {name} = T.simd.vsel({name}, zero, tail)
            """)
        return name

    def _fold(self, indices, load, prefix="pair"):
        # Recursing on even and odd indices adds the largest stride first.
        if len(indices) == 1:
            return load(indices[0])
        left = self._fold(indices[::2], load, prefix)
        right = self._fold(indices[1::2], load, prefix)
        return self._add(f"{prefix}{indices[0] * LANES}_{len(indices)}", left, right)

    def render(self):
        vectors = ceildiv(self.span, LANES)
        aligned = ceildiv(self.span, _BLOCK) * _BLOCK
        main = (1 << (aligned.bit_length() - 1)) // LANES
        if main <= _LOCAL:
            return self._fold(range(vectors), self._load)

        # Fold any tail onto the main power-of-two prefix. Each contiguous
        # set of 16 vectors is then reduced to one vector before the next level.
        def load(index):
            value = self._load(index)
            if index + main < vectors:
                self._add(value, value, self._load(index + main))
            return value

        def block(index):
            return self._fold(range(index * _LOCAL, (index + 1) * _LOCAL), load)

        return self._fold(range(main // _LOCAL), block, "block")
