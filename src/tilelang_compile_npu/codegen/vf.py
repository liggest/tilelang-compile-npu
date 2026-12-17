"""Estimate live SIMD registers for the loop inside one Row SimdVF."""

from dataclasses import dataclass
from itertools import accumulate

import torch

# Ascend 950 register counts guide unrolling. Exceeding them can cause
# spilling, but does not imply any particular VF stack size or a compile error.
VECTOR_REGISTERS = 32
MASK_REGISTERS = 8


@dataclass(frozen=True)
class VFPressure:
    """Peak live registers for the body of one chunk, including its tail mask."""

    vectors: int
    masks: int

    def peak(self, copies: int, *, reduction: bool) -> tuple[int, int]:
        # Assume the compiler may overlap all unrolled copies. The identity,
        # accumulator and full mask are shared by all chunks of a reduction.
        return (
            self.vectors * copies + (2 if reduction else 0),
            self.masks * copies + (1 if reduction else 0),
        )

    def allows_unroll(self, chunks: int, *, reduction: bool) -> bool:
        vectors, masks = self.peak(chunks, reduction=reduction)
        return vectors <= VECTOR_REGISTERS and masks <= MASK_REGISTERS


class VFRegisterTrace:
    """Track last use of each SIMD result in emission order during replay."""

    def __init__(self):
        self.last_use: dict[str, int] = {}
        self.predicates: set[str] = set()
        self.rounding: list[tuple[str, torch.dtype]] = []

    def record(self, name, operands, *, predicate=False, rounding=None):
        step = len(self.last_use)
        for operand in operands:
            if operand in self.last_use:
                self.last_use[operand] = step
        self.last_use[name] = step
        if predicate:
            self.predicates.add(name)
        if rounding is not None:
            self.rounding.append((name, rounding))

    def pressure(self) -> VFPressure:
        # Count source and destination together at the instruction that
        # consumes a value. Reuse after the last use contributes no pressure.
        vectors = [0] * (len(self.last_use) + 1)
        masks = [0] * len(vectors)
        for start, (name, end) in enumerate(self.last_use.items()):
            delta = masks if name in self.predicates else vectors
            delta[start] += 1
            delta[end + 1] -= 1
        return VFPressure(max(accumulate(vectors)), 1 + max(accumulate(masks)))
