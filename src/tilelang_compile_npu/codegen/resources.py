"""Per-core memory capacities and SIMD register pressure on Ascend."""

from dataclasses import dataclass
from itertools import accumulate

import cann_cann
import torch

CUBE_BLOCK = 16  # Rows or columns in a Cube fractal.
LANES = 64  # One 256-byte SIMD register in FP32.
DMA_ALIGNMENT = 32  # Bytes.
# Ascend 950 register counts guide unrolling. Exceeding them can cause
# spilling, but does not imply any particular VF stack size or a compile error.
VECTOR_REGISTERS = 32
MASK_REGISTERS = 8


@dataclass(frozen=True)
class CubeCapacity:
    """Per-core bytes, with Ascend 950 defaults for offline planning."""

    l0a_bytes: int = 64 * 1024
    l0b_bytes: int = 64 * 1024
    l0c_bytes: int = 256 * 1024
    l1_bytes: int = 512 * 1024


def cube_capacity(soc: str) -> CubeCapacity:
    """Read all four byte counts from the same target platform file."""
    defaults = CubeCapacity()
    if not soc:
        return defaults
    try:
        spec = cann_cann.platform_config(npu_name=soc).ai_core_spec
    except (cann_cann.CannCannError, OSError, ValueError):
        return defaults

    def size(value: int | None, default: int) -> int:
        return value if value is not None and value > 0 else default

    return CubeCapacity(
        l0a_bytes=size(spec.l0_a_size, defaults.l0a_bytes),
        l0b_bytes=size(spec.l0_b_size, defaults.l0b_bytes),
        l0c_bytes=size(spec.l0_c_size, defaults.l0c_bytes),
        l1_bytes=size(spec.l1_size, defaults.l1_bytes),
    )


def vector_ub_capacity(soc: str) -> int | None:
    """Query per-core UB bytes for the target SoC without probing the device."""
    if not soc:
        return None
    try:
        capacity = cann_cann.ub_size(npu_name=soc)
    except (cann_cann.CannCannError, OSError, ValueError):
        # Offline codegen and some CANN packages have no matching SoC file.
        return None
    return int(capacity) if capacity > 0 else None


@dataclass(frozen=True)
class UBAllocation:
    name: str
    elements: int  # Physical extent after padding, including inactive SIMD lanes.
    dtype: torch.dtype
    versions: int = 1

    @property
    def bytes(self) -> int:
        return self.elements * self.dtype.itemsize * self.versions


class UBBudgetExceeded(NotImplementedError):
    """The requested group has no supported tiling within its per-core budget."""


@dataclass(frozen=True)
class UBUsage:
    allocations: tuple[UBAllocation, ...]

    @property
    def total_bytes(self) -> int:
        # Each T.alloc_shared is live for the kernel. Only rotating DMA buffers
        # have multiple versions. Do not discount hypothetical lifetime reuse.
        return sum(tile.bytes for tile in self.allocations)

    def check(self, ub_capacity_bytes: int | None) -> None:
        if ub_capacity_bytes is not None and self.total_bytes > ub_capacity_bytes:
            raise UBBudgetExceeded(
                f"TileLang needs {self.total_bytes} UB bytes per core, "
                f"capacity is {ub_capacity_bytes} bytes"
            )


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

    def record(self, name, operands, *, predicate=False):
        step = len(self.last_use)
        for operand in operands:
            if operand in self.last_use:
                self.last_use[operand] = step
        self.last_use[name] = step
        if predicate:
            self.predicates.add(name)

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
