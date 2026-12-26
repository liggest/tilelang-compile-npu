"""Per-core memory capacities and SIMD register pressure on Ascend."""

from dataclasses import dataclass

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

    # Physical coalescing is backend-dependent. Keep the conservative peak
    # for scheduling and report the potential saving separately for tuning.
    reuse_savings: int = 0
    protected_copies: int = 0
    shared_vectors: int = 0  # Defined once in the enclosing SIMD scope.

    def peak(
        self, copies: int, *, reduction: bool, assume_reuse: bool = False
    ) -> tuple[int, int]:
        # Assume the compiler may overlap all unrolled copies. The identity,
        # accumulator and full mask are shared by all chunks of a reduction.
        vectors = self.vectors - self.reuse_savings if assume_reuse else self.vectors
        return (
            self.shared_vectors + vectors * copies + (2 if reduction else 0),
            self.masks * copies + (1 if reduction else 0),
        )

    def allows_unroll(self, chunks: int, *, reduction: bool) -> bool:
        vectors, masks = self.peak(chunks, reduction=reduction)
        return vectors <= VECTOR_REGISTERS and masks <= MASK_REGISTERS
