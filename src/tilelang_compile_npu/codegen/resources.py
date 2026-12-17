"""Per-core unified buffer storage of the Vector kernel's explicit tiles."""

from dataclasses import dataclass

import cann_cann
import torch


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
