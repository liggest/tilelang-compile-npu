"""Plan pointwise DMA tiles and their per-core UB allocations."""

from dataclasses import dataclass
from math import prod

from .indexing import SCALE_GROUP_SIZE, Access
from .resources import UBAllocation, UBUsage

LANES = 64
MAX_TILE_SIZE = 1024
DMA_ALIGNMENT = 32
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

    def has_shared_dense_input(self) -> bool:
        return len(self.dense_reads) == 2 and not self.dense_reads[0].isdisjoint(
            self.dense_reads[1]
        )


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
) -> PointwisePlan:
    """Keep the existing tile choice unless the UB budget requires a smaller one."""
    numel = prod(output_shape)
    accesses = [access for _, access, _ in (*reads, *writes)]
    kinds = {access.kind for access in accesses}
    width = output_shape[-1] if kinds - {"dense", "scalar"} else numel
    packed = (
        allow_packing
        and "bias" in kinds
        and kinds <= {"dense", "scalar", "bias"}
        and LANES % width == 0
        and all(
            width * access.dtype.itemsize % DMA_ALIGNMENT == 0
            for access in accesses
            if access.kind != "scalar"
        )
    )
    # Packed rows can span a masked final register. Other inputs use the old
    # floor rule to keep small grids distributed over the available cores.
    grid_elements = max_blocks * LANES
    registers = numel // grid_elements
    if packed:
        width = numel
        registers = (numel + grid_elements - 1) // grid_elements
    grouped = bool(kinds.intersection(GROUP_BROADCASTS))
    tile_size = LANES if grouped else min(MAX_TILE_SIZE, max(1, registers) * LANES)

    while True:
        tile_step = SCALE_GROUP_SIZE if grouped else tile_size
        tiles_per_row = (width + tile_step - 1) // tile_step
        count = numel // width * tiles_per_row if width else 0
        grid = min(count, max_blocks)
        rounds = (count + grid - 1) // grid if grid else 0
        versions = 2 if rounds > 1 else 1
        inputs = []
        allocations = []
        for name, access, tile in reads:
            bias = access.kind == "bias"
            invariant = access.kind == "scalar" or (
                bias and (packed or output_shape[-1] <= tile_step)
            )
            inputs.append(PointwiseInput(name, access, tile, invariant))
            elements = LANES if scalar_load(access) or (packed and bias) else tile_size
            allocations.append(
                UBAllocation(tile, elements, access.dtype, 1 if invariant else versions)
            )
        allocations.extend(
            UBAllocation(tile, tile_size, access.dtype, versions)
            for _, access, tile in writes
        )
        ub = UBUsage(tuple(allocations))
        # Shrinking can add a pipeline round or turn a resident bias into a
        # rotating buffer. Recompute both before accepting each candidate.
        if (
            ub_capacity_bytes is None
            or ub.total_bytes <= ub_capacity_bytes
            or tile_size == LANES
        ):
            ub.check(ub_capacity_bytes)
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
        tile_size -= LANES
