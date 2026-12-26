"""Typed lane accumulators for whole rows and ordered, 64-aligned segments."""

from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch._inductor.utils import ceildiv

from .indexing import TILE_DTYPES
from .resources import LANES, UBAllocation


@contextmanager
def row_vf(source, batched):
    """Emit a distinct VF per dependency barrier, optionally over a batch."""
    source.writeline("with T.SimdVF():")
    if batched:
        with source.indent():
            source.writeline("for local_row in T.serial(valid_rows):")
    with source.indent(2 if batched else 1):
        yield


@dataclass(frozen=True)
class ReductionStore:
    """A padded register address or a dense array of terminal row results."""

    target: str
    packed: bool

    def value(self, source):
        if self.packed:
            source.writeline(
                f'T.simd.vsts({self.target}[local_row], total, out_mask, "ONEPT_B32")'
            )
        else:
            source.writeline(f"T.simd.vsts({self.target}, total, out_mask)")

    def boolean(self, source):
        if self.packed:
            # ONEPT_B8 addresses bytes and requires a byte predicate.
            source.writeline("byte_mask = T.simd.update_mask(1, 8)")
            source.writeline(
                f'T.simd.vsts({self.target}[local_row], T.reinterpret(bits, "uint8x256"), byte_mask, "ONEPT_B8")'
            )
        else:
            source.writeline(f'T.simd.vsts({self.target}, bits, out_mask, "PK4_B32")')

    def index(self, source):
        # Columns fit signed int32. Write one low word and a zero high word.
        source.writeline('zero = T.simd.vdup(0, "int32", full_mask)')
        if self.packed:
            source.splice(f"""
                T.simd.vsts({self.target}_words[local_row * 2], first, out_mask, "ONEPT_B32")
                T.simd.vsts({self.target}_words[local_row * 2 + 1], zero, out_mask, "ONEPT_B32")
            """)
        else:
            source.splice(f"""
                pair = T.simd.vintlv(first, zero)
                words = T.simd.pair_get(pair, 0)
                two = T.simd.update_mask(2, 32)
                T.simd.vsts({self.target}, words, two)
            """)


@dataclass(frozen=True)
class StateSlot:
    name: str
    dtype: torch.dtype
    initial: str

    def broadcast(self):
        return f'T.simd.vdup({self.initial}, "{TILE_DTYPES[self.dtype]}", full_mask)'


@dataclass(frozen=True)
class ReductionSpec:
    """Describe a logical reduction, independent of its output storage."""

    slots: tuple[StateSlot, ...]
    src_dtype: torch.dtype
    outputs: tuple[torch.dtype, ...]

    def carry(self, tile):
        # Only an FP32 scalar backed by a whole register can hold the
        # partial state in place. Keep typed state separate in other cases.
        if len(self.slots) == 1 and tile.buffer.dtype == torch.float32:
            return (tile.name,), ()
        buffers = tuple(
            UBAllocation(f"{tile.name}_{s.name}", LANES, s.dtype) for s in self.slots
        )
        return tuple(b.name for b in buffers), buffers

    def direct(self, width: int) -> bool:
        return False

    def accumulate(self, ops, program, value, *, width):
        raise NotImplementedError

    def finish(self, source, destinations, *, width, indexed_value=False):
        raise NotImplementedError


@dataclass(frozen=True)
class ScalarReduction(ReductionSpec):
    combine: str
    horizontal: str | None

    def direct(self, width: int) -> bool:
        return self.horizontal is not None and width <= LANES

    def accumulate(self, ops, program, value, *, width):
        if self.src_dtype == torch.bool:
            # Materialize a predicate as 0 or 1 and exclude inactive lanes.
            value = ops.to_dtype(value, torch.float32)
        if self.direct(width):
            program.write(f"total = T.simd.{self.horizontal}({value}, mask)", value)
            return
        # Preserve every earlier lane when the final vector is partial.
        valid = ops._emit("T.simd.vsel", value, "identity", "mask")
        program.write(
            f"accumulator = T.simd.{self.combine}(accumulator, {valid}, full_mask)",
            valid,
        )

    def finish(self, source, destinations, *, width, indexed_value=False):
        if self.horizontal:
            source.writeline(
                f"total = T.simd.{self.horizontal}(accumulator, full_mask)"
            )
        else:
            _product(source, width)
        self.store_total(source, destinations)

    def store_total(self, source, destinations):
        source.writeline("out_mask = T.simd.update_mask(1, 32)")
        if self.src_dtype == torch.bool:
            source.writeline('truth = T.simd.vcmps(total, 0.0, out_mask, op="ne")')
            source.writeline('bits = T.simd.vdup(1, "uint32", truth)')
            destinations[torch.bool].boolean(source)
        else:
            destinations[torch.float32].value(source)


def _product(source, width):
    """Pair adjacent partial products, then pairs of pairs, up to 64 lanes."""
    source.writeline('lane = T.simd.vci(0, "int32")')
    # ReduceProd aligns an AR row to eight floats and folds an incomplete
    # power of two onto its prefix before pairing adjacent lanes.
    prev = "accumulator"
    aligned = ceildiv(width, 8) * 8
    main = min(LANES, 1 << (aligned.bit_length() - 1))
    if main < width < LANES:
        source.splice(f"""
            shift = T.simd.vdup({main}, "int32", full_mask)
            partner = T.simd.vxor(lane, shift, full_mask)
            excess = T.simd.vselr(accumulator, partner)
            prefix = T.simd.vmul(accumulator, excess, full_mask)
        """)
        prev = "prefix"
    for k in range(main.bit_length() - 1):
        source.writeline(f'bit{k} = T.simd.vdup({1 << k}, "int32", full_mask)')
        source.writeline(f"idx{k} = T.simd.vxor(lane, bit{k}, full_mask)")
        source.writeline(f"peer{k} = T.simd.vselr({prev}, idx{k})")
        name = "total" if 2 << k == main else f"product{k}"
        source.writeline(f"{name} = T.simd.vmul({prev}, peer{k}, full_mask)")
        prev = name


@dataclass(frozen=True)
class ProductTree:
    """Preserve the order of ReduceProd AR across three or more vectors."""

    width: int

    def scratch(self):
        return UBAllocation(
            "product_data", ceildiv(self.width, LANES) * LANES, torch.float32
        )

    def render(self, source, destinations, *, batched=False):
        # Fold the high tail first, then successive halves. Separate VFs
        # synchronize each read-after-write without a GM workspace.
        vectors = ceildiv(self.width, LANES)
        stride = 1 << ((vectors - 1).bit_length() - 1)
        start = f"local_row * {self.scratch().elements}" if batched else "0"
        while stride:
            with row_vf(source, batched):
                source.splice(f"""
                    full = T.simd.pset(32)
                    for pair in T.serial({vectors - stride}):
                        base = {start} + pair * {LANES}
                        left = T.simd.vld(product_data[base])
                        right = T.simd.vld(product_data[base + {stride * LANES}])
                        folded = T.simd.vmul(left, right, full)
                        T.simd.vsts(product_data[base], folded, full)
                """)
            vectors, stride = stride, stride // 2
        with row_vf(source, batched):
            source.writeline("full_mask = T.simd.pset(32)")
            source.writeline(f"accumulator = T.simd.vld(product_data[{start}])")
            REDUCTIONS["prod"].finish(source, destinations, width=self.width)


@dataclass(frozen=True)
class ArgExtremum(ReductionSpec):
    direction: str

    def accumulate(self, ops, program, value, *, width):
        # Within a lane the old index is always earlier. A first valid
        # infinity can equal the identity, so test the index sentinel too.
        emit = ops._emit
        later = emit("T.simd.vci", "column", '"int32"')
        empty = emit(
            "T.simd.vcmp", "indices", "sentinel", "mask", 'op="eq"', predicate=True
        )
        ordered = emit(
            "T.simd.vcmp",
            "accumulator",
            "accumulator",
            "mask",
            'op="eq"',
            predicate=True,
        )
        nan = emit("T.simd.vcmp", value, value, "mask", 'op="ne"', predicate=True)
        op = "gt" if self.direction == "max" else "lt"
        better = emit(
            "T.simd.vcmp", value, "accumulator", "mask", f'op="{op}"', predicate=True
        )
        take = emit("T.simd.por", nan, better, "mask", predicate=True)
        take = emit("T.simd.por", empty, take, "mask", predicate=True)
        take = emit("T.simd.pand", ordered, take, "mask", predicate=True)
        new_value = emit("T.simd.vsel", value, "accumulator", take)
        new_index = emit("T.simd.vsel", later, "indices", take)
        program.write(f"accumulator = {new_value}", new_value)
        program.write(f"indices = {new_index}", new_index)

    def finish(self, source, destinations, *, width, indexed_value=False):
        # Inactive lanes contain the numeric identity and an invalid index.
        # Find the lowest matching *column*, not the lowest register lane.
        source.splice(f"""
            out_mask = T.simd.update_mask(1, 32)
            isnan = T.simd.vcmp(accumulator, accumulator, full_mask, op="ne")
            safe = T.simd.vsel(identity, accumulator, isnan)
            extreme = T.simd.vc{self.direction}(safe, full_mask)
            best = T.simd.vdupv(extreme, full_mask)
            match = T.simd.vcmp(accumulator, best, full_mask, op="eq")
            matches = T.simd.vsel(indices, sentinel, match)
            numbers = T.simd.vcmin(matches, full_mask)
            nans = T.simd.vsel(indices, sentinel, isnan)
            first_nan = T.simd.vcmin(nans, full_mask)
            found_nan = T.simd.vcmp(first_nan, sentinel, out_mask, op="lt")
            first = T.simd.vsel(first_nan, numbers, found_nan)
        """)
        if torch.float32 in destinations:
            # Gather-based eager kernels preserve the first zero's sign.
            # Other rows preserve the horizontal operation's signed zero.
            source.splice(f"""
                chosen = T.simd.vdupv(first, full_mask)
                low = T.simd.vdup({LANES - 1}, "int32", full_mask)
                winner = T.simd.vand(chosen, low, full_mask)
                original = T.simd.vselr(accumulator, winner)
                total = {"original" if indexed_value else "T.simd.vsel(original, best, found_nan)"}
            """)
            destinations[torch.float32].value(source)
        if torch.int64 in destinations:
            destinations[torch.int64].index(source)


def _scalar(initial, combine, horizontal, dtype=torch.float32):
    slot = StateSlot("accumulator", torch.float32, initial)
    return ScalarReduction((slot,), dtype, (dtype,), combine, horizontal)


def _arg(direction, with_value):
    slots = (
        StateSlot("accumulator", torch.float32, _EXTREMA[direction]),
        StateSlot("indices", torch.int32, str(torch.iinfo(torch.int32).max)),
    )
    outputs = (torch.float32, torch.int64) if with_value else (torch.int64,)
    return ArgExtremum(slots, torch.float32, outputs, direction)


_EXTREMA = {"max": 'float("-inf")', "min": 'float("inf")'}
REDUCTIONS = {
    "sum": _scalar("0.0", "vadd", "vcadd"),
    "max": _scalar(_EXTREMA["max"], "vmax", "vcmax"),
    "min": _scalar(_EXTREMA["min"], "vmin", "vcmin"),
    "prod": _scalar("1.0", "vmul", None),
    "any": _scalar("0.0", "vmax", "vcmax", torch.bool),
    "argmax": _arg("max", False),
    "argmin": _arg("min", False),
    "argmax_with_value": _arg("max", True),
    "argmin_with_value": _arg("min", True),
}
