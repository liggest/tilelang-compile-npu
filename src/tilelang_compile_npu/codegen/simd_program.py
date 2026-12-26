"""Schedule register operations inside one SIMD scope, after its stores are known."""

from dataclasses import dataclass
from itertools import count

import torch
from torch._inductor.utils import IndentedBuffer

from .indexing import FLOAT_DTYPES
from .resources import LANES, VFPressure


def emit_ub_zero(source, tile: str, dtype: torch.dtype, start: int, count: int):
    """Clear an aligned span of a flat floating-point UB tile."""
    assert count > 0 and start % LANES == count % LANES == 0
    # SimdVF T.fill requires whole 256-byte registers on Ascend. An explicit
    # mask also covers 64-element B16 tiles and avoids short stores on PTO.
    register = LANES * torch.float32.itemsize // dtype.itemsize
    lanes = register if count % register == 0 else LANES
    source.splice(f"""
        with T.SimdVF():
            zero_mask = T.simd.update_mask({lanes}, {dtype.itemsize * 8})
            zero = T.simd.vdup(0.0, "{FLOAT_DTYPES[dtype]}", zero_mask)
            for z in T.serial({count // lanes}):
                T.simd.vsts({tile}[{start} + z * {lanes}], zero, zero_mask, extent={lanes})
    """)


@dataclass
class _Instruction:
    name: str | None
    expression: str
    operands: tuple[str, ...] = ()
    fma: bool = False


@dataclass(frozen=True)
class SimdSchedule:
    body: IndentedBuffer
    pressure: VFPressure


class SimdProgram:
    """Keep logical results immutable until the last use in this particular VF."""

    def __init__(self, prefix, counter=None):
        self.prefix = prefix
        self.counter = count() if counter is None else counter
        self.instructions = []
        self.definitions = {}
        self.predicates = set()

    def emit(self, expression: str) -> str:
        name = f"{self.prefix}{next(self.counter)}"
        inst = _Instruction(name, expression)
        self.definitions[name] = inst
        self.instructions.append(inst)
        return name

    def record(self, name, args, *, predicate=False, op=None):
        """Attach dependencies to an emitted expression without parsing its text."""
        inst = self.definitions[name]
        inst.fma = op == "fma"
        # Keep all three FMA arguments, including loop-invariant registers that
        # belong to an enclosing scope. Only local definitions can be reused.
        inst.operands = (
            args[:3] if inst.fma else tuple(a for a in args if a in self.definitions)
        )
        if predicate:
            self.predicates.add(name)

    def write(self, statement: str, *operands: str) -> None:
        """Record a side effect and the registers it reads at this point."""
        self.instructions.append(_Instruction(None, statement, operands))

    def _lower_fma(self, inst, live):
        # vmadd overwrites a multiplier, vmula the addend. Preserve x,y
        # order and prefer x when both die, as in the Horner chains.
        x, y, z = inst.operands
        overwrite_x = x in self.definitions and x not in live
        overwrite_z = z in self.definitions and z not in live
        if not overwrite_x and overwrite_z:
            target, op, a, b = z, "vmula", x, y
        else:
            target, op, a, b = x, "vmadd", y, z
        # alloc_var is a writable logical result, even for fma(x,x,x).
        # The backend can coalesce the assignment if target dies here.
        name = inst.name
        lines = (
            f'{name} = T.simd.alloc_var("float32")',
            f"{name} = {target}",
            f"T.simd.{op}({name}, {a}, {b}, mask)",
        )
        return lines, overwrite_x or overwrite_z

    def schedule(
        self, *, outputs=None, unavailable=(), shared_vectors=()
    ) -> SimdSchedule:
        # Pointwise stages select a separate backwards slice for each set of
        # stores. Row and matmul statements already occur in execution order.
        live = set(outputs or ())
        blocked = set(unavailable)
        blocks = []
        vectors = tied = masks = copies = 0
        for inst in reversed(self.instructions):
            name = inst.name
            if name is not None:
                if outputs is not None and name not in live:
                    continue
                if name in blocked:
                    raise NotImplementedError(
                        "TileLang cannot stage dependent indirect reads"
                    )
                live.discard(name)
            reuse = False
            if inst.fma:
                lines, reuse = self._lower_fma(inst, live)
                copies += not reuse
            elif name is not None:
                lines = (f"{name} = {inst.expression}",)
            else:
                lines = (inst.expression,)
            blocks.append(lines)
            # Keep the original operands for FMA lowering and explicit writes.
            # Outer definitions stay live across all copies of the inner loop.
            live.update(inst.operands)
            if shared_vectors:
                live.difference_update(shared_vectors)
            # The conservative peak includes both source and destination.
            # Even if the compiler cannot coalesce them, unrolling stays safe.
            predicates = len(live & self.predicates)
            peak = (
                len(live)
                - predicates
                + (name is not None and name not in self.predicates)
            )
            vectors = max(vectors, peak)
            tied = max(tied, peak - reuse)
            masks = max(masks, predicates + (name in self.predicates))
        body = IndentedBuffer()
        for lines in reversed(blocks):
            body.writelines(lines)
        pressure = VFPressure(
            vectors,
            1 + masks,
            reuse_savings=vectors - tied,
            protected_copies=copies,
            shared_vectors=len(shared_vectors),
        )
        return SimdSchedule(body, pressure)
