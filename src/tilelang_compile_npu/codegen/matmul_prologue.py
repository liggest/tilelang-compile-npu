"""Replay a dense Cube input's Vector producer and stage its tile in L1."""

import sympy
from torch._inductor.utils import IndentedBuffer
from torch._inductor.virtualized import V

from .fusion import _pointwise_domain
from .indexing import FLOAT_DTYPES, loop_indices, plan_access
from .ops import TileLangOpsHandler

# UB-to-L1 uses a 32x32 NZ tile. Each AIV packs 16 rows and a K32 slice.
PROLOGUE_TILE = 32


def supports_matmul_prologue(plan, slot):
    return (
        (slot == 0 or plan.rhs_transposed)
        and plan.m == plan.n == PROLOGUE_TILE
        and plan.k >= 2 * PROLOGUE_TILE
        and plan.k % PROLOGUE_TILE == 0
    )


class MatmulPrologue:
    """Accept one broadcast multiply for either physical [rows,K] input."""

    def __init__(self, template, producer):
        self.plan = template.plan
        self.producer = producer
        outputs = producer.get_buffer_names()
        if len(outputs) != 1:
            raise NotImplementedError("TileLang requires one matmul prologue output")
        (self.output,) = outputs
        slots = [
            slot
            for slot, value in enumerate(template.inputs)
            if value.get_name() == self.output
        ]
        if (
            len(slots) != 1
            or self.output not in template.get_allowed_prologue_inps()
            or not supports_matmul_prologue(self.plan, slots[0])
        ):
            raise NotImplementedError("TileLang requires one aligned matmul input")
        (self.slot,) = slots
        self.shape = (
            self.plan.rhs_storage_shape if self.slot else (self.plan.m, self.plan.k)
        )
        self.index = sympy.Symbol("tilelang_index", integer=True, nonnegative=True)
        self.inputs = {}
        self.allocations = IndentedBuffer()
        self.invariants = IndentedBuffer()
        self.compute = IndentedBuffer()
        self.simd = self.compute
        self.num_registers = 0
        self.stored = False
        self.ops = TileLangOpsHandler(emit=self.emit, load=self.load, store=self.store)

    def emit(self, expression):
        name = f"pre_reg{self.num_registers}"
        self.num_registers += 1
        self.simd.writeline(f"{name} = {expression}")
        return name

    def load(self, name, index):
        access = plan_access(V.graph, name, index, self.index, self.shape)
        if (
            access.dtype != self.plan.dtype
            or (access.kind, access.shape)
            not in (("dense", self.shape), ("bias", (self.plan.k,)))
            or access.kind in self.inputs
        ):
            raise NotImplementedError(
                "TileLang matmul prologues require [rows,K] and [K]"
            )
        self.inputs[access.kind] = name
        if access.kind == "dense":
            return self.ops.load_vector("input_ub[input_row, 0]", access.dtype)
        self.simd = self.invariants
        scale = self.ops.as_fp32(self.ops.load_vector("scale_ub[0]", access.dtype))
        self.simd = self.compute
        return scale

    def store(self, name, index, value, mode=None):
        access = plan_access(V.graph, name, index, self.index, self.shape)
        if (
            name != self.output
            or self.stored
            or mode is not None
            or access.kind != "dense"
            or access.shape != self.shape
            or access.dtype != self.plan.dtype
        ):
            raise NotImplementedError("TileLang requires a dense matmul prologue store")
        value = self.ops.to_storage(value, access.dtype)
        self.compute.writeline(
            self.ops.render_vector_store("scaled_ub[input_row, 0]", value)
        )
        self.stored = True

    def replay(self, args):
        producer = self.producer
        if (
            _pointwise_domain(producer) != self.shape
            or {
                op
                for op in producer._body.op_counts
                if op not in {"load", "store", "output"}
            }
            != {"mul"}
            or producer._body.op_counts["mul"] != 1
        ):
            raise NotImplementedError(
                "TileLang matmul prologues require a broadcast multiply"
            )
        sizes, _ = producer.get_ranges()
        with V.set_ops_handler(self.ops):
            producer._body(loop_indices(sizes, self.index), [])
        if not self.stored or self.inputs.keys() != {"dense", "bias"}:
            raise NotImplementedError(
                "TileLang matmul prologue is missing a load or store"
            )

        self.dense = args.bind(self.inputs["dense"], self.shape, self.plan.dtype)
        self.scale = args.bind(self.inputs["bias"], (self.plan.k,), self.plan.dtype)
        tile = PROLOGUE_TILE
        rows = self.shape[0] // 2
        dtype = FLOAT_DTYPES[self.plan.dtype]
        # Full-register loads can read past the end of a K32 slice.
        self.allocations.splice(f'''
            input_ub = T.alloc_shared(({rows + 1}, {tile}), "{dtype}")
            scale_ub = T.alloc_shared(({2 * tile},), "{dtype}")
            scaled_ub = T.alloc_shared(({rows}, {tile}), "{dtype}")
        ''')

    def emit_tile(self, source):
        tile = PROLOGUE_TILE
        rows = self.shape[0] // 2
        axis, l1 = ("col", "b_l1") if self.slot else ("row", "a_l1")
        source.splice(f"""
            T.dual_copy({self.dense}[{axis}:{axis} + {2 * rows}, kk:kk + {tile}], input_ub[:{rows}, :])
            T.copy({self.scale}[kk:kk + {tile}], scale_ub[:{tile}])
            with T.SimdVF():
                mask = T.simd.update_mask({tile}, 32)
        """)
        with source.indent():
            source.splice(self.invariants)
            source.writeline(f"for input_row in T.serial({rows}):")
            with source.indent():
                source.splice(self.compute)
        source.writeline(f"T.dual_copy(scaled_ub, {l1})")
