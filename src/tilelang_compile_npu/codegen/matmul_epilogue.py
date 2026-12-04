"""Replay a Cube matmul's same-row epilogue into its two Vector subcores."""

import sympy
import torch
from torch._inductor.utils import IndentedBuffer
from torch._inductor.virtualized import V

from .fusion import _pointwise_domain
from .indexing import FLOAT_DTYPES, loop_indices, plan_access
from .ops import TileLangOpsHandler


class MatmulEpilogue:
    lanes = 64

    def __init__(self, plan, mm, args, eliminated):
        self.mm = mm
        self.eliminated = eliminated
        self.removed_buffers = set()
        self.args = args
        self.values = {}
        self.index = sympy.Symbol("tilelang_index", integer=True, nonnegative=True)
        self.shape = (plan.m, plan.n)
        self.tile_n = plan.tile_n
        self.valid_rows = min(plan.m, plan.tile_m)
        self.half_rows = (self.valid_rows + 1) // 2
        self.cube_rows = 2 * self.half_rows
        # vld reads a full register, even on the last row of a narrow N tile.
        self.ub_rows = self.half_rows + self.lanes // self.tile_n - 1
        self.allocations = IndentedBuffer()
        self.allocations.writeline(
            f'acc_ub = T.alloc_shared(({self.ub_rows}, {self.tile_n}), "float32")'
        )
        self.loads = IndentedBuffer()
        self.compute = IndentedBuffer()
        self.stores = IndentedBuffer()
        self.num_registers = 0
        self.ops = TileLangOpsHandler(emit=self.emit, load=self.load, store=self.store)

    def emit(self, expression):
        name = f"post_reg{self.num_registers}"
        self.num_registers += 1
        self.compute.writeline(f"{name} = {expression}")
        return name

    def load(self, name, index):
        access = plan_access(V.graph, name, index, self.index, self.shape)
        same_row = access.kind == "dense" and access.shape == self.shape
        bias = access.shape == (self.shape[1],) and access.kind in ("bias", "dense")
        if (same_row or bias) and name in self.values:
            return self.values[name]

        if name == self.mm and same_row:
            acc = self.ops.load_vector("acc_flat[offset]", torch.float32)
            # An unfused consumer reads the low-precision mm result. Preserve
            # that rounding before the scheduler's pointwise arithmetic.
            value = self.ops.to_storage(acc, access.dtype)
        elif bias:
            param = self.args.bind(name, access.shape, access.dtype)
            value = self._load_row_bias(param, access.dtype)
        else:
            raise NotImplementedError("TileLang matmul epilogues require a row bias")
        self.values[name] = value
        return value

    def _load_row_bias(self, param, dtype):
        tile = f"{param}_ub"
        tn = self.tile_n
        self.allocations.writeline(
            f'{tile} = T.alloc_shared(({self.lanes},), "{FLOAT_DTYPES[dtype]}")'
        )
        if tn < self.lanes:
            self.loads.writeline(f"T.fill({tile}[{tn}:], 0)")
        self.loads.writeline(f"T.copy({param}[col:col + {tn}], {tile}[:{tn}])")
        return self.ops.load_vector(f"{tile}[0]", dtype)

    def addmm(self, dtype, bias):
        # This addmm path adds row bias before the output conversion.
        value = self.ops.load_vector("acc_flat[offset]", torch.float32)
        if bias is not None:
            param = self.args.bind(
                bias.get_name(),
                (self.shape[1],),
                dtype,
                parameter="bias",
                layout=bias.get_layout(),
            )
            value = self.ops.add(value, self._load_row_bias(param, dtype))
        self._store(self.mm, dtype, value)

    def store(self, name, index, value, mode=None):
        access = plan_access(V.graph, name, index, self.index, self.shape)
        if mode is not None or access.kind != "dense" or access.shape != self.shape:
            raise NotImplementedError("TileLang requires same-row epilogue stores")
        self._store(name, access.dtype, value)

    def _store(self, name, dtype, value):
        value = self.ops.to_storage(value, dtype)
        self.values[name] = value
        if name in self.eliminated:
            self.removed_buffers.add(name)
            return

        param = self.args.bind(name, self.shape, dtype)
        tile = f"{param}_ub"
        tn = self.tile_n
        self.allocations.writeline(
            f'{tile} = T.alloc_shared(({self.half_rows}, {tn}), "{FLOAT_DTYPES[dtype]}")'
        )
        self.compute.writeline(
            self.ops.render_vector_store(f"{tile}[vector, 0]", value)
        )
        self.stores.writeline(
            f"T.copy({tile}[:valid_rows, :], "
            f"{param}[out_row:out_row + valid_rows, col:col + {tn}])"
        )

    def replay(self, nodes):
        for node in nodes:
            if _pointwise_domain(node) != self.shape:
                raise NotImplementedError("TileLang requires a same-shape epilogue")
            sizes, _ = node.get_ranges()
            with V.set_ops_handler(self.ops):
                node._body(loop_indices(sizes, self.index), [])

    def emit_tile(self, source):
        tn = self.tile_n
        source.writeline(
            f"T.dual_copy(acc[:{self.cube_rows}, :], acc_ub[:{self.half_rows}, :])"
        )
        if self.ub_rows > self.half_rows:
            source.writeline(f"T.fill(acc_ub[{self.half_rows}:, :], 0)")
        source.splice(self.loads)
        source.splice(f"""
            with T.SimdVF():
                acc_flat = T.reshape(acc_ub, ({self.ub_rows * tn},))
                for vector in T.serial({self.half_rows}):
                    offset = vector * {tn}
                    mask = T.simd.update_mask({tn}, 32)
        """)
        with source.indent(2):
            source.splice(self.compute)
        for subcore, rows in enumerate(
            (self.half_rows, self.valid_rows - self.half_rows)
        ):
            if rows:
                source.writeline(f"if sid == {subcore}:")
                with source.indent():
                    source.writeline(f"out_row = row + {subcore * self.half_rows}")
                    source.writeline(f"valid_rows = {rows}")
                    source.splice(self.stores)
