"""Replay one Cube operand's pointwise producer on its L1 tile."""

from itertools import count

import sympy
import torch
from torch._inductor.virtualized import V

from .fusion import _pointwise_domain
from .indexing import FLOAT_DTYPES, loop_indices, plan_access
from .ops import TileLangOpsHandler
from .resources import CUBE_BLOCK, DMA_ALIGNMENT, LANES, UBAllocation
from .simd_program import SimdProgram


class MatmulPrologue:
    """Stage one private dense operand, with a Vector tile per AIV."""

    def __init__(self, template, producer):
        self.producer = producer
        outputs = producer.get_buffer_names()
        if len(outputs) != 1:
            raise NotImplementedError("TileLang requires one matmul prologue output")
        (self.output,) = outputs
        slots = [
            slot
            for slot, value in enumerate(template.inputs[:2])
            if value.get_name() == self.output
        ]
        self.dtype = template.plan.dtype
        if len(slots) != 1 or self.output not in template.get_allowed_prologue_inps():
            raise NotImplementedError("TileLang requires a supported matmul operand")
        (self.slot,) = slots
        self.shape = tuple(map(int, template.inputs[self.slot].get_size()))
        self.staged = f"pre{self.slot}_staged"
        self.allocations = []
        registers = count()
        self.invariants = SimdProgram(f"pre{self.slot}_reg", registers)
        self.compute = SimdProgram(f"pre{self.slot}_reg", registers)
        self.stored = False
        self.values = {}
        self.loads = []
        self.ops = TileLangOpsHandler(
            emit=self.compute.emit,
            record=self.compute.record,
            load=self.load,
            store=self.store,
        )
        self.bias_ops = TileLangOpsHandler(
            emit=self.invariants.emit,
            record=self.invariants.record,
            load=None,
            store=None,
        )

    def load(self, name, index):
        access = plan_access(V.graph, name, index, self.index, self.shape)
        dense = access.kind == "dense" and access.shape == self.shape
        bias = access.kind in ("dense", "bias") and access.shape == (self.shape[1],)
        if not (dense or bias):
            raise NotImplementedError(
                "TileLang matmul prologues require a dense operand or a column vector"
            )
        kind = "dense" if dense else "bias"
        key = name, kind
        if key not in self.values:
            param = self.args.bind(name, access.shape, access.dtype)
            tile = f"pre{self.slot}_{param}_ub"
            self.loads.append((param, tile, kind))
            if dense:
                # The FP32 computation reads up to 64 lanes even on a narrow tile.
                extra_rows = (LANES - 1) // self.width
                self.allocations.append(
                    (tile, (self.half_rows + extra_rows, self.width), access.dtype)
                )
                value = self.ops.load_vector(f"{tile}[input_row, 0]", access.dtype)
            else:
                self.allocations.append((tile, (LANES,), access.dtype))
                value = self.bias_ops.as_fp32(
                    self.bias_ops.load_vector(f"{tile}[0]", access.dtype)
                )
            self.values[key] = value
        return self.values[key]

    def store(self, name, index, value, mode=None):
        access = plan_access(V.graph, name, index, self.index, self.shape)
        if (
            name != self.output
            or self.stored
            or mode is not None
            or access.kind != "dense"
            or access.shape != self.shape
            or access.dtype != self.dtype
        ):
            raise NotImplementedError("TileLang requires a dense matmul prologue store")
        value = self.ops.to_storage(value, self.dtype)
        statement, reads = self.ops.render_vector_store(
            f"{self.staged}[input_row, 0]", value
        )
        self.compute.write(statement, *reads)
        self.stored = True

    def replay(self, args, plan):
        self.args = args
        self.index = sympy.Symbol("tilelang_index", integer=True, nonnegative=True)
        if not self.slot:
            self.row, self.col, tile_rows, self.width = (
                "row",
                "kk",
                plan.tile_m,
                plan.tile_k,
            )
        elif plan.rhs_transposed:
            self.row, self.col, tile_rows, self.width = (
                "col",
                "kk",
                plan.tile_n,
                plan.tile_k,
            )
        else:
            self.row, self.col, tile_rows, self.width = (
                "kk",
                "col",
                plan.tile_k,
                plan.tile_n,
            )
        self.half_rows = tile_rows // 2
        # The eight-column FP32 C0 makes the 16-column short-row copy a
        # multi-column NZ scatter, which requires at least 16 rows per AIV.
        if self.dtype == torch.float32 and self.half_rows < CUBE_BLOCK:
            raise NotImplementedError(
                "TileLang FP32 matmul prologues require 16 rows per AIV"
            )
        # Multi-column NZ scatter needs 16 rows per AIV. An eight-row
        # partition uses the direct copy of a single 16-column C0 instead.
        piece_width = CUBE_BLOCK if self.half_rows < CUBE_BLOCK else LANES
        self.pieces = max(1, self.width // piece_width)
        self.width = min(self.width, piece_width)
        self.partial_rows = self.shape[0] % tile_rows != 0
        self.partial_cols = self.shape[1] % (self.pieces * self.width) != 0
        self.allocations.append((self.staged, (self.half_rows, self.width), self.dtype))

        producer = self.producer
        if _pointwise_domain(producer) != self.shape:
            raise NotImplementedError("TileLang requires a same-shape matmul prologue")
        sizes, _ = producer.get_ranges()
        with V.set_ops_handler(self.ops):
            producer._body(loop_indices(sizes, self.index), [])
        if not self.stored or not any(kind == "dense" for _, kind in self.values):
            raise NotImplementedError(
                "TileLang requires a dense prologue load and store"
            )

    def nz_scratch(self, versions: int):
        # TileLang's InsertND2NZ pass adds an NZ buffer with pitch rows+1.
        # A single C0 can go directly to L1. Pieces reuse the same buffer.
        if self.width * self.dtype.itemsize > DMA_ALIGNMENT:
            yield UBAllocation(
                f"pre{self.slot}_nz",
                (self.half_rows + 1) * self.width,
                self.dtype,
                versions=versions,
            )

    def emit_tile(self, source, *, full_k):
        l1 = "b_l1" if self.slot else "a_l1"
        if self.pieces == 1:
            self._emit_piece(source, self.col, l1, full_k)
        else:
            piece = f"pre{self.slot}_piece"
            offset = f"{piece} * {self.width}"
            source.writeline(f"for {piece} in T.unroll({self.pieces}):")
            with source.indent():
                self._emit_piece(
                    source,
                    f"{self.col} + {offset}",
                    f"{l1}[:, {offset}:{offset} + {self.width}]",
                    full_k,
                )

    def _emit_piece(self, source, col, destination, full_k):
        # During full K steps only the output axis can be short. Test that
        # axis once per piece. A peeled K tail always needs the clipped path.
        partial_rows = self.partial_rows and not (full_k and self.row == "kk")
        partial_cols = self.partial_cols and not (full_k and self.col == "kk")
        rows = 2 * self.half_rows
        if not partial_rows and not partial_cols:
            self._emit_compute(
                source, self.row, col, self.half_rows, self.width, dual=True
            )
        elif full_k and self.shape[0] >= rows and self.shape[1] >= self.width:
            if partial_rows:
                source.writeline(f"if {self.row} + {rows} <= {self.shape[0]}:")
            else:
                source.writeline(f"if {col} + {self.width} <= {self.shape[1]}:")
            with source.indent():
                self._emit_compute(
                    source, self.row, col, self.half_rows, self.width, dual=True
                )
            source.writeline("else:")
            with source.indent():
                self._emit_partial(source, col, partial_rows, partial_cols)
        else:
            self._emit_partial(source, col, partial_rows, partial_cols)
        # Both AIVs participate, including an entirely padded partition.
        source.writeline(f"T.dual_copy({self.staged}, {destination})")

    def _emit_partial(self, source, col, partial_rows, partial_cols):
        rows, width = self.half_rows, self.width
        row = f"pre{self.slot}_row"
        source.writeline(f"{row} = {self.row} + sid * {self.half_rows}")
        if partial_rows:
            rows = f"pre{self.slot}_rows"
            source.writeline(
                f"{rows} = T.min({self.half_rows}, {self.shape[0]} - {row})"
            )
        if partial_cols:
            width = f"pre{self.slot}_cols"
            source.writeline(
                f"{width} = T.min({self.width}, {self.shape[1]} - ({col}))"
            )
        # T.fill lowers to scalar UB stores here. Clear whole vectors, then
        # store only valid lanes so bias or NaN cannot change the padding.
        size = self.half_rows * self.width
        lanes = LANES * torch.float32.itemsize // self.dtype.itemsize
        assert size % lanes == 0
        source.splice(f"""
            with T.SimdVF():
                flat = T.reshape({self.staged}, ({size},))
                full = T.simd.update_mask({lanes}, {self.dtype.itemsize * 8})
                zero = T.simd.vdup(0.0, "{FLOAT_DTYPES[self.dtype]}", full)
                for z in T.serial({size // lanes}):
                    T.simd.vsts(flat[z * {lanes}], zero, full)
        """)
        source.writeline(f"if T.min({rows}, {width}) > 0:")
        with source.indent():
            self._emit_compute(source, row, col, rows, width, dual=False)

    def _emit_compute(self, source, row, col, rows, width, *, dual):
        cols = f"{col}:{col} + {width}"
        for param, tile, kind in self.loads:
            if kind == "bias":
                source.writeline(f"T.copy({param}[{cols}], {tile}[:{width}])")
            elif not dual:
                source.writeline(
                    f"T.copy({param}[{row}:{row} + {rows}, {cols}], {tile}[:{rows}, :{width}])"
                )
            else:
                source.writeline(
                    f"T.dual_copy({param}[{row}:{row} + {2 * rows}, {cols}], {tile}[:{rows}, :])"
                )
        source.writeline("with T.SimdVF():")
        with source.indent():
            source.writeline(f"mask = T.simd.update_mask({width}, 32)")
            source.splice(self.invariants.schedule().body)
            source.writeline(f"for input_row in T.serial({rows}):")
            with source.indent():
                source.splice(self.compute.schedule().body)
