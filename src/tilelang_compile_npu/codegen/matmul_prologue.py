"""Replay one Cube operand's pointwise producer on its L1 tile."""

import sympy
import torch
from torch._inductor.utils import IndentedBuffer
from torch._inductor.virtualized import V

from .fusion import _pointwise_domain
from .indexing import loop_indices, plan_access
from .matmul_tiling import CUBE_BLOCK
from .ops import TileLangOpsHandler
from .resources import DMA_ALIGNMENT, LANES, UBAllocation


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
        self.invariants = IndentedBuffer()
        self.compute = IndentedBuffer()
        self.simd = self.compute
        self.num_registers = 0
        self.stored = False
        self.values = {}
        self.loads = []
        self.ops = TileLangOpsHandler(emit=self.emit, load=self.load, store=self.store)

    def emit(self, expression):
        name = f"pre{self.slot}_reg{self.num_registers}"
        self.num_registers += 1
        self.simd.writeline(f"{name} = {expression}")
        return name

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
                self.simd = self.invariants
                value = self.ops.as_fp32(
                    self.ops.load_vector(f"{tile}[0]", access.dtype)
                )
                self.simd = self.compute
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
        self.compute.writeline(
            self.ops.render_vector_store(f"{self.staged}[input_row, 0]", value)
        )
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

    def nz_scratch(self):
        # TileLang's InsertND2NZ pass adds an NZ buffer with pitch rows+1.
        # A single C0 can go directly to L1. Pieces reuse the same buffer.
        if self.width * self.dtype.itemsize > DMA_ALIGNMENT:
            yield UBAllocation(
                f"pre{self.slot}_nz", (self.half_rows + 1) * self.width, self.dtype
            )

    def emit_tile(self, source):
        l1 = "b_l1" if self.slot else "a_l1"
        if self.pieces == 1:
            self._emit_piece(source, self.col, l1)
        else:
            piece = f"pre{self.slot}_piece"
            offset = f"{piece} * {self.width}"
            source.writeline(f"for {piece} in T.unroll({self.pieces}):")
            with source.indent():
                self._emit_piece(
                    source,
                    f"{self.col} + {offset}",
                    f"{l1}[:, {offset}:{offset} + {self.width}]",
                )

    def _emit_piece(self, source, col, destination):
        rows, width = self.half_rows, self.width
        partial = self.partial_rows or self.partial_cols
        row = self.row
        if partial:
            row = f"pre{self.slot}_row"
            source.writeline(f"{row} = {self.row} + sid * {self.half_rows}")
            if self.partial_rows:
                rows = f"pre{self.slot}_rows"
                source.writeline(
                    f"{rows} = T.min({self.half_rows}, {self.shape[0]} - {row})"
                )
            if self.partial_cols:
                width = f"pre{self.slot}_cols"
                source.writeline(
                    f"{width} = T.min({self.width}, {self.shape[1]} - ({col}))"
                )
            # Only valid lanes store into the cleared tile. Even an add or
            # NaN-producing expression cannot overwrite the padding.
            source.writeline(f"T.fill({self.staged}, 0)")
            source.writeline(f"if T.min({rows}, {width}) > 0:")
        with source.indent(int(partial)):
            self._emit_compute(source, row, col, rows, width)
        # Both AIVs participate, including an entirely padded partition.
        source.writeline(f"T.dual_copy({self.staged}, {destination})")

    def _emit_compute(self, source, row, col, rows, width):
        cols = f"{col}:{col} + {width}"
        for param, tile, kind in self.loads:
            if kind == "bias":
                source.writeline(f"T.copy({param}[{cols}], {tile}[:{width}])")
            elif self.partial_rows or self.partial_cols:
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
            source.splice(self.invariants)
            source.writeline(f"for input_row in T.serial({rows}):")
            with source.indent():
                source.splice(self.compute)
