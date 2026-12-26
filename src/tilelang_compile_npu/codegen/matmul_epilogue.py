"""Replay a Cube matmul's same-row epilogue into its two Vector subcores."""

from itertools import count

import sympy
import torch
from torch._inductor import ir
from torch._inductor.utils import IndentedBuffer, ceildiv
from torch._inductor.virtualized import V

from .fusion import _pointwise_domain
from .indexing import loop_indices, plan_access
from .ops import PackedVector, TileLangOpsHandler
from .resources import LANES, VFPressure
from .simd_program import SimdProgram

# Single-segment tiles need enough work on every core to amortize the
# extra setup. A few cores with one additional tile do not fill a round.
MIN_SINGLE_SEGMENT_ROUNDS = 4


class MatmulEpilogue:
    def __init__(self, plan, template, args, eliminated):
        self.template = template
        self.eliminated = eliminated
        self.removed_buffers = set()
        self.args = args
        self.values = {}
        self.index = sympy.Symbol("tilelang_index", integer=True, nonnegative=True)
        self.shape = (plan.m, plan.n)
        self.tile_n = plan.tile_n
        self.n_tail = plan.has_n_tail
        self.valid_n = "valid_n" if self.n_tail else min(plan.n, plan.tile_n)
        self.valid_rows = min(plan.m, plan.tile_m)
        self.m_tail = plan.has_m_tail
        self.half_rows = (self.valid_rows + 1) // 2
        self.cube_rows = 2 * self.half_rows
        # Both FP32 vld and UNPK_B16 read LANES elements per segment.
        # Keep the compact row pitch for dual_copy and pad only the end.
        # All operations are lane-local. The mask bounds column stores and
        # the final GM copy drops padded rows, so padding needs no fill.
        self.read_width = ceildiv(self.tile_n, LANES) * LANES
        self.ub_rows = self.half_rows - 1 + ceildiv(self.read_width, self.tile_n)
        self.segment_col = "segment_col" if self.tile_n > LANES else 0
        self.allocations = [("acc_ub", (self.ub_rows, self.tile_n), torch.float32)]
        self.loads = IndentedBuffer()
        self.residuals = []
        self.has_row_scale = False
        self.optimize_rows = (
            self.tile_n > LANES
            or plan.tile_count >= MIN_SINGLE_SEGMENT_ROUNDS * plan.max_blocks
        )
        self.row_ops = 0
        registers = count()
        self.invariants = SimdProgram("post_reg", registers)
        self.compute = SimdProgram("post_reg", registers)
        self.bias_ops = TileLangOpsHandler(
            emit=self.invariants.emit,
            record=self.invariants.record,
            load=None,
            store=None,
        )
        self.stores = IndentedBuffer()
        self.ops = TileLangOpsHandler(
            emit=self.compute.emit,
            record=self._record_row_op,
            load=self.load,
            store=self.store,
        )

    def _record_row_op(self, name, args, *, predicate, op):
        self.compute.record(name, args, predicate=predicate, op=op)
        # Packing and converting a low-precision operand does not make a
        # single add or ReLU a long arithmetic chain.
        if op not in ("T.simd.vld", "T.simd.vcvt", "T.simd.vdup", "T.reinterpret"):
            self.row_ops += 1

    def _same_rows(self, shape):
        # Linear restores a leading singleton after flattening [1, M, K].
        # Dense [M, N] and [1, M, N] have identical row and column offsets.
        return shape in (self.shape, (1, *self.shape))

    def _bind_matrix(self, name, shape, dtype):
        layout = None
        if shape != self.shape:
            device = V.graph.get_buffer(name).get_device()
            layout = ir.FixedLayout(device, dtype, list(self.shape))
        return self.args.bind(name, self.shape, dtype, layout=layout)

    def load(self, name, index):
        access = plan_access(V.graph, name, index, self.index, self.shape)
        same_row = access.kind == "dense" and self._same_rows(access.shape)
        bias = access.shape == (self.shape[1],) and access.kind in (
            "bias",
            "dense",
            "scalar",
        )
        row_scale = access.shape == (self.shape[0], 1) and access.kind in (
            "row_scalar",
            "scalar",  # M=1 is a singleton.
        )
        if not (same_row or bias or row_scale):
            raise NotImplementedError(
                "TileLang matmul epilogues require a dense operand, bias, or row scale"
            )
        if name in self.values:
            return self.values[name]

        if name == self.template.get_name() and same_row:
            acc = self.ops.load_vector("acc_flat[offset]", torch.float32)
            # An unfused consumer reads the low-precision mm result. Preserve
            # that rounding before the scheduler's pointwise arithmetic.
            value = self.ops.to_storage(acc, access.dtype)
        elif same_row:
            param = self._bind_matrix(name, access.shape, access.dtype)
            value = self._load_residual(param, access.dtype)
        else:
            param = self.args.bind(name, access.shape, access.dtype)
            if bias:
                value = self._load_row_bias(param, access.dtype)
            else:
                value = self._load_row_scale(param, access.dtype)
        self.values[name] = value
        return value

    def _load_row_bias(self, param, dtype):
        tile = f"{param}_ub"
        n = self.valid_n
        self.allocations.append((tile, (self.read_width,), dtype))
        self.loads.writeline(f"T.copy({param}[col:col + {n}], {tile}[:{n}])")
        ops = self.bias_ops if self.optimize_rows else self.ops
        return ops.load_vector(f"{tile}[{self.segment_col}]", dtype)

    def _load_residual(self, param, dtype):
        tile = f"{param}_ub"
        self.allocations.append((tile, (self.ub_rows, self.tile_n), dtype))
        self.residuals.append(param)
        return self.ops.load_vector(f"{tile}[vector, {self.segment_col}]", dtype)

    def _load_row_scale(self, param, dtype):
        self.has_row_scale = True
        tile = f"{param}_ub"
        # Both Vector subcores can reuse these few scalars from the same M tile.
        self.allocations.append((tile, (self.cube_rows,), dtype))
        rows = "valid_m" if self.m_tail else self.valid_rows
        self.loads.writeline(f"T.copy({param}[row:row + {rows}, 0], {tile}[:{rows}])")
        pointer = f"{tile}[sid * {self.half_rows} + vector]"
        if dtype == torch.float32:
            return self.ops.load_vector(pointer, dtype, fp32_dist="BRC_B32")
        # Every B16 lane has the same scalar, including the even lanes vcvt reads.
        value = self.compute.emit(f'T.simd.vld({pointer}, "BRC_B16")')
        return self.ops.as_fp32(PackedVector(value, dtype))

    def _emit_residual_loads(self, source, row, rows):
        n = self.valid_n
        columns = ":" if n == self.tile_n else f":{n}"
        for param in self.residuals:
            tile = f"{param}_ub"
            source.writeline(
                f"T.copy({param}[{row}:{row} + {rows}, col:col + {n}], "
                f"{tile}[:{rows}, {columns}])"
            )

    def addmm(self, dtype, bias, alpha, beta):
        shape = tuple(bias.get_size()) if bias is not None else None
        value = self.ops.load_vector("acc_flat[offset]", torch.float32)
        if alpha != 1 or beta not in (0, 1) or shape == self.shape:
            # Native scaled addmm and same-shape bias round the matmul first.
            value = self.ops.to_storage(value, dtype)
        if bias is not None:
            param = self.args.bind(
                bias.get_name(),
                shape,
                dtype,
                parameter="bias",
                layout=bias.get_layout(),
            )
            if self.template.plan.initialize_bias:
                # Cube has already added the bias. Preserve the eager addmm
                # rounding boundary before replaying the fused Vector ops.
                self._store(self.template.get_name(), dtype, value, self.shape)
                return
            if shape == self.shape:
                operand = self._load_residual(param, dtype)
            else:
                operand = self._load_row_bias(param, dtype)
            if beta != 1:
                operand = self.ops.to_storage(self.ops.mul(operand, beta), dtype)
            if alpha == 1:
                value = self.ops.add(value, operand)
            else:
                bias_fp32 = self.ops.as_fp32(operand)
                mm_fp32 = self.ops.as_fp32(value)
                value = self.compute.emit('T.simd.alloc_var("float32")')
                self.compute.write(f"{value} = {bias_fp32}", bias_fp32)
                self.compute.write(
                    f"T.simd.vaxpy({value}, {mm_fp32}, {alpha!r}, mask)", value, mm_fp32
                )
        elif alpha != 1:
            value = self.ops.mul(value, alpha)
        self._store(self.template.get_name(), dtype, value, self.shape)

    def store(self, name, index, value, mode=None):
        access = plan_access(V.graph, name, index, self.index, self.shape)
        if (
            mode is not None
            or access.kind != "dense"
            or not self._same_rows(access.shape)
        ):
            raise NotImplementedError("TileLang requires same-row epilogue stores")
        self._store(name, access.dtype, value, access.shape)

    def _store(self, name, dtype, value, shape):
        value = self.ops.to_storage(value, dtype)
        self.values[name] = value
        if name in self.eliminated:
            self.removed_buffers.add(name)
            return

        param = self._bind_matrix(name, shape, dtype)
        tile = f"{param}_ub"
        tn = self.tile_n
        self.allocations.append((tile, (self.half_rows, tn), dtype))
        statement, reads = self.ops.render_vector_store(
            f"{tile}[vector, {self.segment_col}]", value
        )
        self.compute.write(statement, *reads)
        columns = ":" if self.valid_n == tn else f":{self.valid_n}"
        output_bytes = self.shape[0] * self.shape[1] * dtype.itemsize
        # Use NORMAL_FV for reuse by the next kernel only if the whole output
        # fits. Otherwise keep the UB store default (NOTALLOC_CI).
        store_hint = 0 if output_bytes < self.template.l2_bytes else 4
        self.stores.writeline(
            f"T.copy({tile}[:valid_rows, {columns}], "
            f"{param}[out_row:out_row + valid_rows, col:col + {self.valid_n}], "
            f"l2_cache_ctrl={store_hint})"
        )

    def replay(self, nodes):
        for node in nodes:
            if not self._same_rows(_pointwise_domain(node)):
                raise NotImplementedError("TileLang requires a same-shape epilogue")
            sizes, _ = node.get_ranges()
            with V.set_ops_handler(self.ops):
                node._body(loop_indices(sizes, self.index), [])

    def emit_tile(self, source):
        tn = self.tile_n
        source.writeline(
            f"T.dual_copy(acc[:{self.cube_rows}, :], acc_ub[:{self.half_rows}, :])"
        )
        source.splice(self.loads)
        if self.m_tail:
            # Keep both subcores in dual_copy, even if only one has valid rows.
            source.writeline(f"out_row = row + {self.half_rows} * sid")
            source.writeline(
                f"valid_rows = T.min({self.half_rows}, {self.shape[0]} - out_row)"
            )
        if self.residuals:
            if self.m_tail:
                source.writeline("if valid_rows > 0:")
                with source.indent():
                    self._emit_residual_loads(source, "out_row", "valid_rows")
            elif self.valid_rows == self.cube_rows:
                source.writeline(f"residual_row = row + sid * {self.half_rows}")
                self._emit_residual_loads(source, "residual_row", self.half_rows)
            else:
                source.writeline("if sid == 0:")
                with source.indent():
                    self._emit_residual_loads(source, "row", self.half_rows)
                if self.valid_rows > self.half_rows:
                    source.writeline("else:")
                    with source.indent():
                        source.writeline(f"residual_row = row + {self.half_rows}")
                        self._emit_residual_loads(
                            source, "residual_row", self.valid_rows - self.half_rows
                        )
        source.writeline("")
        source.writeline("with T.SimdVF():")
        with source.indent():
            source.writeline(f"acc_flat = T.reshape(acc_ub, ({self.ub_rows * tn},))")
            self._emit_segments(source)
        if self.m_tail:
            source.writeline("if valid_rows > 0:")
            with source.indent():
                source.splice(self.stores)
            return
        if self.valid_rows == self.cube_rows:
            source.writeline(f"out_row = row + {self.half_rows} * sid")
            source.writeline(f"valid_rows = {self.half_rows}")
            source.splice(self.stores)
            return
        for subcore, rows in enumerate(
            (self.half_rows, self.valid_rows - self.half_rows)
        ):
            if rows:
                source.writeline(f"if sid == {subcore}:")
                with source.indent():
                    source.writeline(f"out_row = row + {subcore * self.half_rows}")
                    source.writeline(f"valid_rows = {rows}")
                    source.splice(self.stores)

    def _emit_segments(self, source):
        width = self.valid_n
        offset = f"vector * {self.tile_n}"
        if self.tile_n <= LANES:
            self._emit_rows(source, offset, width)
            return
        # Each iteration defines fresh registers and its own mask.
        # A short last tile never enters an empty segment.
        segments = (
            f"({width} + {LANES - 1}) // {LANES}"
            if self.n_tail
            else ceildiv(width, LANES)
        )
        source.writeline(f"for segment in T.serial({segments}):")
        with source.indent():
            source.writeline(f"segment_col = segment * {LANES}")
            self._emit_rows(
                source,
                offset + " + segment_col",
                f"T.min({LANES}, {width} - segment_col)",
            )

    def _can_pair_rows(self, pressure: VFPressure) -> bool:
        """Expand only full pairs where the extra instruction stream pays off."""
        if self.n_tail or self.half_rows % 2:
            return False
        # Small grids and short bodies showed little overlap. Pairing also
        # duplicates the per-row scalar broadcast, unlike a shared column bias.
        if not self.optimize_rows or self.has_row_scale or self.row_ops <= 2:
            return False
        return pressure.allows_unroll(2, reduction=False)

    def _emit_rows(self, source, offset, width):
        schedule = self.compute.schedule(shared_vectors=self.invariants.definitions)
        pair_rows = self._can_pair_rows(schedule.pressure)
        mask = f"mask = T.simd.update_mask({width}, 32)"
        # Keep the original loop intact when there is nothing to share.
        share_mask = pair_rows or bool(self.invariants.definitions)
        if share_mask:
            source.writeline(mask)
        source.splice(self.invariants.schedule().body)

        def emit_row():
            source.writeline(f"offset = {offset}")
            if not share_mask:
                source.writeline(mask)
            source.splice(schedule.body)

        if not pair_rows:
            source.writeline(f"for vector in T.serial({self.half_rows}):")
            with source.indent():
                emit_row()
            return
        source.writeline(f"for group in T.serial({self.half_rows // 2}):")
        with source.indent():
            source.writeline("for lane in T.unroll(2):")
            with source.indent():
                source.writeline("vector = group * 2 + lane")
                emit_row()
