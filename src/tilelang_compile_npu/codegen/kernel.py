"""Replay pointwise LoopBodies into explicit, bounded Ascend SIMD tiles."""

from __future__ import annotations

import math

import sympy
import torch
from torch._inductor import ir
from torch._inductor.codegen.common import KernelArgs
from torch._inductor.utils import IndentedBuffer
from torch._inductor.virtualized import V

from .indexing import (
    COLUMN,
    FLOAT_DTYPES,
    ROW,
    SCALE_GROUP_SIZE,
    SIMD_DTYPES,
    TILE_DTYPES,
    _split_flat_index,
    dense_view,
    flat_view,
    loop_indices,
    plan_access,
    resolve_non_owning_access,
    static_shape,
    static_sizes,
)
from .integer import index_vector
from .ops import TileLangOpsHandler
from .pointwise_plan import (
    MAX_TILE_SIZE,
    PointwiseInput,
    PointwisePlan,
    TransposePlan,
    plan_pointwise,
    plan_transpose,
    scalar_load,
)
from .reads import IndirectAccess, IndirectReads
from .resources import LANES


class _VectorProgram:
    """Select the SIMD instructions needed on either side of an indirect read."""

    def __init__(self):
        self.registers = {}
        self.operands = {}

    def emit(self, expression):
        # All vector expressions are pure. In particular, two masked uses of
        # the same gather must share both the index and the predicate.
        return self.registers.setdefault(expression, f"reg{len(self.registers)}")

    def record(self, name, args, *, predicate):
        self.operands[name] = tuple(arg for arg in args if arg in self.operands)

    def render(self, ops, stores, *, unavailable=()):
        needed = set()

        def use(name):
            needed.add(name)
            return name

        writes = [
            ops.render_vector_store(f"{tile}[offset]", value, use=use)
            for tile, value in stores
        ]
        # Reverse replay order is a topological walk from the store operands.
        for name, args in reversed(self.operands.items()):
            if name in needed:
                needed.update(args)
        if not needed.isdisjoint(unavailable):
            raise NotImplementedError("TileLang cannot stage dependent indirect reads")
        body = IndentedBuffer()
        for expression, name in self.registers.items():
            if name in needed:
                body.writeline(f"{name} = {expression}")
        for write in writes:
            body.splice(write)
        return body


class TileLangKernel:
    """Replay pointwise graphs in 64 SIMD lanes, staging indirect reads via SIMT."""

    # SIMD registers stay 256 bytes; one DMA tile may hold several registers.
    block_size = LANES
    max_tile_size = MAX_TILE_SIZE

    def __init__(
        self, node, *, max_blocks, eliminated_buffers=(), ub_capacity_bytes=None
    ):
        self.node = node
        self.max_blocks = max_blocks
        self.ub_capacity_bytes = ub_capacity_bytes
        self._plan: PointwisePlan | TransposePlan | None = None
        self._replayed = False
        self._source: str | None = None
        self._dense_reads: list[set[str]] = []
        self.args = KernelArgs()
        self.call_args: list[str] = []
        self.private = frozenset(eliminated_buffers)
        self.removed_buffers = set()
        self.allocations = IndentedBuffer()
        self.prologue = IndentedBuffer()
        self.initializations = IndentedBuffer()
        self.loads = IndentedBuffer()
        self.indirect_loads = IndentedBuffer()
        self.program = _VectorProgram()
        self.staged = {}
        self.pre_read = None
        self.results = []
        self.stores = IndentedBuffer()
        self.index = sympy.Symbol("tilelang_index", integer=True, nonnegative=True)
        self.numel = 0
        self.output_shape = ()
        self.mutation_target = None
        self.has_aliased_input = False
        self.buffers = {}
        self.values = {}
        self.loaded = {}
        self.preserve_rows = False
        self.read_mask = None
        self.ops = TileLangOpsHandler(
            emit=self.program.emit,
            record=self.program.record,
            load=self.load,
            store=self.store,
            index_expr=self.index_expr,
            masked=self.masked,
        )

    @property
    def has_bias(self):
        return any(access.kind == "bias" for _, access in self.loaded)

    def stage(self, value, dtype):
        """Pass a computed coordinate or predicate to SIMT through one UB tile."""
        value = self.ops.to_storage(value, dtype)
        if value not in self.staged:
            self.staged[value] = (f"staged{len(self.staged)}_ub", dtype)
        return self.staged[value][0]

    def _buffer(self, name, access, *, output=False):
        self.buffers[name] = access
        parameter = self.args.output(name) if output else self.args.input(name)
        return f"{parameter}_flat"

    def index_expr(self, expr, dtype):
        expr = V.graph.sizevars.simplify_with_ranges(
            sympy.sympify(expr), {self.index: self.numel}
        )
        width = self.output_shape[-1] if self.output_shape else 1
        if not expr.is_Integer and not expr.is_polynomial(self.index):
            expr = _split_flat_index(expr, self.index, width)
            expr = V.graph.sizevars.simplify_with_ranges(
                expr, {ROW: self.numel // width, COLUMN: width}
            )
            self.preserve_rows = True
        return index_vector(self.ops, expr, dtype, self.index, self.numel, width=width)

    def masked(self, mask, body, other):
        # Keep all reads in the masked subblock bounded, including any
        # inlined pointwise producer. Select the fill after its computation.
        if self.read_mask is not None:
            raise NotImplementedError("TileLang requires one level of read masks")
        self.read_mask = mask
        try:
            value = body()
        finally:
            self.read_mask = None
        if mask in self.staged:
            # An indirect read already materialized this predicate for SIMT.
            # Reuse it in the consumer instead of recomputing its coordinates.
            tile, _ = self.staged[mask]
            mask = self.ops.load_vector(f"{tile}[offset]", torch.bool)
        return self.ops.where(mask, value, other)

    def load(self, name, index):
        original_name = name
        name, index = resolve_non_owning_access(V.graph, name, index)
        self.has_aliased_input |= name != original_name
        if self.mutation_target is not None:
            scheduler = V.graph.scheduler
            storage = (
                scheduler.mutation_real_name.get(name, name) if scheduler else name
            )
            if storage == self.mutation_target:
                raise NotImplementedError(
                    "TileLang slice write requires a separate source"
                )
        access = plan_access(
            V.graph,
            name,
            index,
            self.index,
            self.output_shape,
            dtypes=SIMD_DTYPES,
            masked=self.read_mask is not None,
            allow_flat_bias=(
                name == original_name
                and self.mutation_target is None
                and len(self.node.get_nodes()) == 1
            ),
        )
        if name in self.values:
            if access.kind not in ("dense", "scalar"):
                raise NotImplementedError(f"TileLang requires same-index reuse: {name}")
            return self.values[name]
        # Count the second reader even when it reuses a cached register. A
        # resolved alias of a dense input does not establish a shared read.
        if name == original_name and access.kind == "dense" and access.numel > 1:
            self._dense_reads[-1].add(name)
        key = (name, access)
        if key in self.loaded:
            return self.loaded[key][1]
        another_access = name in self.buffers
        flat = self._buffer(name, access)
        tile = f"{flat}_ub"
        # One argument can have several access patterns, e.g. both x[row]
        # and x[column]. Each tile must retain its own loaded values.
        if another_access:
            tile = f"{flat}_{len(self.loaded)}_ub"
        broadcast = scalar_load(access)
        offset = "bias_offset" if access.kind == "bias" else "offset"
        if broadcast:
            offset = "0"
        register = self.ops.load_vector(
            f"{tile}[{offset}]", access.dtype, broadcast=broadcast
        )
        self.loaded[key] = (tile, register)
        return register

    def _load_packed_bias(self, flat, access, tile):
        width = access.numel
        self.prologue.writeline(f"T.copy({flat}[:{width}], {tile}[:{width}])")
        if width == self.block_size:
            return
        # Duplicate the first row in UB so a full SIMD register contains the
        # correct periodic bias. Only the initialized lanes are stored.
        load_dist, store_dist = {
            4: ("", ""),
            2: (', "UNPK_B16"', ', "PK_B32"'),
            1: (', "UNPK4_B8"', ', "PK4_B32"'),
        }[access.dtype.itemsize]
        self.prologue.writeline("with T.SimdVF():")
        with self.prologue.indent():
            self.prologue.writeline(f"bias_mask = T.simd.update_mask({width}, 32)")
            self.prologue.writeline(f"bias_row = T.simd.vld({tile}[0]{load_dist})")
            for offset in range(width, self.block_size, width):
                self.prologue.writeline(
                    f"T.simd.vsts({tile}[{offset}], bias_row, bias_mask"
                    f"{store_dist}, extent={width})"
                )

    def _load_tile(self, item: PointwiseInput, plan: PointwisePlan):
        access, tile, invariant = item.access, item.tile, item.invariant
        flat = f"{self.args.input(item.name)}_flat"
        if isinstance(access, IndirectAccess):
            access.render(self.indirect_loads, flat, tile, plan.tile_size)
            return
        if access.kind == "masked":
            start = f"({access.row_slice.render_start()}) + column"
            if access.dtype in FLOAT_DTYPES:
                self.loads.writeline(f"T.fill({tile}, 0.0)")
            self.loads.writeline(f"if 0 <= {start} and {start} < {access.numel}:")
            with self.loads.indent():
                length = f"T.min(valid, {access.numel} - ({start}))"
                self.loads.writeline(
                    f"T.copy({flat}[{start}:{start} + {length}], {tile}[:{length}])"
                )
            return
        if access.kind == "bias" and plan.pack_bias_rows:
            self._load_packed_bias(flat, access, tile)
            return
        scalar = scalar_load(access)
        # Inactive integer lanes are masked or discarded at the final DMA.
        # The unsigned byte buffers used for booleans cannot use T.fill.
        if access.dtype in FLOAT_DTYPES and (
            not invariant or scalar or access.numel < plan.tile_size
        ):
            init = self.prologue if invariant else self.initializations
            init.writeline(f"T.fill({tile}, 0.0)")
        starts = {
            "dense": "base",
            "bias": "column",
            "row_scalar": "row",
            "group_scale": f"base // {SCALE_GROUP_SIZE}",
        }
        if access.kind == "block_scale":
            groups = access.shape[-1]
            starts["block_scale"] = (
                f"(row // {SCALE_GROUP_SIZE}) * {groups} + column // {SCALE_GROUP_SIZE}"
            )
        if access.row_slice is not None:
            start = access.row_slice.render_start()
            if not scalar:
                start += " + column"
        else:
            start = "0" if invariant else starts[access.kind]
        length = str(access.numel) if invariant else "1" if scalar else "valid"
        loads = self.prologue if invariant else self.loads
        loads.writeline(
            f"T.copy({flat}[{start}:{start} + {length}], {tile}[:{length}])"
        )

    def store(self, name, index, value, mode=None):
        if self.read_mask is not None:
            raise NotImplementedError("TileLang requires unconditional writes")
        if mode is not None:
            raise NotImplementedError(f"TileLang does not implement store mode {mode}")
        base, index = resolve_non_owning_access(V.graph, name, index)
        slice_write = self.mutation_target is not None or base != name
        name = self.mutation_target or base
        access = plan_access(
            V.graph, name, index, self.index, self.output_shape, dtypes=SIMD_DTYPES
        )
        start = "base"
        if slice_write and access.row_slice is not None:
            width = self.output_shape[-1]
            row_slice = access.row_slice
            if self.numel != width:
                step = row_slice.start.coeff(ROW)
                offset = row_slice.start.subs(ROW, 0)
                if (
                    not isinstance(step, sympy.Integer)
                    or step < width
                    or row_slice.start != step * ROW + offset
                ):
                    raise NotImplementedError(
                        "TileLang slice write requires disjoint rows"
                    )
            if row_slice.stride != 1 and width != 1:
                raise NotImplementedError(
                    "TileLang slice write requires contiguous rows"
                )
            start = f"{row_slice.render_start()} + column"
        elif access.kind != "dense" and (access.kind != "scalar" or self.numel != 1):
            raise NotImplementedError(
                f"TileLang requires dense stores: {name}[{index}]"
            )
        # A fused consumer must see the declared buffer precision even when
        # the producer's writeback is eliminated.
        value = self.ops.to_storage(value, access.dtype)
        self.values[name] = value
        if name in self.private:
            self.removed_buffers.add(name)
            return
        flat = self._buffer(name, access, output=True)
        tile = f"{self.args.output(name)}_ub"
        self.results.append((tile, value))
        self.stores.writeline(
            f"T.copy({tile}[:valid], {flat}[{start}:{start} + valid])"
        )

    def replay(self) -> None:
        """Check the LoopBodies and collect their accesses without rendering source."""
        if self._replayed:
            return
        if not V.graph.is_inference:
            raise NotImplementedError("TileLang supports inference graphs only")
        nodes = self.node.get_nodes()
        if self.node.is_reduction():
            raise NotImplementedError("TileLang does not implement reductions")
        output = V.graph.get_buffer(nodes[0].get_outputs()[0].get_name())
        layout = output.get_layout()
        if isinstance(layout, ir.MutationLayoutSHOULDREMOVE):
            if len(nodes) != 1:
                raise NotImplementedError(
                    "TileLang slice writes require a standalone node"
                )
            # Iterate over the view. Inductor owns the base allocation and
            # keeps readers ordered around the write.
            self.mutation_target = layout.get_buffer().get_name()
            self.output_shape = static_sizes(output.get_size())
        elif isinstance(layout, ir.NonOwningLayout):
            if len(nodes) != 1:
                raise NotImplementedError(
                    "TileLang slice writes require a standalone node"
                )
            self.output_shape = static_sizes(output.get_size())
        else:
            self.output_shape = static_shape(output, dtypes=SIMD_DTYPES)
        self.numel = math.prod(self.output_shape)
        if not self.numel:
            self._replayed = True
            return
        for node in nodes:
            sizes, reduction_sizes = node.get_ranges()
            body = node._body
            if reduction_sizes or math.prod(sizes) != self.numel:
                raise NotImplementedError(
                    "TileLang requires one common pointwise domain"
                )
            if node.node.get_mutation_names() and self.mutation_target is None:
                raise NotImplementedError("TileLang does not implement mutation")
            self._dense_reads.append(set())
            handler = IndirectReads(self) if body.indirect_var_ranges else self.ops
            with V.set_ops_handler(handler):
                body(loop_indices(sizes, self.index), [])
        if self.staged:
            # Validate during the scheduler's fusion probe. A gather whose
            # indices depend on another gather needs a separate kernel.
            unavailable = {
                reg if isinstance(reg, str) else reg.name
                for (_, access), (_, reg) in self.loaded.items()
                if isinstance(access, IndirectAccess)
            }
            inputs = [(tile, value) for value, (tile, _) in self.staged.items()]
            self.pre_read = self.program.render(
                self.ops, inputs, unavailable=unavailable
            )
        self._replayed = True

    def _plan_direct_copy(self) -> TransposePlan | None:
        # Replay proves the store uses the loaded register unchanged. Check
        # original ownership too, since store() can rebase a concat view.
        if (
            len(self.loaded) != 1
            or len(self.values) != 1
            or self.removed_buffers
            or self.has_aliased_input
            or self.mutation_target is not None
        ):
            return None
        (src, read), (tile, register) = next(iter(self.loaded.items()))
        dst, result = next(iter(self.values.items()))
        nodes = self.node.get_nodes()
        if (
            result is not register
            or src == dst
            or len(nodes) != 1
            or not isinstance(
                nodes[0].node.get_layout(), (ir.FixedLayout, ir.FlexibleLayout)
            )
            or tuple(self.args.input_buffers) != (src,)
            or tuple(self.args.output_buffers) != (dst,)
            or self.args.inplace_buffers
        ):
            return None
        return plan_transpose(
            read,
            self.buffers[dst],
            tile,
            sizevars=V.graph.sizevars,
            max_blocks=self.max_blocks,
            ub_capacity_bytes=self.ub_capacity_bytes,
        )

    def plan(self) -> PointwisePlan | TransposePlan:
        if self._plan is None:
            if not self._replayed:
                self.replay()
            self._plan = self._plan_direct_copy() or plan_pointwise(
                self.output_shape,
                tuple(
                    (name, access, tile)
                    for (name, access), (tile, _) in self.loaded.items()
                ),
                tuple(
                    (name, self.buffers[name], f"{self.args.output(name)}_ub")
                    for name in self.values
                    if name not in self.removed_buffers
                ),
                tuple(name for name in self.values if name in self.removed_buffers),
                dense_reads=tuple(map(frozenset, self._dense_reads)),
                max_blocks=self.max_blocks,
                allow_packing=self.mutation_target is None,
                preserve_rows=self.preserve_rows,
                staged=tuple(self.staged.values()),
                ub_capacity_bytes=self.ub_capacity_bytes,
            )
        return self._plan

    def codegen(self) -> str | None:
        plan = self.plan()
        if self._source is None and self.numel:
            if isinstance(plan, TransposePlan):
                self._source = self._render_transpose(plan)
            else:
                self._source = self._render_pointwise(plan)
        return self._source

    def _render_transpose(self, plan: TransposePlan) -> str:
        _, self.call_args, _, _ = self.args.python_argdefs()
        *prefix, m, n, d = plan.shape
        (strip,) = plan.ub.allocations
        dtype = FLOAT_DTYPES[strip.dtype]
        count = plan.tile_count
        source = IndentedBuffer()
        source.splice(f"""
            import tilelang.ascend.language as T

            @T.prim_func
            def main(src: T.Tensor({plan.shape}, "{dtype}"), dst: T.Tensor({(*prefix, n, m, d)}, "{dtype}")):
                x = {dense_view("src", (count // n * m, n * d), strip.dtype)}
                y = {dense_view("dst", (count * m, d), strip.dtype)}
                with T.Kernel({plan.grid}) as bx:
                    {strip.name} = T.alloc_shared(({m}, {d}), "{dtype}")
                    for iteration in T.serial({plan.rounds}):
                        index = iteration * {plan.grid} + bx
                        if index < {count}:
                            start = index // {n} * {m}
                            column = index % {n} * {d}
                            T.copy(x[start:start + {m}, column:column + {d}], {strip.name})
                            T.copy({strip.name}, y[index * {m}:index * {m} + {m}, :])
        """)
        return source.getvalue()

    def _render_pointwise(self, plan: PointwisePlan):
        width, tile_step = plan.width, plan.tile_step
        origins = tuple(
            dict.fromkeys(
                item.access.row_slice.render_start()
                for item in plan.inputs
                if item.access.kind == "masked"
            )
        )
        tiles_per_row, tile_count = plan.tiles_per_row, plan.tile_count
        grid, rounds = plan.grid, plan.rounds
        for allocation in plan.ub.allocations:
            self.allocations.writeline(
                f"{allocation.name} = T.alloc_shared(({allocation.elements},), "
                f'"{TILE_DTYPES[allocation.dtype]}")'
            )
            if allocation.dtype == torch.int64:
                self.allocations.writeline(
                    f"{allocation.name}_words = T.view({allocation.name}, "
                    f'({2 * allocation.elements},), dtype="int32")'
                )
        for item in plan.inputs:
            self._load_tile(item, plan)
        argdefs, self.call_args, _, _ = self.args.python_argdefs()
        parameters = ", ".join(
            f"{arg.name}: T.Tensor({self.buffers[name].shape!r}, "
            f'"{SIMD_DTYPES[self.buffers[name].dtype]}")'
            for arg, name in zip(argdefs, self.call_args, strict=True)
        )
        source = IndentedBuffer()
        source.writeline("import tilelang.ascend.language as T")
        source.writeline("")
        source.writeline("")
        source.writeline("@T.prim_func")
        source.writeline(f"def main({parameters}):")
        with source.indent():
            for arg, name in zip(argdefs, self.call_args, strict=True):
                size = self.buffers[name].numel
                source.writeline(flat_view(arg.name, size, self.buffers[name].dtype))
            source.writeline(f"with T.Kernel({grid}) as bx:")
            with source.indent():
                source.splice(self.allocations)
                source.splice(self.prologue)
                if rounds > 1:
                    versions = ", ".join(
                        f"{a.name}: {a.versions}"
                        for a in plan.ub.allocations
                        if a.versions > 1
                    )
                    source.writeline(f"T.annotate_buffer_versions({{{versions}}})")
                    loop = f"T.Pipelined({rounds}, num_stages=2)"
                else:
                    loop = f"T.serial({rounds})"
                source.writeline(f"for iteration in {loop}:")
                with source.indent():
                    source.writeline(f"tile = iteration * {grid} + bx")
                    source.writeline(f"if tile < {tile_count}:")
                    with source.indent():
                        source.writeline(f"row = tile // {tiles_per_row}")
                        if not origins:
                            source.writeline(
                                f"column = tile % {tiles_per_row} * {tile_step}"
                            )
                            source.writeline(f"base = row * {width} + column")
                            source.writeline(
                                f"valid = T.min({tile_step}, {width} - column)"
                            )
                            self._render_vectors(source, plan)
                        else:
                            self._render_masked_tiles(source, plan, origins)
        return source.getvalue()

    def _render_masked_tiles(self, source, plan, origins):
        # A load that straddles address zero cannot DMA its valid suffix to
        # an unaligned UB offset. Cut at each source allocation's left edge.
        # Each piece starts at UB[0], including when a bias has a different
        # origin from the main input. Right edges clip the DMA length instead.
        source.writeline(f"begin = tile % {plan.tiles_per_row} * {plan.tile_step}")
        source.writeline(f"end = T.min(begin + {plan.tile_step}, {plan.width})")
        # Sort the distinct cuts using scalar min/max, keeping the VF free
        # of loop-carried scalar state. Equal cuts yield an empty piece.
        cuts = []
        for i, origin in enumerate(origins):
            value = f"cut{i}"
            source.writeline(f"{value} = T.min(end, T.max(begin, -({origin})))")
            for j, previous in enumerate(cuts):
                lo, hi = f"lo{i}_{j}", f"hi{i}_{j}"
                source.writeline(f"{lo} = T.min({previous}, {value})")
                source.writeline(f"{hi} = T.max({previous}, {value})")
                cuts[j], value = lo, hi
            cuts.append(value)

        def select(points):
            expr = points[-1]
            for i in reversed(range(len(points) - 1)):
                expr = f"T.if_then_else(part == {i}, {points[i]}, {expr})"
            return expr

        source.writeline(f"for part in T.serial({len(cuts) + 1}):")
        with source.indent():
            source.writeline(f"column = {select(['begin', *cuts])}")
            source.writeline(f"valid = {select([*cuts, 'end'])} - column")
            source.writeline("if valid > 0:")
            with source.indent():
                source.writeline(f"base = row * {plan.width} + column")
                self._render_vectors(source, plan)

    def _render_vectors(self, source, plan):
        if self.initializations.getvalue() and (
            plan.width % plan.tile_step
            or plan.tile_step < plan.tile_size
            or any(item.access.kind == "masked" for item in plan.inputs)
        ):
            source.writeline(f"if valid < {plan.tile_size}:")
            with source.indent():
                source.splice(self.initializations)
        source.splice(self.loads)
        if self.pre_read is not None:
            self._render_simd(source, plan, self.pre_read)
        source.splice(self.indirect_loads)
        self._render_simd(source, plan, self.program.render(self.ops, self.results))
        source.splice(self.stores)

    def _render_simd(self, source, plan, body):
        source.writeline("with T.SimdVF():")
        with source.indent():
            source.writeline(
                f"for vector in T.serial(T.ceildiv(valid, {self.block_size})):"
            )
            with source.indent():
                source.writeline(f"offset = vector * {self.block_size}")
                if self.has_bias:
                    value = "0" if plan.pack_bias_rows else "offset"
                    source.writeline(f"bias_offset = {value}")
                source.writeline(
                    f"mask = T.simd.update_mask(T.min({self.block_size}, valid - offset), 32)"
                )
                source.splice(body)
