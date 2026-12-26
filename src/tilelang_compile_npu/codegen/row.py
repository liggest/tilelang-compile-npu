"""Replay pointwise and reduction LoopBodies on independent rows in UB."""

from dataclasses import dataclass, field, replace
from itertools import count
from math import prod

import sympy
import torch
from torch._inductor import ir
from torch._inductor.codegen.common import KernelArgs
from torch._inductor.ops_handler import WrapperHandler
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.utils import IndentedBuffer, ceildiv
from torch._inductor.virtualized import V

from .indexing import (
    COLUMN,
    ROW,
    ROW_DTYPES,
    SIMD_DTYPES,
    TILE_DTYPES,
    RowSlice,
    dense_view,
    flat_view,
    loop_indices,
    plan_row_slice,
    static_shape,
)
from .ops import TileLangOpsHandler
from .resources import LANES, UBAllocation, UBUsage, VFPressure
from .row_reduction import REDUCTIONS, ArgExtremum, ProductTree, ReductionStore, row_vf
from .row_segments import RowSegments, plan_segments, reduction_scans, render_segments
from .row_tree import GroupedSum, SumTree
from .simd_program import SimdProgram

MAX_BATCH_WIDTH = 256
MAX_WIDTH = 4096  # Wider rows require a dense single-input scan.
MAX_UNROLL = 4
OFFLINE_WIDE_UB_BYTES = 128 * 1024


@dataclass(frozen=True)
class RowBuffer:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype


@dataclass(frozen=True)
class RowTile:
    buffer: RowBuffer
    name: str
    elements: int
    row_slice: RowSlice

    @property
    def allocation_size(self):
        return ((self.elements + LANES - 1) // LANES) * LANES

    @property
    def start(self):
        return self.row_slice.render_start()

    @property
    def invariant(self) -> bool:
        # One logical input can supply both a fixed weight and a varying scalar.
        return ROW not in self.row_slice.start.free_symbols

    def address(self, *, batched=False, bindings=None) -> str:
        """Bind a logical tile to its SIMD address after selecting the row batch."""
        name = self.name if bindings is None else bindings.get(self.name, self.name)
        if self.buffer.dtype == torch.int64:
            name += "_words"
        index = "offset" if self.elements != 1 else "0"
        if batched and not self.invariant:
            # Private statistics occupy one padded register per row.
            base = f"local_row * {self.allocation_size}"
            index = f"{base} + offset" if self.elements != 1 else base
        return f"{name}[{index}]"


class RowPhase(WrapperHandler):
    """Add reduction protocol to the shared arithmetic handler for one LoopBody."""

    def __init__(self, kernel, elements, reduction_kind=None, *, tree=None):
        self.kernel = kernel
        self.elements = elements
        self.reduction_kind = reduction_kind
        self.tree = tree
        self.product = (
            ProductTree(elements)
            if reduction_kind == "prod" and elements > 2 * LANES
            else None
        )
        self.program = SimdProgram("value", kernel.registers)
        self.loaded = {}
        self.result = None
        self.pair_id = None
        self.ops = TileLangOpsHandler(
            emit=self.program.emit,
            record=self.program.record,
            load=self.load,
            store=self.store,
        )
        super().__init__(self.ops)

    def load(self, name, index):
        read = self.kernel.access(name, index, self.elements)
        # The tile determines the load form, even when one argument supplies
        # both a row vector and a broadcast scalar in this phase.
        if read not in self.loaded:
            vector = read.elements != 1
            self.loaded[read] = self.ops.load_vector(
                f"{{{read.name}}}",
                read.buffer.dtype,
                fp32_dist=None if vector else "BRC_B32",
                broadcast=not vector,
            )
        return self.loaded[read]

    def store(self, name, index, value, mode=None):
        if mode is not None:
            raise NotImplementedError("TileLang row maps require direct stores")
        self.result = self.kernel.access(name, index, self.elements, output=True)
        value = self.ops.to_storage(value, self.result.buffer.dtype)
        statement, reads = self.ops.render_vector_store(
            f"{{{self.result.name}}}", value
        )
        self.program.write(statement, *reads)

    def reduction(self, dtype, src_dtype, reduction_type, value):
        spec = REDUCTIONS.get(self.reduction_kind)
        if (
            spec is None
            or dtype not in spec.outputs
            or src_dtype != spec.src_dtype
            or reduction_type != self.reduction_kind
        ):
            raise NotImplementedError(
                f"TileLang row reduction requires an FP32 sum, min, max, prod or "
                f"arg reduction, or bool any. Got {reduction_type}({src_dtype}) -> {dtype}"
            )
        if src_dtype == torch.float32:
            value = self.ops.as_fp32(value)
        # ArgReduction projects either result from the same lane state.
        return (value, value) if len(spec.outputs) == 2 else value

    def store_reduction(self, name, index, value):
        spec = REDUCTIONS[self.reduction_kind]
        self.result = self.kernel.access(
            name, index, 1, output=True, index_output=isinstance(spec, ArgExtremum)
        )
        if self.result.buffer.dtype not in spec.outputs:
            raise NotImplementedError("TileLang reduction result dtype mismatch")
        if self.product:
            valid = self.ops._emit("T.simd.vsel", value, "identity", "mask")
            self.program.write(
                f"T.simd.vsts(product_data[column], {valid}, full_mask)", valid
            )
        elif self.tree:
            self.program.write(self.tree.store(value), value)
        else:
            spec.accumulate(self.ops, self.program, value, width=self.elements)

    def _prefers_indexed_value(self):
        # Ascend 950 ArgMaxWithValue chooses AR_GATHER for short rows
        # with enough independent work and no 32-byte gather bank conflict.
        rows, width = self.kernel.rows, self.kernel.width
        cores = min(self.kernel.max_blocks, ceildiv(rows * width, 1024))
        return width < LANES and width % 8 != 0 and rows >= cores * LANES

    def freeze(self, wait_for, results):
        schedule = self.program.schedule()
        return RowPhasePlan(
            inputs=tuple(self.loaded),
            results=results,
            elements=self.elements,
            reduction_kind=self.reduction_kind,
            body_template=schedule.body.getvalue(),
            wait_for=wait_for,
            pressure=schedule.pressure,
            force_serial=self.kernel.force_serial,
            tree=self.tree,
            product=self.product,
            indexed_value=self._prefers_indexed_value(),
        )


@dataclass(frozen=True)
class ResultBinding:
    tile: RowTile
    last_use: int  # Inclusive. GM writeback follows the final VF scope.


@dataclass(frozen=True)
class RowPhasePlan:
    inputs: tuple[RowTile, ...]
    results: tuple[ResultBinding, ...]
    elements: int
    reduction_kind: str | None
    body_template: str = field(repr=False)
    wait_for: tuple[int, ...]  # Producer VF scopes that must have completed.
    pressure: VFPressure
    force_serial: bool = False
    tree: SumTree | None = None
    product: ProductTree | None = None
    indexed_value: bool = False

    @property
    def output(self) -> RowTile:
        (result,) = self.results
        return result.tile

    @property
    def last_use(self) -> int:
        (result,) = self.results
        return result.last_use

    @property
    def chunks(self) -> int:
        return (self.elements + LANES - 1) // LANES

    @property
    def unroll(self) -> bool:
        # Long unrolled VFs can overflow the compiler's spill stack even
        # when all the explicit row allocations fit in UB.
        # Paired reductions keep two accumulators and two identities live.
        # VFPressure's shared allowance is for a single scalar reduction.
        if isinstance(self.spec, ArgExtremum):
            return False
        limit = 1 if self.force_serial else MAX_UNROLL
        return self.chunks <= limit and self.pressure.allows_unroll(
            self.chunks, reduction=self.reduction_kind is not None
        )

    @property
    def spec(self):
        return REDUCTIONS.get(self.reduction_kind)

    @property
    def carry(self):
        return self.spec.carry(self.results[0].tile)

    def destinations(self, *, batched=False, bindings=None, packed=False):
        return {
            r.tile.buffer.dtype: ReductionStore(
                r.tile.name
                if packed
                else r.tile.address(batched=batched, bindings=bindings),
                packed,
            )
            for r in self.results
        }

    def initialize(self, source, *, segmented=False):
        source.writeline("full_mask = T.simd.pset(32)")
        for i, slot in enumerate(self.spec.slots):
            identity = "identity" if i == 0 else "sentinel"
            source.writeline(f"{identity} = {slot.broadcast()}")
            if self.product:
                continue
            source.writeline(
                f'{slot.name} = T.simd.alloc_var("{TILE_DTYPES[slot.dtype]}")'
            )
            initial = f"T.simd.vld({self.carry[0][i]}[0])" if segmented else identity
            source.writeline(f"{slot.name} = {initial}")

    def render(
        self, source, *, batched=False, bindings=None, segment_width=None, packed=False
    ):
        segmented = segment_width is not None
        addresses = {
            tile.name: tile.address(batched=batched, bindings=bindings)
            for tile in (*self.inputs, *(r.tile for r in self.results))
        }
        if self.tree:
            self.tree.render(
                source,
                self.body_template.format_map(addresses),
                addresses[self.output.name],
            )
            return
        stores = self.destinations(batched=batched, bindings=bindings, packed=packed)
        direct = self.spec is not None and self.spec.direct(self.elements)
        with row_vf(source, batched):
            if self.spec and not direct:
                self.initialize(source, segmented=segmented)
            loop = "unroll" if not segmented and self.unroll else "serial"
            chunks = f"T.ceildiv(valid, {LANES})" if segmented else self.chunks
            extent = "valid" if segmented else self.elements
            source.writeline(f"for chunk in T.{loop}({chunks}):")
            with source.indent():
                source.writeline(f"offset = chunk * {LANES}")
                source.writeline(
                    f"mask = T.simd.update_mask(T.min({LANES}, {extent} - offset), 32)"
                )
                if isinstance(self.spec, ArgExtremum) or self.product:
                    base = f"segment * {segment_width} + " if segmented else ""
                    if batched and self.product:
                        base = f"local_row * {self.product.scratch().elements} + "
                    source.writeline(f"column = {base}offset")
                source.splice(self.body_template.format_map(addresses))
                if direct:
                    self.spec.store_total(source, stores)
            if self.spec and not self.product and not direct:
                if segmented:
                    for slot, tile in zip(self.spec.slots, self.carry[0], strict=True):
                        source.writeline(
                            f"T.simd.vsts({tile}[0], {slot.name}, full_mask)"
                        )
                else:
                    self.spec.finish(
                        source,
                        stores,
                        width=self.elements,
                        indexed_value=self.indexed_value,
                    )
        if self.product and not segmented:
            self.product.render(source, stores, batched=batched)


def generate_node_schedule(phases: list[RowPhase], outputs) -> tuple[RowPhasePlan, ...]:
    """Bind adjacent projections of the same ArgReduction to a single scan."""
    groups = []
    for phase in phases:
        # ArgReduction.create gives its two projections the same inner_fn.
        # Distinct producers or different replayed views must not be paired.
        if phase.pair_id is not None and groups:
            previous = groups[-1][0]
            if (
                previous.pair_id is phase.pair_id
                and previous.reduction_kind == phase.reduction_kind
                and tuple(previous.loaded) == tuple(phase.loaded)
                and previous.result.buffer.dtype != phase.result.buffer.dtype
            ):
                groups[-1].append(phase)
                continue
        groups.append([phase])

    producers = {p.result: i for i, group in enumerate(groups) for p in group}
    last = {
        t: len(groups) if t.buffer.name in outputs else i for t, i in producers.items()
    }
    dependencies = []
    for i, group in enumerate(groups):
        inputs = [t for t in group[0].loaded if t in producers]
        for tile in inputs:
            if producers[tile] >= i:
                raise NotImplementedError(
                    "TileLang row kernel requires ordered producers"
                )
            last[tile] = max(last[tile], i)
        dependencies.append(tuple(producers[t] for t in inputs))
    return tuple(
        group[0].freeze(
            dependencies[i],
            tuple(ResultBinding(p.result, last[p.result]) for p in group),
        )
        for i, group in enumerate(groups)
    )


@dataclass(frozen=True)
class RowPlan:
    rows: int
    width: int
    blocks: int
    rounds: int
    inputs: tuple[str, ...]
    local_values: frozenset[str]
    input_tiles: tuple[RowTile, ...]
    phases: tuple[RowPhasePlan, ...]
    ub: UBUsage
    tile_rows: int = 1
    bindings: tuple[tuple[str, str], ...] = ()
    segments: RowSegments | None = None

    @property
    def product(self) -> ProductTree | None:
        return next((p.product for p in self.phases if p.product), None)

    @property
    def tree(self) -> SumTree | None:
        # Ordered sums of the same shape run sequentially and share scratch.
        return next((p.tree for p in self.phases if p.tree), None)

    @property
    def output_tiles(self) -> tuple[RowTile, ...]:
        return tuple(
            r.tile
            for p in self.phases
            for r in p.results
            if r.last_use == len(self.phases)
        )

    @property
    def outputs(self) -> tuple[str, ...]:
        return tuple(tile.buffer.name for tile in self.output_tiles)

    def has_shared_row_input(self, split: int, *, varying: bool = False) -> bool:
        """Require the same external vector slice on both sides of the split."""
        # The scheduler split counts logical nodes, including both projections.
        logical = [p for p in self.phases for _ in p.results]
        left = {tile for phase in logical[:split] for tile in phase.inputs}
        right = {tile for phase in logical[split:] for tile in phase.inputs}
        shared = left & right
        return any(
            tile in shared
            and tile.elements == self.width
            and (not varying or not tile.invariant)
            for tile in self.input_tiles
        )

    def fit(self, capacity: int | None) -> "RowPlan":
        """Prefer whole rows, reusing disjoint private tiles only under pressure."""
        if capacity is None:
            if self.width <= MAX_BATCH_WIDTH:
                return self
            capacity = OFFLINE_WIDE_UB_BYTES

        whole = self
        over = self.ub.total_bytes > capacity
        if over:
            whole = self._reuse_private_tiles()
            over = whole.ub.total_bytes > capacity
        if self.tree:
            # Segmenting would change the tree. Its scratch holds one row.
            whole.ub.check(capacity)
            return whole
        # Beyond the original general-purpose range, retain the same input,
        # precision and dependency requirements for both execution paths.
        if self.width > MAX_WIDTH or over:
            scans = reduction_scans(self)
            if self.width > MAX_WIDTH and not scans:
                raise NotImplementedError(
                    "TileLang wide reductions require a single dense FP32 row "
                    "and at most two dependent reductions"
                )
            if over and scans and self.width > LANES:
                # Each scan has its own lifetimes. Use the original logical tiles.
                return plan_segments(self, scans, capacity)
            whole.ub.check(capacity)
        return whole._batch_rows(capacity)

    def _reuse_private_tiles(self) -> "RowPlan":
        """Share a physical allocation only across disjoint private VF lifetimes."""
        slots = {}
        bindings = {}
        for index, phase in enumerate(self.phases):
            for result in phase.results:
                tile = result.tile
                if tile.buffer.name not in self.local_values:
                    continue
                key = tile.buffer.dtype, tile.allocation_size
                pool = slots.setdefault(key, {})
                # Inputs and results of the same VF overlap, including the last read.
                name = next((n for n, last in pool.items() if last < index), tile.name)
                if name != tile.name:
                    bindings[tile.name] = name
                pool[name] = result.last_use
        if not bindings:
            return self
        ub = UBUsage(tuple(a for a in self.ub.allocations if a.name not in bindings))
        return replace(self, ub=ub, bindings=tuple(bindings.items()))

    @property
    def terminal_reduction(self) -> bool:
        # Private statistics and later consumers require register-aligned slots.
        return (
            len(self.phases) == 1
            and self.phases[0].spec is not None
            and not self.local_values
        )

    def _batch_rows(self, capacity: int) -> "RowPlan":
        if self.rows < 2 * self.blocks or self.width > MAX_WIDTH:
            return self
        # Varying operands must be consecutive rows. Padded copies require
        # a dense 2D view covering the entire input.
        fixed = set()
        for tile in self.input_tiles:
            if tile.invariant:
                fixed.add(tile.name)
            elif (
                tile.elements != self.width
                or tile.row_slice.start != ROW * self.width
                or (
                    self.width % LANES
                    and prod(tile.buffer.shape) != self.rows * self.width
                )
            ):
                return self

        if self.terminal_reduction:
            # Bound the serial work per VF and each contiguous result DMA.
            # One existing register-sized slot holds up to 32 packed results.
            itemsize = max(t.buffer.dtype.itemsize for t in self.output_tiles)
            limit = min(
                self.rows, 32, 128 // itemsize, 128 // ceildiv(self.width, LANES)
            )
            fixed.update(t.name for t in self.output_tiles)
        else:
            if (
                self.width > MAX_BATCH_WIDTH
                or self.width % LANES
                or any(t.elements != self.width for t in self.output_tiles)
                or self.product
                or any(isinstance(p.spec, ArgExtremum) for p in self.phases)
            ):
                return self
            limit = self.rounds

        allocations = self.ub.allocations
        static = sum(a.bytes for a in allocations if a.name in fixed)
        varying = self.ub.total_bytes - static
        if varying:
            limit = min(limit, (capacity - static) // varying)
        if limit < 2:
            return self

        # Balance successive waves. For short reductions a larger single
        # wave trades cores for fewer tiny GM stores.
        rounds = ceildiv(self.rounds, limit)
        rows = limit if rounds == 1 else ceildiv(self.rounds, rounds)
        ub = UBUsage(
            tuple(
                a if a.name in fixed else replace(a, elements=a.elements * rows)
                for a in allocations
            )
        )
        return replace(
            self,
            tile_rows=rows,
            blocks=min(self.blocks, ceildiv(self.rows, rows)),
            rounds=rounds,
            ub=ub,
        )

    def padded_input(self, tile: RowTile) -> bool:
        return self.tile_rows > 1 and not tile.invariant and tile.elements % LANES != 0


class TileLangRowKernel:
    """Keep all phases of each row on one core, including any segment scans."""

    def __init__(
        self,
        nodes,
        *,
        max_blocks,
        eliminated_buffers=(),
        ub_capacity_bytes=None,
        force_serial=False,
    ):
        self.nodes = nodes
        self.max_blocks = max_blocks
        self.ub_capacity_bytes = ub_capacity_bytes
        self.force_serial = force_serial
        self._plan: RowPlan | None = None
        self.private = set(eliminated_buffers)
        self.removed_buffers = set()
        self.args = KernelArgs()
        self.buffers: dict[str, RowBuffer] = {}
        self.inputs = {}
        self.outputs = {}
        self.input_tiles: dict[tuple[RowBuffer, RowSlice, int], RowTile] = {}
        self.produced: dict[str, RowTile] = {}
        self.allocations = []
        self.phases: tuple[RowPhasePlan, ...] = ()
        self.call_args = []
        self.registers = count()

    def access(self, name, index, elements, *, output=False, index_output=False):
        graph = V.graph
        if graph.graph_input_storage_offsets.get(name, 0) != 0:
            raise NotImplementedError(
                "TileLang row kernels require zero storage offset"
            )
        buffer = self.buffers.get(name)
        if buffer is None:
            ir_buffer = graph.get_buffer(name)
            dtypes = (*ROW_DTYPES, torch.int64) if index_output else ROW_DTYPES
            buffer = self.buffers[name] = RowBuffer(
                name, static_shape(ir_buffer, dtypes=dtypes), ir_buffer.get_dtype()
            )
        if buffer.dtype == torch.int64 and not index_output:
            raise NotImplementedError(
                "TileLang row index consumers require materialization"
            )
        numel = prod(buffer.shape)
        if numel > torch.iinfo(torch.int32).max:
            raise NotImplementedError("TileLang row views require int32 indices")
        row_slice = plan_row_slice(graph.sizevars, index, self.rows, elements, numel)
        if row_slice is None:
            raise NotImplementedError(
                "TileLang row kernel requires same-row dense accesses"
            )
        size = elements if row_slice.stride else 1
        key = (buffer, row_slice, size)
        if output:
            if (
                name not in self.producer_names
                or name in self.produced
                or size != elements
                or numel != self.rows * elements
                or row_slice.start != self.row * elements
            ):
                raise NotImplementedError(
                    "TileLang row kernel requires dense nonoverlapping stores"
                )
        elif name in self.producer_names:
            # A group-local value exists only at the slice its producer wrote.
            # A different read cannot be satisfied by a new GM copy.
            written = self.produced.get(name)
            if written is None:
                raise NotImplementedError(
                    "TileLang row kernel requires ordered producers"
                )
            if (written.row_slice, written.elements) != (row_slice, size):
                raise NotImplementedError(
                    "TileLang row read must match the producer tile"
                )
            return written
        elif key in self.input_tiles:
            return self.input_tiles[key]

        tile = RowTile(buffer, f"tile{len(self.allocations)}", size, row_slice)
        self.allocations.append(
            UBAllocation(tile.name, tile.allocation_size, buffer.dtype)
        )
        if output:
            self.produced[name] = tile
            if name in self.private:
                self.removed_buffers.add(name)
            else:
                self.outputs[name] = self.args.output(name)
        else:
            self.input_tiles[key] = tile
            if name not in self.inputs:
                self.inputs[name] = self.args.input(name)
        return tile

    def plan(self) -> RowPlan:
        if self._plan is None:
            # A rejected selection may be queried again on the same kernel.
            if not self.phases:
                self._replay()
            blocks = min(self.rows, self.max_blocks)
            base = RowPlan(
                rows=self.rows,
                width=self.width,
                blocks=blocks,
                rounds=ceildiv(self.rows, blocks),
                inputs=tuple(self.inputs),
                local_values=frozenset(self.removed_buffers),
                input_tiles=tuple(self.input_tiles.values()),
                phases=self.phases,
                ub=UBUsage(tuple(self.allocations)),
            )
            if product := base.product:
                base = replace(
                    base, ub=UBUsage((*base.ub.allocations, product.scratch()))
                )
            if tree := base.tree:
                if any(p.tree and p.tree != tree for p in base.phases):
                    raise NotImplementedError(
                        "TileLang row sums require compatible scratch"
                    )
                base = replace(
                    base, ub=UBUsage((*base.ub.allocations, *tree.scratch()))
                )
            self._plan = base.fit(self.ub_capacity_bytes)
        return self._plan

    def _replay(self):
        if not V.graph.is_inference:
            raise NotImplementedError("TileLang supports inference graphs only")
        if any(
            not isinstance(node, SchedulerNode)
            or not isinstance(node.node, ir.ComputedBuffer)
            or node.has_side_effects()
            or node.has_aliasing_or_mutation()
            or node._body.subblocks
            or node._body.indirect_var_ranges
            for node in self.nodes
        ):
            raise NotImplementedError(
                "TileLang row kernels require direct functional LoopBodies"
            )

        first_reduction = next(node for node in self.nodes if node.is_reduction())
        spatial, reduction = first_reduction.get_ranges()
        rows, width = prod(spatial), prod(reduction)
        if (
            not isinstance(rows, (int, sympy.Integer))
            or not isinstance(width, (int, sympy.Integer))
            or rows < 1
            or width < 2
            or rows * width > torch.iinfo(torch.int32).max
        ):
            raise NotImplementedError(
                "TileLang row reduction requires static rows, width >= 2 and int32 indices"
            )
        self.rows, self.width = int(rows), int(width)
        self.row = ROW if rows > 1 else 0
        self.col = COLUMN
        self.producer_names = {node.node.get_name() for node in self.nodes}

        phases = []
        for node in self.nodes:
            sizes, reduction = node.get_ranges()
            if reduction:
                kind = node.node.data.reduction_type
                if (
                    kind not in REDUCTIONS
                    or prod(reduction) != self.width
                    or prod(sizes) != rows
                ):
                    raise NotImplementedError(
                        "TileLang requires supported reductions over the same row domain"
                    )
                data = node.node.data
                tree = data.tree if isinstance(data, GroupedSum) else None
                phase = RowPhase(self, self.width, kind, tree=tree)
                if isinstance(data, ir.ArgReduction):
                    phase.pair_id = data.inner_fn
                indices = loop_indices(sizes, self.row)
                reduce_indices = loop_indices(reduction, self.col)
            else:
                elements = prod(sizes)
                if elements == rows:
                    phase = RowPhase(self, 1)
                    indices = loop_indices(sizes, self.row)
                elif elements == rows * width:
                    phase = RowPhase(self, self.width)
                    indices = loop_indices(sizes, self.row * self.width + self.col)
                else:
                    raise NotImplementedError(
                        "TileLang row kernel requires a row or elementwise map"
                    )
                reduce_indices = []
            with V.set_ops_handler(phase):
                node._body(indices, reduce_indices)
            if phase.result is None or phase.result.buffer.name != node.node.get_name():
                raise NotImplementedError(
                    "TileLang row kernel requires a direct result"
                )
            phases.append(phase)
        self.phases = generate_node_schedule(phases, self.outputs)

    def codegen(self):
        plan = self.plan()
        buffers = self.buffers
        argdefs, self.call_args, _, _ = self.args.python_argdefs()
        parameters = ", ".join(
            f'{arg.name}: T.Tensor({buffers[name].shape}, "{SIMD_DTYPES[buffers[name].dtype]}")'
            for arg, name in zip(argdefs, self.call_args, strict=True)
        )
        source = IndentedBuffer()
        source.writeline("import tilelang.ascend.language as T")
        source.writeline("")
        source.writeline("@T.prim_func")
        source.writeline(f"def main({parameters}):")
        with source.indent():
            for arg, name in zip(argdefs, self.call_args, strict=True):
                buffer = buffers[name]
                source.writeline(flat_view(arg.name, prod(buffer.shape), buffer.dtype))
            padded = {t.name: t for t in plan.input_tiles if plan.padded_input(t)}
            for read in padded.values():
                param = self.inputs[read.buffer.name]
                view = dense_view(param, (plan.rows, plan.width), read.buffer.dtype)
                source.writeline(f"{read.name}_gm = {view}")
            source.writeline(f"with T.Kernel({plan.blocks}) as bx:")
            with source.indent():
                for tile in plan.ub.allocations:
                    if tile.name in padded:
                        stride = padded[tile.name].allocation_size
                        dtype = TILE_DTYPES[tile.dtype]
                        source.writeline(
                            f'{tile.name}_pad = T.alloc_shared(({plan.tile_rows}, {stride}), "{dtype}")'
                        )
                        source.writeline(
                            f'{tile.name} = T.view({tile.name}_pad, ({tile.elements},), dtype="{dtype}")'
                        )
                        continue
                    source.writeline(
                        f"{tile.name} = T.alloc_shared(({tile.elements},), "
                        f'"{TILE_DTYPES[tile.dtype]}")'
                    )
                    if tile.dtype == torch.int64:
                        source.writeline(
                            f'{tile.name}_words = T.view({tile.name}, ({2 * tile.elements},), dtype="int32")'
                        )
                if tree := plan.tree:
                    tree.initialize(source)
                if plan.segments is None:
                    self._load_inputs(source, plan, invariant=True)
                source.writeline(f"for iteration in T.serial({plan.rounds}):")
                with source.indent():
                    first = f"iteration * {plan.blocks} + bx"
                    if plan.tile_rows > 1:
                        first = f"({first}) * {plan.tile_rows}"
                    source.writeline(f"row = {first}")
                    source.writeline(f"if row < {plan.rows}:")
                    with source.indent():
                        self._render_row(source, plan)
        return source.getvalue()

    def _load_inputs(self, source, plan, *, invariant):
        for read in plan.input_tiles:
            if read.invariant != invariant:
                continue
            param = self.inputs[read.buffer.name]
            size = read.elements
            if plan.padded_input(read):
                source.writeline(
                    f"T.copy({read.name}_gm[row:row + valid_rows, :{size}], "
                    f"{read.name}_pad[:valid_rows, :{size}])"
                )
                continue
            if not invariant and plan.tile_rows > 1:
                size = f"{size} * valid_rows"
            source.writeline(
                f"T.copy({param}_flat[{read.start}:{read.start} + {size}], "
                f"{read.name}[:{size}])"
            )

    def _render_row(self, source, plan):
        if plan.segments is not None:
            render_segments(source, plan, self.inputs, self.outputs)
            return
        bindings = dict(plan.bindings)
        batched = plan.tile_rows > 1
        if batched:
            if plan.rows % plan.tile_rows:
                source.writeline(
                    f"valid_rows = T.min({plan.tile_rows}, {plan.rows} - row)"
                )
            else:
                source.writeline(f"valid_rows = {plan.tile_rows}")
        self._load_inputs(source, plan, invariant=False)
        for phase in plan.phases:
            phase.render(
                source,
                batched=batched,
                bindings=bindings,
                packed=batched and plan.terminal_reduction,
            )
        for write in plan.output_tiles:
            param = self.outputs[write.buffer.name]
            size = f"{write.elements} * valid_rows" if batched else write.elements
            source.writeline(
                f"T.copy({write.name}[:{size}], "
                f"{param}_flat[{write.start}:{write.start} + {size}])"
            )
