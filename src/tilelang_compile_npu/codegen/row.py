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
    TILE_DTYPES,
    RowSlice,
    flat_view,
    loop_indices,
    plan_row_slice,
    static_shape,
)
from .ops import TileLangOpsHandler
from .resources import LANES, UBAllocation, UBUsage, VFPressure
from .row_segments import RowSegments, plan_segments, reduction_scans, render_segments
from .row_tree import GroupedSum, SumTree
from .simd_program import SimdProgram

MAX_BATCH_WIDTH = 256
MAX_WIDTH = 4096  # Wider rows require the single-input FP32 scan contract.
MAX_UNROLL = 4
OFFLINE_WIDE_UB_BYTES = 128 * 1024
REDUCTIONS = {
    "sum": ("0.0", "vadd", "vcadd"),
    "max": ('float("-inf")', "vmax", "vcmax"),
    "min": ('float("inf")', "vmin", "vcmin"),
}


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
        self.program = SimdProgram("value", kernel.registers)
        self.loaded = {}
        self.result = None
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
        if (
            dtype != torch.float32
            or src_dtype != torch.float32
            or reduction_type != self.reduction_kind
        ):
            raise NotImplementedError(
                "TileLang row reduction requires an FP32 sum, max or min"
            )
        return self.ops.as_fp32(value)

    def store_reduction(self, name, index, value):
        self.result = self.kernel.access(name, index, 1, output=True)
        if self.tree:
            self.program.write(self.tree.store(value), value)
            return
        _, combine, finish = REDUCTIONS[self.reduction_kind]
        if self.elements <= LANES:
            self.program.write(f"total = T.simd.{finish}({value}, mask)", value)
            self.program.write("out_mask = T.simd.update_mask(1, 32)")
            self.program.write(f"T.simd.vsts({{{self.result.name}}}, total, out_mask)")
            return
        # Mask this chunk's input, preserving partial results in every lane.
        valid = self.program.emit(f"T.simd.vsel({value}, identity, mask)")
        self.program.record(valid, (value,))
        self.program.write(
            f"accumulator = T.simd.{combine}(accumulator, {valid}, full_mask)", valid
        )

    def freeze(self, wait_for, last_use):
        schedule = self.program.schedule()
        return RowPhasePlan(
            inputs=tuple(self.loaded),
            output=self.result,
            elements=self.elements,
            reduction_kind=self.reduction_kind,
            body_template=schedule.body.getvalue(),
            wait_for=wait_for,
            last_use=last_use,
            pressure=schedule.pressure,
            force_serial=self.kernel.force_serial,
            tree=self.tree,
        )


@dataclass(frozen=True)
class RowPhasePlan:
    inputs: tuple[RowTile, ...]
    output: RowTile
    elements: int
    reduction_kind: str | None
    body_template: str = field(repr=False)
    wait_for: tuple[int, ...]  # Producer VF scopes that must have completed.
    last_use: int  # Inclusive. The GM writeback follows the final VF scope.
    pressure: VFPressure
    force_serial: bool = False
    tree: SumTree | None = None

    @property
    def chunks(self) -> int:
        return (self.elements + LANES - 1) // LANES

    @property
    def unroll(self) -> bool:
        # Long unrolled VFs can overflow the compiler's spill stack even
        # when all the explicit row allocations fit in UB.
        limit = 1 if self.force_serial else MAX_UNROLL
        return self.chunks <= limit and self.pressure.allows_unroll(
            self.chunks, reduction=self.reduction_kind is not None
        )

    @property
    def reduction_ops(self):
        return REDUCTIONS[self.reduction_kind]

    def render(self, source, *, batched=False, bindings=None, segmented=False):
        addresses = {
            tile.name: tile.address(batched=batched, bindings=bindings)
            for tile in (*self.inputs, self.output)
        }
        if self.tree:
            self.tree.render(
                source,
                self.body_template.format_map(addresses),
                addresses[self.output.name],
            )
            return
        source.writeline("with T.SimdVF():")
        if batched:
            with source.indent():
                source.writeline("for local_row in T.serial(valid_rows):")
        accumulate = self.reduction_kind and self.chunks > 1
        with source.indent(2 if batched else 1):
            if accumulate:
                identity, _, finish = self.reduction_ops
                source.writeline("full_mask = T.simd.pset(32)")
                source.writeline(
                    f'identity = T.simd.vdup({identity}, "float32", full_mask)'
                )
                source.writeline('accumulator = T.simd.alloc_var("float32")')
                # Segment scans carry all lanes between VFs. Horizontally
                # reducing each segment here would reorder the additions.
                initial = (
                    f"T.simd.vld({self.output.name}[0])" if segmented else "identity"
                )
                source.writeline(f"accumulator = {initial}")
            loop = "unroll" if not segmented and self.unroll else "serial"
            chunks = f"T.ceildiv(valid, {LANES})" if segmented else self.chunks
            extent = "valid" if segmented else self.elements
            source.writeline(f"for chunk in T.{loop}({chunks}):")
            with source.indent():
                source.writeline(f"offset = chunk * {LANES}")
                source.writeline(
                    f"mask = T.simd.update_mask(T.min({LANES}, {extent} - offset), 32)"
                )
                source.splice(self.body_template.format_map(addresses))
            if accumulate:
                dest = addresses[self.output.name]
                if segmented:
                    source.writeline(f"T.simd.vsts({dest}, accumulator, full_mask)")
                    return
                source.writeline(f"total = T.simd.{finish}(accumulator, full_mask)")
                source.writeline("out_mask = T.simd.update_mask(1, 32)")
                source.writeline(f"T.simd.vsts({dest}, total, out_mask)")


def generate_node_schedule(phases: list[RowPhase], outputs) -> tuple[RowPhasePlan, ...]:
    """Keep the original VF order, including reduction finishes and precision casts."""
    # A phase defines its tile at the end of its VF scope. A visible result
    # remains live through the final copy even when also read by a later VF.
    producers = {phase.result: i for i, phase in enumerate(phases)}
    last_use = [
        len(phases) if phase.result.buffer.name in outputs else i
        for i, phase in enumerate(phases)
    ]
    dependencies = []
    for i, phase in enumerate(phases):
        wait_for = tuple(producers[t] for t in phase.loaded if t in producers)
        for producer in wait_for:
            if producer >= i:
                raise NotImplementedError(
                    "TileLang row kernel requires ordered producers"
                )
            last_use[producer] = max(last_use[producer], i)
        dependencies.append(wait_for)
    return tuple(
        phase.freeze(dependencies[i], last_use[i]) for i, phase in enumerate(phases)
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
    def tree(self) -> SumTree | None:
        # Ordered sums of the same shape run sequentially and share scratch.
        return next((p.tree for p in self.phases if p.tree), None)

    @property
    def output_tiles(self) -> tuple[RowTile, ...]:
        return tuple(p.output for p in self.phases if p.last_use == len(self.phases))

    @property
    def outputs(self) -> tuple[str, ...]:
        return tuple(tile.buffer.name for tile in self.output_tiles)

    def has_shared_row_input(self, split: int, *, varying: bool = False) -> bool:
        """Require the same external vector slice on both sides of the split."""
        left = {tile for phase in self.phases[:split] for tile in phase.inputs}
        right = {tile for phase in self.phases[split:] for tile in phase.inputs}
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
            tile = phase.output
            if tile.buffer.name not in self.local_values:
                continue
            key = tile.buffer.dtype, tile.allocation_size
            pool = slots.setdefault(key, {})
            # Inputs and results of the same VF overlap, including the last read.
            name = next((n for n, last in pool.items() if last < index), tile.name)
            if name != tile.name:
                bindings[tile.name] = name
            pool[name] = phase.last_use
        if not bindings:
            return self
        ub = UBUsage(tuple(a for a in self.ub.allocations if a.name not in bindings))
        return replace(self, ub=ub, bindings=tuple(bindings.items()))

    def _batch_rows(self, capacity: int) -> "RowPlan":
        if (
            self.rows < 2 * self.blocks
            or self.width > MAX_BATCH_WIDTH
            or self.width % LANES
        ):
            return self
        # Each GM copy must cover consecutive, unpadded rows. A fixed weight
        # and a varying scalar may come from different slices of one input.
        resident = {t.name for t in self.input_tiles if t.invariant}
        for tile in (*self.input_tiles, *self.output_tiles):
            if tile.name not in resident and (
                tile.elements != self.width or tile.row_slice.start != ROW * self.width
            ):
                return self

        allocations = self.ub.allocations
        fixed = sum(a.bytes for a in allocations if a.name in resident)
        per_row = self.ub.total_bytes - fixed
        limit = (capacity - fixed) // per_row
        if limit < 2:
            return self

        # Minimize DMA rounds, then use the smallest batch with that round count.
        rounds = ceildiv(self.rounds, limit)
        rows = ceildiv(self.rounds, rounds)
        ub = UBUsage(
            tuple(
                a if a.name in resident else replace(a, elements=a.elements * rows)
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

    def access(self, name, index, elements, *, output=False):
        graph = V.graph
        if graph.graph_input_storage_offsets.get(name, 0) != 0:
            raise NotImplementedError(
                "TileLang row kernels require zero storage offset"
            )
        buffer = self.buffers.get(name)
        if buffer is None:
            ir_buffer = graph.get_buffer(name)
            buffer = self.buffers[name] = RowBuffer(
                name, static_shape(ir_buffer, dtypes=ROW_DTYPES), ir_buffer.get_dtype()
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
            if tree := base.tree:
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
        if len(reduction) != 1:
            raise NotImplementedError("TileLang row kernel requires one reduction axis")
        rows, width = prod(spatial), reduction[0]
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
                    or tuple(reduction) != (self.width,)
                    or prod(sizes) != rows
                ):
                    raise NotImplementedError(
                        "TileLang requires an independent sum, max or min by row"
                    )
                data = node.node.data
                tree = data.tree if isinstance(data, GroupedSum) else None
                phase = RowPhase(self, self.width, kind, tree=tree)
                indices, reduce_indices = loop_indices(sizes, self.row), [self.col]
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
            f'{arg.name}: T.Tensor({buffers[name].shape}, "{ROW_DTYPES[buffers[name].dtype]}")'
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
            source.writeline(f"with T.Kernel({plan.blocks}) as bx:")
            with source.indent():
                for tile in plan.ub.allocations:
                    source.writeline(
                        f"{tile.name} = T.alloc_shared(({tile.elements},), "
                        f'"{TILE_DTYPES[tile.dtype]}")'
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
            phase.render(source, batched=batched, bindings=bindings)
        for write in plan.output_tiles:
            param = self.outputs[write.buffer.name]
            size = f"{write.elements} * valid_rows" if batched else write.elements
            source.writeline(
                f"T.copy({write.name}[:{size}], "
                f"{param}_flat[{write.start}:{write.start} + {size}])"
            )
