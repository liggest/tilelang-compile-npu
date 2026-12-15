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
    ROW,
    SCALE_GROUP_SIZE,
    SIMD_DTYPES,
    TILE_DTYPES,
    flat_view,
    loop_indices,
    plan_access,
    resolve_non_owning_access,
    static_shape,
    static_sizes,
)
from .ops import TileLangOpsHandler

GROUP_BROADCASTS = ("group_scale", "block_scale")
SCALAR_LOADS = ("scalar", "row_scalar", *GROUP_BROADCASTS)


def _scalar_load(access):
    return access.kind in SCALAR_LOADS or (
        access.row_slice is not None and access.row_slice.stride == 0
    )


class TileLangKernel:
    """One kernel owns its arguments, typed UB tiles and 64 FP32 compute lanes."""

    # SIMD registers stay 256 bytes; one DMA tile may hold several registers.
    block_size = 64
    max_tile_size = 1024
    dma_alignment = 32

    def __init__(self, node, *, max_blocks, eliminated_buffers=()):
        self.node = node
        self.max_blocks = max_blocks
        self.args = KernelArgs()
        self.call_args: list[str] = []
        self.removed_buffers = set(eliminated_buffers)
        self.tile_size = self.block_size
        self.pipelined_tiles = []
        self.allocations = IndentedBuffer()
        self.prologue = IndentedBuffer()
        self.initializations = IndentedBuffer()
        self.loads = IndentedBuffer()
        self.compute = IndentedBuffer()
        self.stores = IndentedBuffer()
        self.index = sympy.Symbol("tilelang_index", integer=True, nonnegative=True)
        self.num_registers = 0
        self.numel = 0
        self.output_shape = ()
        self.mutation_target = None
        self.buffers = {}
        self.values = {}
        self.loaded = {}
        self.has_bias = False
        self.has_row_scalar = False
        self.has_group_scale = False
        self.has_row_slice = False
        self.pack_bias_rows = False
        self.ops = TileLangOpsHandler(
            emit=self.emit_compute, load=self.load, store=self.store
        )

    def _new_register(self):
        name = f"reg{self.num_registers}"
        self.num_registers += 1
        return name

    def emit_compute(self, expression):
        register = self._new_register()
        self.compute.writeline(f"{register} = {expression}")
        return register

    def _buffer(self, name, access, *, output=False):
        self.buffers[name] = access
        self.has_bias |= access.kind == "bias"
        self.has_row_scalar |= access.kind == "row_scalar"
        self.has_group_scale |= access.kind in GROUP_BROADCASTS
        self.has_row_slice |= access.row_slice is not None
        parameter = self.args.output(name) if output else self.args.input(name)
        return f"{parameter}_flat"

    def _allocate_tile(
        self, name, dtype, *, initialize=False, one_register=False, invariant=False
    ):
        size = self.block_size if one_register else self.tile_size
        self.allocations.writeline(
            f'{name} = T.alloc_shared(({size},), "{TILE_DTYPES[dtype]}")'
        )
        # A byte load unpacks only its own lane and vcmps masks the tail.
        # Neither target supports T.fill on uint8 buffers.
        initialize = initialize and dtype != torch.bool
        if invariant:
            if initialize:
                self.prologue.writeline(f"T.fill({name}, 0.0)")
        else:
            self.pipelined_tiles.append(name)
            if initialize:
                self.initializations.writeline(f"T.fill({name}, 0.0)")

    def load(self, name, index):
        name, index = resolve_non_owning_access(V.graph, name, index)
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
            V.graph, name, index, self.index, self.output_shape, dtypes=SIMD_DTYPES
        )
        if name in self.values:
            if access.kind not in ("dense", "scalar"):
                raise NotImplementedError(f"TileLang requires same-index reuse: {name}")
            return self.values[name]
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
        broadcast = _scalar_load(access)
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
        self._allocate_tile(tile, access.dtype, one_register=True, invariant=True)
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

    def _load_tile(self, name, access, tile, tile_step):
        flat = f"{self.args.input(name)}_flat"
        if access.kind == "bias" and self.pack_bias_rows:
            self._load_packed_bias(flat, access, tile)
            return
        scalar = _scalar_load(access)
        # A bias that fits in one tile has the same column range on every row.
        # Load it once per core, outside the pipeline's rotating DMA buffers.
        invariant = access.kind == "scalar" or (
            access.kind == "bias" and self.output_shape[-1] <= tile_step
        )
        self._allocate_tile(
            tile,
            access.dtype,
            initialize=not invariant or scalar or access.numel < self.tile_size,
            one_register=scalar,
            invariant=invariant,
        )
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
        if name in self.removed_buffers:
            return
        flat = self._buffer(name, access, output=True)
        tile = f"{self.args.output(name)}_ub"
        self.compute.writeline(self.ops.render_vector_store(f"{tile}[offset]", value))
        self.stores.writeline(
            f"T.copy({tile}[:valid], {flat}[{start}:{start} + valid])"
        )

    def codegen(self) -> str | None:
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
            return None
        # Keep small graphs distributed over the cores; cap DMA size for UB usage.
        registers_per_core = max(1, self.numel // (self.max_blocks * self.block_size))
        self.tile_size = min(self.max_tile_size, registers_per_core * self.block_size)
        for node in nodes:
            sizes, reduction_sizes = node.get_ranges()
            body = node._body
            if reduction_sizes or math.prod(sizes) != self.numel:
                raise NotImplementedError(
                    "TileLang requires one common pointwise domain"
                )
            if body.subblocks or body.indirect_var_ranges:
                raise NotImplementedError(
                    "TileLang does not implement masked or indirect indexing"
                )
            if node.node.get_mutation_names() and self.mutation_target is None:
                raise NotImplementedError("TileLang does not implement mutation")
            with V.set_ops_handler(self.ops):
                body(loop_indices(sizes, self.index), [])

        return self._render_source()

    def _render_source(self):
        row_tiling = (
            self.has_bias
            or self.has_row_scalar
            or self.has_group_scale
            or self.has_row_slice
        )
        width = self.output_shape[-1] if row_tiling else self.numel
        self.pack_bias_rows = (
            self.has_bias
            and not (self.has_row_scalar or self.has_group_scale or self.has_row_slice)
            and self.mutation_target is None
            and self.block_size % width == 0
            and all(
                width * access.dtype.itemsize % self.dma_alignment == 0
                for access in self.buffers.values()
                if access.kind != "scalar"
            )
        )
        if self.pack_bias_rows:
            # Every vector starts at the same bias phase. Use one contiguous
            # DMA tile per core when it fits, including a masked final vector.
            width = self.numel
            grid_elements = self.max_blocks * self.block_size
            registers = (width + grid_elements - 1) // grid_elements
            self.tile_size = min(self.max_tile_size, registers * self.block_size)
        # A group tile processes 32 useful lanes in one full-sized register.
        tile_step = SCALE_GROUP_SIZE if self.has_group_scale else self.tile_size
        self.tile_size = max(tile_step, self.block_size)
        for (name, access), (tile, _) in self.loaded.items():
            self._load_tile(name, access, tile, tile_step)
        for name in self.values:
            if name not in self.removed_buffers:
                self._allocate_tile(
                    f"{self.args.output(name)}_ub", self.buffers[name].dtype
                )
        argdefs, self.call_args, _, _ = self.args.python_argdefs()
        parameters = ", ".join(
            f"{arg.name}: T.Tensor({self.buffers[name].shape!r}, "
            f'"{SIMD_DTYPES[self.buffers[name].dtype]}")'
            for arg, name in zip(argdefs, self.call_args, strict=True)
        )
        tiles_per_row = (width + tile_step - 1) // tile_step
        tile_count = self.numel // width * tiles_per_row
        grid = min(tile_count, self.max_blocks)
        rounds = (tile_count + grid - 1) // grid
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
                    versions = ", ".join(f"{name}: 2" for name in self.pipelined_tiles)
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
                        source.writeline(
                            f"column = tile % {tiles_per_row} * {tile_step}"
                        )
                        source.writeline(f"base = row * {width} + column")
                        source.writeline(
                            f"valid = T.min({tile_step}, {width} - column)"
                        )
                        if (
                            width % tile_step or tile_step < self.tile_size
                        ) and self.initializations.getvalue():
                            source.writeline(f"if valid < {self.tile_size}:")
                            with source.indent():
                                source.splice(self.initializations)
                        source.splice(self.loads)
                        source.writeline("with T.SimdVF():")
                        with source.indent():
                            source.writeline(
                                f"for vector in T.serial(T.ceildiv(valid, {self.block_size})):"
                            )
                            with source.indent():
                                source.writeline(f"offset = vector * {self.block_size}")
                                if self.has_bias:
                                    value = "0" if self.pack_bias_rows else "offset"
                                    source.writeline(f"bias_offset = {value}")
                                source.writeline(
                                    f"mask = T.simd.update_mask(T.min({self.block_size}, valid - offset), 32)"
                                )
                                source.splice(self.compute)
                        source.splice(self.stores)
        return source.getvalue()
