"""Replay pointwise LoopBodies into explicit, bounded Ascend SIMD tiles."""

from __future__ import annotations

import math

import sympy
from torch._inductor.codegen.common import KernelArgs
from torch._inductor.utils import IndentedBuffer
from torch._inductor.virtualized import V

from .indexing import (
    FLOAT_DTYPES,
    SCALE_GROUP_SIZE,
    loop_indices,
    plan_access,
    static_shape,
)
from .ops import TileLangOpsHandler

GROUP_BROADCASTS = ("group_scale", "block_scale")
SCALAR_LOADS = ("scalar", "row_scalar", *GROUP_BROADCASTS)


class TileLangKernel:
    """One kernel owns its arguments, typed UB tiles and 64 FP32 compute lanes."""

    # SIMD registers stay 256 bytes; one DMA tile may hold several registers.
    block_size = 64
    max_tile_size = 1024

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
        self.buffers = {}
        self.values = {}
        self.loaded = {}
        self.has_bias = False
        self.has_row_scalar = False
        self.has_group_scale = False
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
        parameter = self.args.output(name) if output else self.args.input(name)
        return f"{parameter}_flat"

    def _allocate_tile(
        self, name, dtype, *, initialize=False, scalar=False, invariant=False
    ):
        size = self.block_size if scalar else self.tile_size
        self.allocations.writeline(
            f'{name} = T.alloc_shared(({size},), "{FLOAT_DTYPES[dtype]}")'
        )
        if invariant:
            if initialize:
                self.prologue.writeline(f"T.fill({name}, 0.0)")
        else:
            self.pipelined_tiles.append(name)
            if initialize:
                self.initializations.writeline(f"T.fill({name}, 0.0)")

    def load(self, name, index):
        access = plan_access(V.graph, name, index, self.index, self.output_shape)
        if name in self.values:
            return self.values[name]
        if name in self.loaded:
            return self.loaded[name]
        flat = self._buffer(name, access)
        tile = f"{flat}_ub"
        broadcast = access.kind in SCALAR_LOADS
        offset = "0" if broadcast else "offset"
        register = self.ops.load_vector(f"{tile}[{offset}]", access.dtype)
        if broadcast:
            value = self.ops.as_fp32(register)
            register = self.emit_compute(f"T.simd.vdupv({value}, mask)")
        self.loaded[name] = register
        return register

    def _load_tile(self, name, tile_step):
        access = self.buffers[name]
        flat = f"{self.args.input(name)}_flat"
        tile = f"{flat}_ub"
        scalar = access.kind in SCALAR_LOADS
        # A bias that fits in one tile has the same column range on every row.
        # Load it once per core, outside the pipeline's rotating DMA buffers.
        invariant = access.kind == "scalar" or (
            access.kind == "bias" and self.output_shape[-1] <= tile_step
        )
        self._allocate_tile(
            tile,
            access.dtype,
            initialize=not invariant or scalar or access.numel < self.tile_size,
            scalar=scalar,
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
        start = "0" if invariant else starts[access.kind]
        length = str(access.numel) if invariant else "1" if scalar else "valid"
        loads = self.prologue if invariant else self.loads
        loads.writeline(
            f"T.copy({flat}[{start}:{start} + {length}], {tile}[:{length}])"
        )

    def store(self, name, index, value, mode=None):
        if mode is not None:
            raise NotImplementedError(f"TileLang does not implement store mode {mode}")
        access = plan_access(V.graph, name, index, self.index, self.output_shape)
        if access.kind not in ("dense", "scalar"):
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
        self.stores.writeline(f"T.copy({tile}[:valid], {flat}[base:base + valid])")

    def codegen(self) -> str | None:
        if not V.graph.is_inference:
            raise NotImplementedError("TileLang supports inference graphs only")
        nodes = self.node.get_nodes()
        if self.node.is_reduction():
            raise NotImplementedError("TileLang does not implement reductions")
        output = nodes[0].get_outputs()[0].get_name()
        self.output_shape = static_shape(V.graph.get_buffer(output))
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
            if node.node.get_mutation_names():
                raise NotImplementedError("TileLang does not implement mutation")
            with V.set_ops_handler(self.ops):
                body(loop_indices(sizes, self.index), [])

        return self._render_source()

    def _render_source(self):
        # A group tile processes 32 useful lanes in one full-sized register.
        tile_step = SCALE_GROUP_SIZE if self.has_group_scale else self.tile_size
        self.tile_size = max(tile_step, self.block_size)
        for name in self.loaded:
            self._load_tile(name, tile_step)
        for name in self.values:
            if name not in self.removed_buffers:
                self._allocate_tile(
                    f"{self.args.output(name)}_ub", self.buffers[name].dtype
                )
        argdefs, self.call_args, _, _ = self.args.python_argdefs()
        parameters = ", ".join(
            f"{arg.name}: T.Tensor({self.buffers[name].shape!r}, "
            f'"{FLOAT_DTYPES[self.buffers[name].dtype]}")'
            for arg, name in zip(argdefs, self.call_args, strict=True)
        )
        width = (
            self.output_shape[-1]
            if self.has_bias or self.has_row_scalar or self.has_group_scale
            else self.numel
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
                source.writeline(f"{arg.name}_flat = T.view({arg.name}, ({size},))")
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
                                source.writeline(
                                    f"mask = T.simd.update_mask(T.min({self.block_size}, valid - offset), 32)"
                                )
                                source.splice(self.compute)
                        source.splice(self.stores)
        return source.getvalue()
