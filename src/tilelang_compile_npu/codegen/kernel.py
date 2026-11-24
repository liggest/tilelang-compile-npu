"""Replay pointwise LoopBodies into explicit, bounded Ascend SIMD tiles."""

from __future__ import annotations

import math

import sympy
from torch._inductor.codegen.common import KernelArgs
from torch._inductor.utils import IndentedBuffer
from torch._inductor.virtualized import V

from .indexing import loop_indices, plan_access, static_shape
from .ops import TileLangOpsHandler


class TileLangKernel:
    """One kernel owns its arguments, local values and 64-lane fp32 tiles."""

    # The current tile holds one 256-byte register of fp32 values.
    block_size = 64

    def __init__(self, node, *, max_blocks, eliminated_buffers=()):
        self.node = node
        self.max_blocks = max_blocks
        self.args = KernelArgs()
        self.call_args: list[str] = []
        self.removed_buffers = set(eliminated_buffers)
        self.allocations = IndentedBuffer()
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
        parameter = self.args.output(name) if output else self.args.input(name)
        return f"{parameter}_flat"

    def _allocate_tile(self, name, *, initialize=False):
        self.allocations.writeline(
            f'{name} = T.alloc_shared(({self.block_size},), "float32")'
        )
        if initialize:
            self.initializations.writeline(f"T.fill({name}, 0.0)")

    def load(self, name, index):
        access = plan_access(V.graph, name, index, self.index, self.output_shape)
        if name in self.values:
            return self.values[name]
        if name in self.loaded:
            return self.loaded[name]
        flat = self._buffer(name, access)
        register = self._new_register()
        tile = f"{register}_ub"
        self._allocate_tile(tile, initialize=True)
        start = {"dense": "base", "bias": "column", "scalar": "0"}[access.kind]
        length = "1" if access.kind == "scalar" else "valid"
        self.loads.writeline(
            f"T.copy({flat}[{start}:{start} + {length}], {tile}[:{length}])"
        )
        self.compute.writeline(f"{register} = T.simd.vld({tile}[0])")
        if access.kind == "scalar":
            broadcast = self._new_register()
            self.compute.writeline(f"{broadcast} = T.simd.vdupv({register}, mask)")
            register = broadcast
        self.loaded[name] = register
        return register

    def store(self, name, index, value, mode=None):
        if mode is not None:
            raise NotImplementedError(f"TileLang does not implement store mode {mode}")
        access = plan_access(V.graph, name, index, self.index, self.output_shape)
        self.values[name] = value
        if name in self.removed_buffers:
            return
        flat = self._buffer(name, access, output=True)
        tile = f"{self.args.output(name)}_ub"
        self._allocate_tile(tile)
        self.compute.writeline(f"T.simd.vsts({tile}[0], {value}, mask)")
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
        argdefs, self.call_args, _, _ = self.args.python_argdefs()
        parameters = ", ".join(
            f'{arg.name}: T.Tensor({self.buffers[name].shape!r}, "float32")'
            for arg, name in zip(argdefs, self.call_args, strict=True)
        )
        width = self.output_shape[-1] if self.has_bias else self.numel
        tiles_per_row = (width + self.block_size - 1) // self.block_size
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
                source.writeline(f"for iteration in T.serial({rounds}):")
                with source.indent():
                    source.writeline(f"tile = iteration * {grid} + bx")
                    source.writeline(f"if tile < {tile_count}:")
                    with source.indent():
                        source.writeline(f"row = tile // {tiles_per_row}")
                        source.writeline(
                            f"column = tile % {tiles_per_row} * {self.block_size}"
                        )
                        source.writeline(f"base = row * {width} + column")
                        source.writeline(
                            f"valid = T.min({self.block_size}, {width} - column)"
                        )
                        source.splice(self.initializations)
                        source.splice(self.loads)
                        source.writeline("with T.SimdVF():")
                        with source.indent():
                            source.writeline("mask = T.simd.update_mask(valid, 32)")
                            source.splice(self.compute)
                        source.splice(self.stores)
        return source.getvalue()
