"""Emit a single pointwise LoopBody as an explicit Ascend SIMD kernel."""

from __future__ import annotations

import sympy
import torch
from torch._inductor.codegen.common import KernelArgs
from torch._inductor.ops_handler import DefaultHandler
from torch._inductor.utils import IndentedBuffer
from torch._inductor.virtualized import V


class TileLangKernel(DefaultHandler):
    """G1: static, contiguous fp32 buffers with complete 64-element tiles.

    LoopBody replay calls load/add/store below. KernelArgs owns both the
    TileLang parameter names and the corresponding wrapper argument order.
    Each SIMD register holds 256 bytes, or 64 fp32 elements.
    """

    block_size = 64

    def __init__(self, node):
        self.node = node
        self.args = KernelArgs()
        self.call_args: list[str] = []
        self.allocations = IndentedBuffer()
        self.loads = IndentedBuffer()
        self.compute = IndentedBuffer()
        self.stores = IndentedBuffer()
        self.index = sympy.Symbol("tilelang_index", integer=True, nonnegative=True)
        self.numel = 0
        self.num_registers = 0

    def _default(self, name, args, kwargs):
        raise NotImplementedError(f"TileLang G1 does not implement ops.{name}")

    def _check_buffer(self, name, index):
        buffer = V.graph.get_buffer(name)
        if buffer.get_dtype() != torch.float32:
            raise NotImplementedError(f"TileLang G1 requires fp32: {name}")
        if (
            tuple(buffer.get_size()) != (self.numel,)
            or tuple(buffer.get_stride()) != (1,)
            or buffer.get_layout().offset != 0
        ):
            raise NotImplementedError(
                f"TileLang G1 requires one-dimensional contiguous buffers "
                f"of length {self.numel} with zero offset: {name}"
            )
        if index != self.index:
            raise NotImplementedError(
                f"TileLang G1 requires direct contiguous indexing: {name}[{index}]"
            )

    def _new_register(self):
        name = f"reg{self.num_registers}"
        self.num_registers += 1
        return name

    def _allocate_tile(self, name):
        self.allocations.writeline(
            f'{name} = T.alloc_shared(({self.block_size},), "float32")'
        )

    def load(self, name, index):
        self._check_buffer(name, index)
        parameter = self.args.input(name)
        register = self._new_register()
        tile = f"{register}_ub"
        self._allocate_tile(tile)
        self.loads.writeline(
            f"T.copy({parameter}[base:base + {self.block_size}], {tile})"
        )
        self.compute.writeline(f"{register} = T.simd.vld({tile}[0])")
        return register

    def add(self, left, right):
        register = self._new_register()
        self.compute.writeline(f"{register} = T.simd.vadd({left}, {right}, mask)")
        return register

    def store(self, name, index, value, mode=None):
        if mode is not None:
            raise NotImplementedError(
                f"TileLang G1 does not implement store mode {mode}"
            )
        self._check_buffer(name, index)
        parameter = self.args.output(name)
        tile = f"{parameter}_ub"
        self._allocate_tile(tile)
        self.compute.writeline(f"T.simd.vsts({tile}[0], {value}, mask)")
        self.stores.writeline(
            f"T.copy({tile}, {parameter}[base:base + {self.block_size}])"
        )

    def codegen(self) -> str:
        if not V.graph.is_inference:
            raise NotImplementedError("TileLang G1 supports inference graphs only")
        nodes = self.node.get_nodes()
        if len(nodes) != 1 or self.node.is_reduction():
            raise NotImplementedError(
                "TileLang G1 requires a single pointwise node without fusion or reduction"
            )
        node = nodes[0]
        sizes, reduction_sizes = node.get_ranges()
        body = node._body
        if len(sizes) != 1 or reduction_sizes or len(body.var_ranges) != 1:
            raise NotImplementedError("TileLang G1 requires a one-dimensional loop")
        extent = sizes[0]
        if not isinstance(extent, (int, sympy.Integer)):
            raise NotImplementedError("TileLang G1 requires a static loop extent")
        self.numel = int(extent)
        if self.numel <= 0 or self.numel % self.block_size:
            raise NotImplementedError(
                "TileLang G1 requires a positive length divisible by 64; "
                "tail tiles are not implemented"
            )
        if body.subblocks or body.indirect_var_ranges:
            raise NotImplementedError(
                "TileLang G1 does not implement masked or indirect indexing"
            )

        with V.set_ops_handler(self):
            body([self.index], [])

        argdefs, self.call_args, _, _ = self.args.python_argdefs()
        parameters = ", ".join(
            f'{arg.name}: T.Tensor(({self.numel},), "float32")' for arg in argdefs
        )
        source = IndentedBuffer()
        source.writeline("import tilelang.ascend.language as T")
        source.writeline("")
        source.writeline("")
        source.writeline("@T.prim_func")
        source.writeline(f"def main({parameters}):")
        with source.indent():
            source.writeline(f"with T.Kernel({self.numel // self.block_size}) as bx:")
            with source.indent():
                source.splice(self.allocations)
                source.writeline(f"base = bx * {self.block_size}")
                source.splice(self.loads)
                source.writeline("with T.SimdVF():")
                with source.indent():
                    source.writeline("mask = T.simd.pset(32)")
                    source.splice(self.compute)
                source.splice(self.stores)
        return source.getvalue()
