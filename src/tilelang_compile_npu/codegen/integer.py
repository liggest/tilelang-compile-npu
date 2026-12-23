"""Replay static integer pointwise LoopBodies as scalar SIMT expressions."""

import operator
from dataclasses import dataclass
from math import prod

import sympy
import torch
from torch._inductor import ir
from torch._inductor.codegen.common import KernelArgs
from torch._inductor.ops_handler import DefaultHandler
from torch._inductor.utils import IndentedBuffer, ceildiv
from torch._inductor.virtualized import V
from torch.utils._sympy.functions import FloorDiv, ModularIndexing
from torch.utils._sympy.printers import PythonPrinter

from .indexing import INTEGER_DTYPES, flat_view, loop_indices, plan_access, static_shape

_BINARY_OPS = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "&": operator.and_,
    "|": operator.or_,
    "^": operator.xor,
}
_THREADS = 128


@dataclass(frozen=True)
class Value:
    name: str
    dtype: torch.dtype
    literal: int | None = None


class IntegerKernel(DefaultHandler):
    """An integer lane owns one output element, including fused local results."""

    dtypes = INTEGER_DTYPES

    def __init__(self, group, *, max_blocks, eliminated_buffers=()):
        self.group = group
        self.max_blocks = max_blocks
        self.private = frozenset(eliminated_buffers)
        self.index = sympy.Symbol("lane", integer=True, nonnegative=True)
        self.args = KernelArgs()
        self.call_args = []
        self.buffers = {}
        self.removed_buffers = set()
        self.values = {}
        self.loaded = {}
        self._axis_values = set()
        self.compute = IndentedBuffer()
        self._dense_reads = []
        self._registers = 0
        self._planned = False

    def _default(self, name, args, kwargs):
        raise NotImplementedError(
            f"TileLang integer SIMT does not implement ops.{name}"
        )

    def _emit(self, expression, dtype):
        name = f"v{self._registers}"
        self._registers += 1
        self.compute.writeline(f"{name} = {expression}")
        return Value(name, dtype)

    def _buffer(self, name, access, *, output=False):
        self.buffers[name] = access
        param = self.args.output(name) if output else self.args.input(name)
        return f"{param}_flat"

    def _access(self, name, index):
        return plan_access(
            V.graph, name, index, self.index, self.output_shape, dtypes=self.dtypes
        )

    def load(self, name, index):
        access = self._access(name, index)
        if name in self.values:
            if access.kind != "dense" and self.numel != 1:
                raise NotImplementedError(
                    "TileLang integer fusion requires same-index reads"
                )
            return self.values[name]
        if access.kind == "dense":
            self._dense_reads[-1].add(name)
            address = "lane"
        elif access.kind == "scalar":
            address = "0"
        elif access.kind == "bias":
            address = f"lane % {access.numel}"
        elif access.kind == "row_scalar":
            address = f"lane // {self.output_shape[-1]}"
        else:
            raise NotImplementedError(
                "TileLang integer SIMT requires dense or broadcast inputs"
            )
        key = name, address
        if key not in self.loaded:
            self.loaded[key] = self._emit(
                f"{self._buffer(name, access)}[{address}]", access.dtype
            )
        return self.loaded[key]

    def store(self, name, index, value, mode=None):
        access = self._access(name, index)
        if mode is not None or not (
            access.kind == "dense" or (self.numel == 1 and access.kind == "scalar")
        ):
            raise NotImplementedError(
                "TileLang integer SIMT requires direct dense stores"
            )
        value = self.to_dtype(value, access.dtype)
        self.values[name] = value
        if name in self.private:
            self.removed_buffers.add(name)
            return
        flat = self._buffer(name, access, output=True)
        self.compute.writeline(f"{flat}[lane] = {value.name}")

    def constant(self, value, dtype):
        if dtype not in INTEGER_DTYPES or not isinstance(value, (int, sympy.Integer)):
            raise NotImplementedError(
                "TileLang integer SIMT requires integer constants"
            )
        info = torch.iinfo(dtype)
        if not info.min <= value <= info.max:
            raise NotImplementedError("TileLang integer constant is out of range")
        return Value(f"T.{INTEGER_DTYPES[dtype]}({value})", dtype, int(value))

    def _wrapped_constant(self, value, dtype):
        info = torch.iinfo(dtype)
        return self.constant((value - info.min) % (1 << info.bits) + info.min, dtype)

    def to_dtype(self, x, dtype, src_dtype=None, use_compute_types=True):
        if dtype not in INTEGER_DTYPES or src_dtype not in (None, x.dtype):
            raise NotImplementedError("TileLang integer SIMT requires integer casts")
        if x.dtype == dtype:
            return x
        if x.literal is not None:
            return self._wrapped_constant(x.literal, dtype)
        return self._emit(f'T.Cast("{INTEGER_DTYPES[dtype]}", {x.name})', dtype)

    def index_expr(self, expr, dtype):
        # Match an affine sequence over one original (possibly flattened) axis.
        # Widen the coordinate before applying a 64-bit step or origin.
        if dtype not in INTEGER_DTYPES:
            raise NotImplementedError("TileLang integer index requires int32 or int64")
        expr = V.graph.sizevars.simplify_with_ranges(
            sympy.sympify(expr), {self.index: self.numel}
        )
        if expr.is_Integer:
            return self.constant(expr, dtype)
        offset, body = expr.as_coeff_Add()
        step, coord = body.as_coeff_Mul()
        if coord == self.index:
            extent = self.numel
        elif (
            isinstance(coord, (FloorDiv, ModularIndexing))
            and coord.args[0] == self.index
            and all(
                v.is_Integer and 0 < v <= torch.iinfo(torch.int32).max
                for v in coord.args[1:]
            )
        ):
            extent = ceildiv(self.numel, int(coord.args[1]))
            if isinstance(coord, ModularIndexing):
                extent = min(extent, int(coord.args[2]))
        else:
            raise NotImplementedError(
                "TileLang integer SIMT requires affine axis indices"
            )
        for value in (step, offset, step * (extent - 1), offset + step * (extent - 1)):
            self.constant(value, dtype)
        lane = PythonPrinter().doprint(coord)
        value = self._emit(
            f'T.Cast("{INTEGER_DTYPES[dtype]}", {lane}) * {step} + {offset}', dtype
        )
        self._axis_values.add(value)
        return value

    def _binary(self, op, a, b):
        if a.dtype != b.dtype:
            raise NotImplementedError(
                "TileLang integer binary operands require one dtype"
            )
        dtype = a.dtype
        ty = INTEGER_DTYPES[dtype]
        if a.literal is not None and b.literal is not None:
            return self._wrapped_constant(_BINARY_OPS[op](a.literal, b.literal), dtype)
        if op in ("&", "|", "^"):
            return self._emit(f"{a.name} {op} {b.name}", dtype)
        # Signed overflow is undefined in device C++. Compute modulo 2**bits
        # and convert to the signed representation only after each operation.
        if a.literal is not None and op in ("+", "*"):
            a, b = b, a

        def unsigned(value):
            # TVM rejects an unsigned cast if it proves a negative range bound.
            # Bitcast only live loop coordinates. Arithmetic may fold to a literal
            # and PTODSL cannot bitcast constants.
            if value in self._axis_values:
                return f'T.reinterpret({value.name}, "u{ty}")'
            if value.literal is None:
                return f'T.Cast("u{ty}", {value.name})'
            if abs(value.literal) > torch.iinfo(dtype).max:
                raise NotImplementedError(
                    "TileLang cannot encode unsigned sign-bit literals"
                )
            return f"T.u{ty}({abs(value.literal)})"

        x, y = unsigned(a), unsigned(b)
        if a.literal is not None and a.literal < 0:
            # -k - y = -(y + k); folding 0u - k first is invalid in TVM.
            return self._emit(f'T.Cast("{ty}", T.u{ty}(0) - ({y} + {x}))', dtype)
        if b.literal is not None and b.literal < 0:
            if op == "*":
                x = f"(T.u{ty}(0) - {x})"
            else:
                op = "-" if op == "+" else "+"
        return self._emit(f'T.Cast("{ty}", {x} {op} {y})', dtype)

    def add(self, a, b):
        return self._binary("+", a, b)

    def sub(self, a, b):
        return self._binary("-", a, b)

    def mul(self, a, b):
        return self._binary("*", a, b)

    def neg(self, x):
        return self.sub(self.constant(0, x.dtype), x)

    def bitwise_and(self, a, b):
        return self._binary("&", a, b)

    def bitwise_or(self, a, b):
        return self._binary("|", a, b)

    def bitwise_xor(self, a, b):
        return self._binary("^", a, b)

    def bitwise_not(self, x):
        # PTODSL's SIMT runtime values lack the unary invert operator.
        return self.bitwise_xor(x, self.constant(-1, x.dtype))

    def has_shared_dense_input(self, split):
        left = set().union(*self._dense_reads[:split])
        return any(not left.isdisjoint(reads) for reads in self._dense_reads[split:])

    def plan(self):
        if self._planned:
            return self
        if not V.graph.is_inference:
            raise NotImplementedError("TileLang supports inference graphs only")
        nodes = self.group.get_nodes()
        self.output_shape = static_shape(nodes[0].node, dtypes=self.dtypes)
        self.numel = prod(self.output_shape)
        if self.numel:
            tiles = ceildiv(self.numel, _THREADS)
            self.blocks = min(self.max_blocks, tiles)
            self.rounds = ceildiv(tiles, self.blocks)
            if self.numel >= 2**31 or self.rounds * self.blocks * _THREADS > 2**31:
                raise NotImplementedError(
                    "TileLang integer SIMT requires int32 addresses"
                )
            for node in nodes:
                sizes, reductions = node.get_ranges()
                body = node._body
                if (
                    reductions
                    or prod(sizes) != self.numel
                    or node.has_aliasing_or_mutation()
                    or not isinstance(
                        node.node.get_layout(), (ir.FixedLayout, ir.FlexibleLayout)
                    )
                ):
                    raise NotImplementedError(
                        "TileLang integer SIMT requires functional pointwise maps"
                    )
                self._dense_reads.append(set())
                with V.set_ops_handler(self):
                    body(loop_indices(sizes, self.index), [])
        self._planned = True
        return self

    def codegen(self):
        self.plan()
        if not self.numel:
            return None
        argdefs, self.call_args, _, _ = self.args.python_argdefs()
        bindings = [
            (arg.name, self.buffers[name])
            for arg, name in zip(argdefs, self.call_args, strict=True)
        ]
        parameters = ", ".join(
            f'{arg}: T.Tensor({access.shape}, "{self.dtypes[access.dtype]}")'
            for arg, access in bindings
        )
        source = IndentedBuffer()
        source.splice(f"""
            import tilelang.ascend.language as T

            @T.prim_func
            def main({parameters}):
        """)
        with source.indent():
            for arg, access in bindings:
                source.writeline(flat_view(arg, access.numel, access.dtype))
            source.splice(f"""
                with T.Kernel({self.blocks}) as block:
                    for tile in T.serial({self.rounds}):
                        with T.SimtVF(threads={_THREADS}):
                            for thread in T.Parallel({_THREADS}):
                                lane = (tile * {self.blocks} + block) * {_THREADS} + thread
                                if lane < {self.numel}:
            """)
            with source.indent(5):
                source.splice(self.compute)
        return source.getvalue()
