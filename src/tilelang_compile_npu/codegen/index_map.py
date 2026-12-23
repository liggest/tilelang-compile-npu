"""Read-only SIMT indexing for functional LoopBodies with dense destinations."""

import math

import sympy
import torch
from torch._inductor.utils import IndentedBuffer
from torch._inductor.virtualized import V
from torch.utils._sympy.functions import FloorDiv, ModularIndexing
from torch.utils._sympy.printers import PythonPrinter
from torch.utils._sympy.value_ranges import ValueRanges, bound_sympy

from .indexing import FLOAT_DTYPES, INTEGER_DTYPES, Access, static_shape
from .integer import IntegerKernel, Value


class IndexMapKernel(IntegerKernel):
    """Replay a single map. Only read addresses may depend on runtime data."""

    dtypes = {**INTEGER_DTYPES, **FLOAT_DTYPES}

    @staticmethod
    def accepts(node):
        body = node._body
        return body is not None and bool(
            body.subblocks
            or body.indirect_var_ranges
            or (
                node.node.get_dtype() in FLOAT_DTYPES
                and body.root_block.graph.find_nodes(
                    op="call_method", target="index_expr"
                )
            )
        )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.indirect = {}
        self.in_mask = False

    def index_expr(self, expr, dtype):
        if dtype == torch.float32:
            coord = super().index_expr(expr, torch.int32)
            return self._emit(f'T.Cast("float32", {coord.name})', dtype)
        return super().index_expr(expr, dtype)

    def constant(self, value, dtype):
        if (
            dtype in FLOAT_DTYPES
            and math.isfinite(value)
            and abs(value) <= torch.finfo(dtype).max
        ):
            return Value(f'T.Cast("{FLOAT_DTYPES[dtype]}", {float(value)!r})', dtype)
        return super().constant(value, dtype)

    def to_dtype(self, x, dtype, src_dtype=None, use_compute_types=True):
        if x.dtype == dtype:
            return x
        # Inductor can bracket a nearest-neighbour read with promotion to
        # FP32 and conversion back to the original storage type.
        if x.dtype in FLOAT_DTYPES and dtype in FLOAT_DTYPES:
            return self._emit(f'T.Cast("{FLOAT_DTYPES[dtype]}", {x.name})', dtype)
        if x.dtype == torch.float32 and dtype in INTEGER_DTYPES:
            return self._emit(f'T.Cast("{INTEGER_DTYPES[dtype]}", {x.name})', dtype)
        if x.dtype not in INTEGER_DTYPES:
            raise NotImplementedError("TileLang unsupported index map cast")
        return super().to_dtype(x, dtype, src_dtype, use_compute_types)

    def _binary(self, op, a, b):
        if a.dtype == b.dtype == torch.float32 and op in ("+", "-", "*"):
            return self._emit(f"{a.name} {op} {b.name}", a.dtype)
        if a.dtype not in INTEGER_DTYPES:
            raise NotImplementedError("TileLang unsupported index map arithmetic")
        return super()._binary(op, a, b)

    def _compare(self, a, op, b):
        if a.dtype not in INTEGER_DTYPES or a.dtype != b.dtype:
            raise NotImplementedError("TileLang requires matching index types")
        return self._emit(f"{a.name} {op} {b.name}", torch.bool)

    def eq(self, a, b):
        return self._compare(a, "==", b)

    def ge(self, a, b):
        return self._compare(a, ">=", b)

    def lt(self, a, b):
        return self._compare(a, "<", b)

    def and_(self, a, b):
        if a.dtype != torch.bool or b.dtype != torch.bool:
            raise NotImplementedError("TileLang requires boolean index masks")
        return self._emit(f"{a.name} and {b.name}", torch.bool)

    def where(self, condition, a, b):
        if condition.dtype != torch.bool or a.dtype != b.dtype:
            raise NotImplementedError(
                "TileLang index selection requires matching types"
            )
        return self._emit(
            f"T.if_then_else({condition.name}, {a.name}, {b.name})", a.dtype
        )

    def masked(self, mask, body, other):
        # A select after an unconditional load can read outside the allocation.
        # Emit the whole subblock inside a branch, including address calculation.
        if self.in_mask or mask.dtype != torch.bool:
            raise NotImplementedError("TileLang requires one level of read masks")
        outer = self.compute
        self.compute = inner = IndentedBuffer()
        self.in_mask = True
        try:
            value = body()
        finally:
            self.in_mask = False
            self.compute = outer
        fill = self.constant(other, value.dtype)
        result = self._emit(
            f'T.alloc_var("{self.dtypes[value.dtype]}", init={fill.name})', value.dtype
        )
        outer.writeline(f"if {mask.name}:")
        with outer.indent():
            outer.splice(inner)
            outer.writeline(f"{result.name} = {value.name}")
        return result

    def indirect_indexing(self, x, size, check=True, wrap_neg=True):
        # Checked tensor gather uses its own lowering with an out-of-VF trap.
        # Here the upstream operation must explicitly allow unchecked reads.
        if (
            check
            or self.in_mask
            or x.dtype not in INTEGER_DTYPES
            or not isinstance(size, (int, sympy.Integer))
            or not 0 < size < 2**31
        ):
            raise NotImplementedError("TileLang requires unchecked static read indices")
        coord = x.name
        if wrap_neg:
            coord = self._emit(
                f"T.if_then_else({coord} < 0, {coord} + {size}, {coord})", x.dtype
            ).name
        # Even an unchecked index must never produce an out-of-range GM read.
        valid = f"0 <= {coord} and {coord} < {size}"
        zero = f"T.{INTEGER_DTYPES[x.dtype]}(0)"
        bounded = self._emit(
            f'T.Cast("int32", T.if_then_else({valid}, {coord}, {zero}))',
            torch.int32,
        )
        symbol = sympy.Symbol(bounded.name, integer=True, nonnegative=True)
        self.indirect[symbol] = ValueRanges(0, size - 1)
        return symbol

    def load(self, name, index):
        buffer = V.graph.get_buffer(name)
        shape = static_shape(buffer, dtypes=self.dtypes)
        count = math.prod(shape)
        if (
            V.graph.graph_input_storage_offsets.get(name, 0) != 0
            or not 0 < count < 2**31
        ):
            raise NotImplementedError("TileLang requires bounded zero-offset reads")
        ranges = {self.index: ValueRanges(0, self.numel - 1), **self.indirect}
        index = sympy.sympify(index)
        # Only linear combinations of bounded coordinates are encodable here.
        # Bound the absolute sum too, so no intermediate can overflow int32.
        magnitude = 0
        for term, coeff in index.as_coefficients_dict().items():
            if not coeff.is_Integer or not (
                term == 1
                or term in ranges
                or (
                    isinstance(term, (FloorDiv, ModularIndexing))
                    and term.args[0] == self.index
                    and all(v.is_Integer and 0 < v < 2**31 for v in term.args[1:])
                )
            ):
                raise NotImplementedError("TileLang requires affine read coordinates")
            magnitude += abs(coeff) * bound_sympy(term, ranges).upper
        bounds = bound_sympy(index, ranges)
        if magnitude >= 2**31 or (
            not self.in_mask and (bounds.lower < 0 or bounds.upper >= count)
        ):
            raise NotImplementedError("TileLang cannot prove read bounds")
        access = Access("indexed", shape, count, buffer.get_dtype())
        flat = self._buffer(name, access)
        return self._emit(f"{flat}[{PythonPrinter().doprint(index)}]", access.dtype)

    def store(self, name, index, value, mode=None):
        if self.in_mask or self.indirect.keys() & sympy.sympify(index).free_symbols:
            raise NotImplementedError("TileLang requires direct unconditional writes")
        return super().store(name, index, value, mode)
