"""Stage only runtime-addressed loads in SIMT, leaving their users in SIMD."""

from dataclasses import dataclass
from math import prod

import sympy
import torch
from torch._inductor.ops_handler import WrapperHandler
from torch._inductor.virtualized import V
from torch.utils._sympy.functions import FloorDiv, ModularIndexing
from torch.utils._sympy.printers import PythonPrinter
from torch.utils._sympy.value_ranges import ValueRanges, bound_sympy

from .indexing import FLOAT_DTYPES, INTEGER_DTYPES, Access, plan_access, static_shape
from .integer import IntegerValue


@dataclass(frozen=True)
class _Coordinate:
    expr: str
    dtype: torch.dtype


@dataclass(frozen=True)
class _Index:
    expr: str
    size: int
    check: bool
    wrap_neg: bool


@dataclass(frozen=True, kw_only=True)
class IndirectAccess(Access):
    address: str
    indices: tuple[tuple[str, _Index], ...]
    active: str | None = None

    @property
    def checked(self):
        return any(idx.check for _, idx in self.indices)

    def render(self, loads, flat, tile, tile_size):
        """Stage a tile in UB, guarding every GM read before narrowing indices."""
        invalid = f"{tile}_invalid"
        if self.checked:
            loads.writeline(f"{invalid}[0] = 0")
        loads.writeline(f"with T.SimtVF(threads={tile_size}):")
        with loads.indent():
            loads.writeline(f"for local in T.Parallel({tile_size}):")
            with loads.indent():
                loads.writeline(
                    f'{tile}[local] = T.Cast("{FLOAT_DTYPES[self.dtype]}", 0.0)'
                )
                guard = "local < valid"
                if self.active is not None:
                    guard += f" and {self.active}[local] != 0"
                loads.writeline(f"if {guard}:")
                with loads.indent():
                    loads.writeline("lane = base + local")
                    checks, checked, coords = [], [], []
                    for name, idx in self.indices:
                        raw = f"raw_{name}"
                        loads.writeline(f"{raw} = {idx.expr}")
                        if idx.wrap_neg:
                            loads.writeline(
                                f"{raw}_adj = T.if_then_else({raw} < 0, {raw} + {idx.size}, {raw})"
                            )
                            raw += "_adj"
                        coords.append((name, raw))
                        checks.append(f"0 <= {raw} and {raw} < {idx.size}")
                        if idx.check:
                            checked.append(checks[-1])
                    loads.writeline(f"if {' and '.join(checks)}:")
                    with loads.indent():
                        for name, raw in coords:
                            loads.writeline(f'{name} = T.Cast("int32", {raw})')
                        loads.writeline(f"{tile}[local] = {flat}[{self.address}]")
                    # Traps are only legal outside a SIMT VF in PTO. Invalid
                    # lanes report through one per-tile flag, avoiding a second
                    # serial scan of the index tensor.
                    if checked:
                        loads.writeline(
                            "else:"
                            if checked == checks
                            else f"elif not ({' and '.join(checked)}):"
                        )
                        with loads.indent():
                            loads.writeline(f"T.atomic_max({invalid}[0], 1)")
        if self.checked:
            loads.writeline(f"T.device_assert({invalid}[0] == 0, no_stack_info=True)")


def _address(expr, lane, numel, count, indices):
    """Prove that a flattened read stays in its input and fits int32."""
    expr = sympy.sympify(expr)
    ranges = {lane: ValueRanges(0, numel - 1)}
    ranges.update(
        {symbol: ValueRanges(0, idx.size - 1) for symbol, idx in indices.items()}
    )
    magnitude = 0
    for term, coeff in expr.as_coefficients_dict().items():
        if not coeff.is_Integer or not (
            term == 1
            or term in ranges
            or (
                isinstance(term, (FloorDiv, ModularIndexing))
                and term.args[0] == lane
                and all(v.is_Integer and 0 < v < 2**31 for v in term.args[1:])
            )
        ):
            raise NotImplementedError("TileLang requires affine read coordinates")
        magnitude += abs(coeff) * bound_sympy(term, ranges).upper
    bounds = bound_sympy(expr, ranges)
    if magnitude >= 2**31 or bounds.lower < 0 or bounds.upper >= count:
        raise NotImplementedError("TileLang cannot prove indirect read bounds")
    return PythonPrinter().doprint(
        expr.subs(lane, sympy.Symbol("lane", integer=True, nonnegative=True))
    )


def _is_index_input(node):
    """Keep values used by the pointwise expression on the SIMD path."""
    return bool(node.users) and all(
        (user.op == "call_module" and user.target.startswith("set_indirect"))
        or (
            user.op == "call_method"
            and user.target in ("mul", "to_dtype")
            and _is_index_input(user)
        )
        for user in node.users
    )


class IndirectReads(WrapperHandler):
    """Read raw indices directly and stage computed SIMD coordinates in UB."""

    def __init__(self, kernel):
        super().__init__(kernel.ops)
        self.kernel = kernel
        self.indices = {}
        self.symbols = {}
        self.pending_checks = set()

    def index_expr(self, expr, dtype):
        if dtype != torch.float32 or not _is_index_input(V.interpreter.current_node):
            return self._inner.index_expr(expr, dtype)
        k = self.kernel
        expr = _address(expr, k.index, k.numel, 2**31, {})
        return _Coordinate(f'T.Cast("float32", {expr})', dtype)

    def mul(self, a, b):
        if isinstance(a, _Coordinate) and type(b) is float:
            return _Coordinate(f"({a.expr} * {b!r})", a.dtype)
        return self._inner.mul(a, b)

    def to_dtype(self, x, dtype, src_dtype=None, use_compute_types=True):
        if isinstance(x, _Coordinate) and dtype in INTEGER_DTYPES:
            return _Coordinate(f'T.Cast("{INTEGER_DTYPES[dtype]}", {x.expr})', dtype)
        return self._inner.to_dtype(x, dtype, src_dtype, use_compute_types)

    def indirect_indexing(self, x, size, check=True, wrap_neg=True):
        if isinstance(x, IntegerValue):
            tile = self.kernel.stage(x, x.dtype)
            x = _Coordinate(f"{tile}[local]", x.dtype)
        if (
            not isinstance(x, _Coordinate)
            or x.dtype not in INTEGER_DTYPES
            or not isinstance(size, (int, sympy.Integer))
            or not 0 < size < 2**31
        ):
            raise NotImplementedError(
                "TileLang requires bounded integer read coordinates"
            )
        idx = _Index(x.expr, int(size), check, wrap_neg)
        if idx not in self.symbols:
            symbol = sympy.Symbol(
                f"coord{len(self.indices)}", integer=True, nonnegative=True
            )
            self.symbols[idx] = symbol
            self.indices[symbol] = idx
        symbol = self.symbols[idx]
        if check and size == 1:
            # Inductor folds a singleton axis to address zero. The checked
            # gather still has to reject indices other than zero.
            self.pending_checks.add(symbol)
        return symbol

    def load(self, name, index):
        k = self.kernel
        index = sympy.sympify(index)
        symbols = index.free_symbols | self.pending_checks
        coords = {s: i for s, i in self.indices.items() if s in symbols}
        if not coords:
            # One index buffer can also occur in an unrelated SIMD expression.
            # Only a direct, unmasked index can be read at GM[lane]. Arithmetic
            # and shifted or masked reads need the ordinary SIMD load plan.
            users = V.interpreter.current_node.users
            if (
                k.read_mask is not None
                or name in k.values
                or not all(
                    user.op == "call_module" and user.target.startswith("set_indirect")
                    for user in users
                )
            ):
                return self._inner.load(name, index)
            access = plan_access(
                V.graph, name, index, k.index, k.output_shape, dtypes=INTEGER_DTYPES
            )
            if access.kind not in ("dense", "scalar"):
                raise NotImplementedError(
                    "TileLang indirect indices must be dense inputs"
                )
            flat = k._buffer(name, access)
            return _Coordinate(
                f"{flat}[{'0' if access.kind == 'scalar' else 'lane'}]", access.dtype
            )
        self.pending_checks.clear()
        buffer = V.graph.get_buffer(name)
        shape = static_shape(buffer, dtypes=FLOAT_DTYPES)
        if (
            name in k.values
            or V.graph.graph_input_storage_offsets.get(name, 0) != 0
            or not 0 < max(prod(shape), k.numel) < 2**31
        ):
            raise NotImplementedError(
                "TileLang requires bounded, zero-offset indirect inputs"
            )
        access = IndirectAccess(
            "indirect",
            shape,
            prod(shape),
            buffer.get_dtype(),
            address=_address(index, k.index, k.numel, prod(shape), coords),
            indices=tuple((str(s), i) for s, i in coords.items()),
            active=k.stage(k.read_mask, torch.bool)
            if k.read_mask is not None
            else None,
        )
        key = name, access
        if key not in k.loaded:
            flat = k._buffer(name, access)
            tile = f"{flat}_indirect{len(k.loaded)}_ub"
            reg = self._inner.load_vector(f"{tile}[offset]", access.dtype)
            k.loaded[key] = tile, reg
        return k.loaded[key][1]
