"""Integer register operations for the shared 64-lane SIMD ops handler."""

from dataclasses import dataclass

import sympy
import torch
from torch._inductor import config
from torch.utils._sympy.functions import FloorDiv, ModularIndexing
from torch.utils._sympy.printers import PythonPrinter
from torch.utils._sympy.value_ranges import ValueRanges, bound_sympy

from .indexing import COLUMN, INTEGER_DTYPES, ROW


@dataclass(frozen=True)
class IntegerVector:
    """64 signed values. Int64 stores its low and high words in separate registers."""

    low: str
    high: str | None = None

    @property
    def dtype(self):
        return torch.int64 if self.high is not None else torch.int32


@dataclass(frozen=True)
class IntegerLiteral:
    """Keep a literal's type even if neither operand is a register yet."""

    value: int
    dtype: torch.dtype


IntegerValue = IntegerLiteral | IntegerVector


def _pair(emit, op, *args):
    pair = emit(f"T.simd.{op}", *args)
    return tuple(emit("T.simd.pair_get", pair, str(i)) for i in range(2))


def _words(pointer):
    tile, offset = pointer.removesuffix("]").split("[")
    return f"{tile}_words", f"2 * ({offset})"


def load_integer(emit, pointer, dtype, broadcast):
    if dtype == torch.int32:
        dist = ('"BRC_B32"',) if broadcast else ()
        return IntegerVector(emit("T.simd.vld", pointer, *dist))
    tile, offset = _words(pointer)
    if broadcast:
        return IntegerVector(
            emit("T.simd.vld", f"{tile}[{offset}]", '"BRC_B32"'),
            emit("T.simd.vld", f"{tile}[{offset} + 1]", '"BRC_B32"'),
        )
    return IntegerVector(*_pair(emit, "vld2", f"{tile}[{offset}]", '"DINTLV_B32"'))


def store_integer(emit, pointer, value, *, use=str):
    if value.high is None:
        return f"T.simd.vsts({pointer}, {use(value.low)}, mask)"
    tile, offset = _words(pointer)
    # PTO has no vst2 lowering. Each UB tile holds a whole number of
    # 64-element vectors. Only valid elements are copied back to GM.
    a, b = _pair(emit, "vintlv", value.low, value.high)
    return f"T.simd.vsts({tile}[{offset}], {use(a)})\nT.simd.vsts({tile}[{offset} + 64], {use(b)})"


def _word(emit, value):
    signed = (int(value) + 2**31) % 2**32 - 2**31
    return emit("T.simd.vdup", str(signed), '"int32"', "mask")


def as_integer(emit, value, dtype):
    if isinstance(value, IntegerLiteral):
        value = value.value
    if type(value) is int:
        return IntegerVector(
            _word(emit, value),
            _word(emit, value >> 32) if dtype == torch.int64 else None,
        )
    if not isinstance(value, IntegerVector):
        raise NotImplementedError("TileLang expected integer vector operands")
    if value.dtype == dtype:
        return value
    if dtype == torch.int32:
        return IntegerVector(value.low)
    # Arithmetic right shift sign-extends each 32-bit lane.
    return IntegerVector(value.low, emit("T.simd.vshrs", value.low, "31", "mask"))


def from_float(emit, value, dtype):
    if dtype == torch.int32:
        return IntegerVector(emit("T.simd.vcvt", value, '"int32"', 'round="ROUND_Z"'))
    # The A5 tcvt template loads 32 floats with UNPK_B32. Here the input
    # may already be a fused register. Duplicate each lane so the default
    # EVEN conversion reads two contiguous halves in order, with saturation.
    words = []
    for half in _pair(emit, "vintlv", value, value):
        wide = emit("T.simd.vcvt", half, '"int64"', 'round="ROUND_Z"')
        words.append(emit("T.reinterpret", wide, '"int32x64"'))
    return IntegerVector(*_pair(emit, "vdintlv", *words))


def to_float(emit, value):
    if value.high is None:
        return emit("T.simd.vcvt", value.low, '"float32"')
    if config.tilelang_options.get("target", "ascend") == "ascend":
        # A5 vcvt writes 32 results to even lanes. Combine two halves to
        # restore the 64-lane pointwise order before applying the tail mask.
        halves = []
        for words in _pair(emit, "vintlv", value.low, value.high):
            wide = emit("T.reinterpret", words, '"int64x32"')
            halves.append(emit("T.simd.vcvt", wide, '"float32"'))
        pair = emit("T.simd.vdintlv", *halves)
        return emit("T.simd.pair_get", pair, "0")
    return _pto_int64_to_float(emit, value)


def _pto_int64_to_float(emit, value):
    # TileLang 0.1.16 emits an invalid b64 mask for PTO vcvt(s64, f32).
    # Normalize each signed 64-bit value to a signed 32-bit significand.
    # Preserve a sticky low bit so vcvt rounds ties correctly, then restore
    # the power-of-two scale.
    low, high = value.low, value.high

    def vec(op, *args):
        return emit(f"T.simd.{op}", *args, "mask")

    def bits(reg, dtype="int32"):
        return emit("T.reinterpret", reg, f'"{dtype}x64"')

    # high ^ sign(low) is zero exactly when the value fits int32.
    # Otherwise shift by floor(log2(abs(upper))) + 2 to retain 30-31 bits.
    # ROUND_Z prevents values just below a power of two crossing it.
    upper = vec("vxor", high, vec("vshrs", low, "31"))
    as_float = emit("T.simd.vcvt", upper, '"float32"', 'round="ROUND_Z"')
    exponent = vec("vshrs", bits(vec("vabs", as_float)), "23")
    right = vec("vmins", vec("vmaxs", vec("vadds", exponent, "-125"), "0"), "32")
    left = vec("vsub", _word(emit, 32), right)
    # A5 logical shifts by 32 return zero, including at the endpoints.
    lo = bits(vec("vshr", bits(low, "uint32"), right))
    retained = vec("vor", vec("vshl", high, left), lo)
    discarded = vec("vshl", low, left)
    sticky = emit("T.simd.vcmps", discarded, "0", "mask", 'op="ne"', predicate=True)
    rounded = vec("vor", retained, emit("T.simd.vdup", "1", '"int32"', sticky))
    scale = bits(vec("vshls", vec("vadds", right, "127"), "23"), "float32")
    return vec("vmul", emit("T.simd.vcvt", rounded, '"float32"'), scale)


def _operands(emit, left, right):
    dtype = left.dtype if isinstance(left, IntegerValue) else right.dtype
    if isinstance(left, IntegerValue) and isinstance(right, IntegerValue):
        if left.dtype != right.dtype:
            raise NotImplementedError("TileLang requires an explicit integer promotion")
    return as_integer(emit, left, dtype), as_integer(emit, right, dtype)


def binary(emit, op, left, right, mask="mask"):
    a, b = _operands(emit, left, right)
    if a.high is None:
        return IntegerVector(emit("T.simd." + op, a.low, b.low, mask))
    if op in ("vmin", "vmax"):
        mask = compare(emit, "lt" if op == "vmin" else "gt", a, b)
        op = "vsel"
    if op in ("vadd", "vsub"):
        carry, low = _pair(emit, op + "c", a.low, b.low, mask)
        _, high = _pair(emit, op + "cs", a.high, b.high, carry, mask)
        return IntegerVector(low, high)
    if op == "vmul":
        # Expand modulo 2**64. The high*high term vanishes and the
        # widening low*low product must interpret both words as unsigned.
        x = emit("T.reinterpret", a.low, '"uint32x64"')
        y = emit("T.reinterpret", b.low, '"uint32x64"')
        lo, hi = _pair(emit, "vmull", x, y, mask)
        low = emit("T.reinterpret", lo, '"int32x64"')
        high = emit("T.reinterpret", hi, '"int32x64"')
        for x, y in ((a.low, b.high), (a.high, b.low)):
            high = emit("T.simd.vadd", high, emit("T.simd.vmul", x, y, mask), mask)
        return IntegerVector(low, high)
    if op not in ("vand", "vor", "vxor", "vsel"):
        raise NotImplementedError(f"TileLang unsupported integer operation {op}")
    return IntegerVector(
        emit("T.simd." + op, a.low, b.low, mask),
        emit("T.simd." + op, a.high, b.high, mask),
    )


def shift(emit, op, value, amount):
    """Match the NPU count rules before applying signed SIMD word shifts."""

    def vec(name, *args):
        return emit(f"T.simd.{name}", *args, "mask")

    def word(name, reg, count):
        if isinstance(count, int):
            return vec(name + "s", reg, str(count))
        return vec(name, reg, count)

    if isinstance(amount, IntegerLiteral) and amount.value < 2**31:
        # An eager Python shift count is int64, even with an int32 input.
        x = as_integer(emit, value, amount.dtype)
        n = amount.value & 63 if op == "vshl" else max(0, amount.value)
        if n == 0:
            return x
        if x.high is None:
            if op == "vshl" and n >= 32:
                return IntegerVector(_word(emit, 0))
            return IntegerVector(word(op, x.low, min(n, 31)))
        if n >= 32:
            if op == "vshl":
                return IntegerVector(_word(emit, 0), word(op, x.low, n - 32))
            return IntegerVector(
                word(op, x.high, min(n - 32, 31)), word(op, x.high, 31)
            )
        cross = 32 - n
    else:
        x, y = _operands(emit, value, amount)
        if op == "vshl":
            n = vec("vand", y.low, _word(emit, 31 if x.high is None else 63))
        elif x.high is None:
            n = vec("vmaxs", y.low, "0")
        else:
            # CANN tests the full sign, then uses the low 32 bits as a signed count.
            neg = emit("T.simd.vcmps", y.high, "0", "mask", 'op="lt"', predicate=True)
            n = emit("T.simd.vsel", _word(emit, 0), y.low, neg)
        if x.high is None:
            return IntegerVector(vec(op, x.low, n))
        cross = vec("vsub", _word(emit, 32), n)

    # As in CANN ShiftL/ShiftR, a negative SIMD count reverses direction.
    # This moves bits across the word boundary even when n >= 32.
    unsigned = emit("T.reinterpret", x.low, '"uint32x64"')

    def logical_right(count):
        return emit("T.reinterpret", word("vshr", unsigned, count), '"int32x64"')

    high = word(op, x.high, n)
    if op == "vshl":
        low = word(op, x.low, n)
        high = vec("vor", high, logical_right(cross))
    else:
        low = vec("vor", logical_right(n), word("vshl", x.high, cross))
        if not isinstance(n, int):
            high = vec("vor", high, logical_right(vec("vadds", n, "32")))
    return IntegerVector(low, high)


def divide(emit, left, right, *, floor):
    if not isinstance(left, IntegerValue) and not isinstance(right, IntegerValue):
        name = "floordiv" if floor else "truncdiv"
        raise NotImplementedError(f"TileLang SIMD requires integers for ops.{name}")

    scalar = right.value if isinstance(right, IntegerLiteral) else None
    if scalar == 0 or (floor and scalar is None):
        raise NotImplementedError(
            "TileLang requires native division for a possible zero divisor"
        )
    if scalar is not None and scalar > 0 and scalar.bit_count() == 1:
        # Arithmetic shift rounds down. Bias negatives before shifting to truncate.
        if scalar == 1:
            return left
        if not floor:
            neg = compare(emit, "lt", left, 0)
            bias = binary(emit, "vsel", IntegerLiteral(scalar - 1, right.dtype), 0, neg)
            left = binary(emit, "vadd", left, bias)
        return shift(
            emit,
            "vshr",
            left,
            IntegerLiteral(scalar.bit_length() - 1, right.dtype),
        )

    a, b = _operands(emit, left, right)
    if a.high is not None:
        raise NotImplementedError(
            "TileLang SIMD requires a power of two for int64 division"
        )
    quotient = emit("T.simd.vdiv", a.low, b.low, "mask")
    if floor:
        # For unlike signs, subtract one iff division left a remainder.
        product = emit("T.simd.vmul", quotient, b.low, "mask")
        sign = 'op="lt"' if scalar > 0 else 'op="gt"'
        neg = emit("T.simd.vcmps", a.low, "0", "mask", sign, predicate=True)
        adjust = emit("T.simd.vcmp", product, a.low, neg, 'op="ne"', predicate=True)
        one = emit("T.simd.vdup", "1", '"int32"', adjust)
        quotient = emit("T.simd.vsub", quotient, one, "mask")
    elif scalar is None:
        # ascend and pto vdiv disagree on zero. NPU TruncateDiv returns -1.
        zero = emit("T.simd.vcmps", b.low, "0", "mask", 'op="eq"', predicate=True)
        quotient = emit("T.simd.vsel", _word(emit, -1), quotient, zero)
    return IntegerVector(quotient)


def compare(emit, op, left, right):
    a, b = _operands(emit, left, right)

    def cmp(x, y, kind):
        return emit("T.simd.vcmp", x, y, "mask", f'op="{kind}"', predicate=True)

    if a.high is None:
        return cmp(a.low, b.low, op)
    equal = cmp(a.high, b.high, "eq")
    if op in ("eq", "ne"):
        low = cmp(a.low, b.low, "eq")
        both = emit("T.simd.pand", equal, low, "mask", predicate=True)
        return both if op == "eq" else emit("T.simd.pnot", both, "mask", predicate=True)
    # Signed high words decide the order unless they are equal.
    hi = cmp(a.high, b.high, op)
    low = cmp(
        emit("T.reinterpret", a.low, '"uint32x64"'),
        emit("T.reinterpret", b.low, '"uint32x64"'),
        op,
    )
    return emit("T.simd.psel", low, hi, equal, predicate=True)


def _row_scalar(expr, rows):
    ranges = {ROW: ValueRanges(0, rows - 1)}
    for term in sympy.preorder_traversal(expr):
        if term == ROW or term.is_Integer:
            continue
        if not isinstance(term, (sympy.Add, sympy.Mul, FloorDiv, ModularIndexing)):
            raise NotImplementedError("TileLang requires affine axis indices")
        if isinstance(term, (FloorDiv, ModularIndexing)) and not all(
            n.is_Integer and 0 < n < 2**31 for n in term.args[1:]
        ):
            raise NotImplementedError("TileLang requires static row divisors")
        bounds = bound_sympy(term, ranges)
        if bounds.lower < -(2**31) or bounds.upper >= 2**31:
            raise NotImplementedError("TileLang row index out of range")
    return PythonPrinter().doprint(expr), bound_sympy(expr, ranges)


def index_vector(ops, expr, dtype, index, numel, *, width=None):
    """Emit one vector of affine coordinates after the kernel chooses a row width."""
    if dtype not in (*INTEGER_DTYPES, torch.float32):
        raise NotImplementedError("TileLang unsupported vector index dtype")
    expr = sympy.sympify(expr)
    target = torch.int32 if dtype == torch.float32 else dtype
    if expr.is_Integer:
        val = as_integer(ops._emit, ops.constant(int(expr), target), target)
    else:
        origin, body = expr.as_coeff_Add()
        step, coord = body.as_coeff_Mul()
        if not origin.is_Integer or not step.is_Integer:
            raise NotImplementedError("TileLang requires integral affine axis indices")
        if coord == index or (coord == COLUMN and width):
            start, extent = ("base", numel) if coord == index else ("column", width)
            bounds = ValueRanges(0, extent - 1)
            reg = ops._emit("T.simd.vci", f"{start} + offset", '"int32"')
        elif coord.free_symbols == {ROW} and width:
            scalar, bounds = _row_scalar(coord, numel // width)
            reg = ops._emit("T.simd.vdup", scalar, '"int32"', "mask")
        else:
            raise NotImplementedError("TileLang requires affine axis indices")
        for endpoint in (bounds.lower, bounds.upper):
            ops.constant(int(origin + step * endpoint), target)
        val = as_integer(ops._emit, IntegerVector(reg), target)
        if step != 1:
            val = ops.mul(val, ops.constant(int(step), target))
        if origin:
            val = ops.add(val, ops.constant(int(origin), target))
    return ops.as_fp32(val) if dtype == torch.float32 else val
