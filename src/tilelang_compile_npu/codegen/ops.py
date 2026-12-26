"""Translate LoopBody operations; kernel I/O and emission are explicit callbacks."""

from __future__ import annotations

import math
from collections.abc import Callable
from ctypes import c_float
from dataclasses import dataclass

import torch
from torch._inductor.ops_handler import DefaultHandler

from . import integer, simd_math, simd_rounding
from .indexing import FLOAT_DTYPES, INTEGER_DTYPES, SIMD_DTYPES
from .integer import IntegerLiteral, IntegerValue, IntegerVector


@dataclass
class PackedVector:
    """FP16 or BF16 in the even lanes of a 256-byte SIMD register."""

    name: str
    dtype: torch.dtype
    fp32: str | None = None


@dataclass(frozen=True)
class Predicate:
    """A boolean register with one predicate bit per active 32-bit lane."""

    name: str


class TileLangOpsHandler(DefaultHandler):
    """One complete ops handler, owned by a kernel for LoopBody replay."""

    def __init__(
        self,
        *,
        emit: Callable[[str], str],
        load: Callable,
        store: Callable,
        record: Callable | None = None,
        index_expr: Callable | None = None,
        masked: Callable | None = None,
    ):
        self._emit_expr = emit
        self._record = record
        self._load = load
        self._store = store
        # Only the pointwise kernel owns a flat iteration domain and can
        # bound loads in a masked subblock. Other fusion planners must
        # decline such a LoopBody before evaluating it.
        self._index_expr = index_expr
        self._masked = masked

    def _emit(self, op, *args, predicate=False):
        name = self._emit_expr(f"{op}({', '.join(args)})")
        if self._record is not None:
            self._record(name, args, predicate=predicate, op=op)
        return name

    def _default(self, name, args, kwargs):
        raise NotImplementedError(f"TileLang SIMD does not implement ops.{name}")

    def load(self, name, index):
        return self._load(name, index)

    def store(self, name, index, value, mode=None):
        return self._store(name, index, value, mode=mode)

    def masked(self, mask, body, other):
        if self._masked is None:
            raise NotImplementedError(
                "TileLang ops.masked requires a pointwise read plan"
            )
        return self._masked(mask, body, other)

    def index_expr(self, expr, dtype):
        if self._index_expr is None:
            raise NotImplementedError(
                "TileLang ops.index_expr requires a pointwise iteration domain"
            )
        return self._index_expr(expr, dtype)

    def load_vector(
        self, pointer, dtype: torch.dtype, *, fp32_dist=None, broadcast=False
    ):
        """Load a SIMD register from a tile address chosen by the caller."""
        if dtype in INTEGER_DTYPES:
            return integer.load_integer(self._emit, pointer, dtype, broadcast)
        if dtype == torch.bool:
            # One byte per 32-bit lane. Nonzero bytes are true, including a
            # scalar broadcast that fills all four bytes of each lane.
            dist = "BRC_B8" if broadcast else "UNPK4_B8"
            raw = self._emit("T.simd.vld", pointer, f'"{dist}"')
            lanes = self._emit("T.reinterpret", raw, '"uint32x64"')
            return Predicate(
                self._emit(
                    "T.simd.vcmps", lanes, "0", "mask", 'op="ne"', predicate=True
                )
            )
        dist = fp32_dist if dtype == torch.float32 else "UNPK_B16"
        option = (f'"{dist}"',) if dist else ()
        name = self._emit("T.simd.vld", pointer, *option)
        value = name if dtype == torch.float32 else PackedVector(name, dtype)
        if broadcast and dist != "BRC_B32":
            return self._emit("T.simd.vdupv", self.as_fp32(value), "mask")
        return value

    def render_vector_store(
        self, pointer, value: str | PackedVector | Predicate | IntegerVector
    ) -> tuple[str, tuple[str, ...]]:
        """Return the store text and the registers read after any packing."""
        if isinstance(value, IntegerVector):
            return integer.store_integer(self._emit, pointer, value)
        if isinstance(value, Predicate):
            # The zeroing broadcast materializes 0/1. PK4_B32 writes the
            # low byte of each lane, guarded by the original tail mask.
            bits = self._emit("T.simd.vdup", "1", '"uint32"', value.name)
            return f'T.simd.vsts({pointer}, {bits}, mask, "PK4_B32")', (bits,)
        if isinstance(value, PackedVector):
            name = value.name
            return f'T.simd.vsts({pointer}, {name}, mask, "PK_B32")', (name,)
        return f"T.simd.vsts({pointer}, {value}, mask)", (value,)

    def constant(self, value, dtype=torch.float32):
        # Keep literals scalar until the consuming operation selects its dtype.
        if dtype == torch.bool and type(value) is bool:
            return Predicate(
                "mask"
                if value
                else self._emit("T.simd.pnot", "mask", "mask", predicate=True)
            )
        if dtype in INTEGER_DTYPES and type(value) is int:
            info = torch.iinfo(dtype)
            if not info.min <= value <= info.max:
                raise NotImplementedError("TileLang integer constant is out of range")
            return IntegerLiteral(value, dtype)
        elif dtype in FLOAT_DTYPES and type(value) in (int, float):
            return float(value)
        raise NotImplementedError(
            f"TileLang SIMD unsupported constants: {value!r}, {dtype}"
        )

    def as_fp32(self, value) -> str:
        if isinstance(value, str):
            return value
        if isinstance(value, IntegerLiteral):
            value = value.value
        if isinstance(value, IntegerVector):
            return integer.to_float(self._emit, value)
        if isinstance(value, PackedVector):
            if value.fp32 is None:
                value.fp32 = self._emit("T.simd.vcvt", value.name, '"float32"')
            return value.fp32
        if type(value) not in (int, float):
            raise NotImplementedError(f"TileLang SIMD cannot broadcast {value!r}")
        value = c_float(value).value
        literal = repr(value) if math.isfinite(value) else f"float({str(value)!r})"
        return self._emit("T.simd.vdup", literal, '"float32"', "mask")

    def to_storage(
        self, value, dtype: torch.dtype
    ) -> str | PackedVector | Predicate | IntegerVector:
        if dtype == torch.bool:
            return value if isinstance(value, Predicate) else self.ne(value, 0)
        if dtype in INTEGER_DTYPES:
            if isinstance(value, Predicate):
                value = IntegerVector(
                    self._emit("T.simd.vdup", "1", '"int32"', value.name)
                )
            if isinstance(value, IntegerValue) or type(value) is int:
                return integer.as_integer(self._emit, value, dtype)
            return integer.from_float(self._emit, self.as_fp32(value), dtype)
        if dtype == torch.float32:
            return self.as_fp32(value)
        if isinstance(value, PackedVector) and value.dtype == dtype:
            return value
        value = self.as_fp32(value)
        name = self._emit(
            "T.simd.vcvt",
            value,
            f'"{FLOAT_DTYPES[dtype]}"',
            "mask=mask",
            "sat=False",
        )
        return PackedVector(name, dtype)

    def to_dtype(self, x, dtype, src_dtype=None, use_compute_types=True):
        if dtype not in SIMD_DTYPES or (
            src_dtype is not None and src_dtype not in SIMD_DTYPES
        ):
            raise NotImplementedError(
                f"TileLang SIMD does not implement ops.to_dtype from {src_dtype} to {dtype}"
            )
        if src_dtype is not None:
            # An explicit cast observes its input's declared precision, even if
            # the producer was inlined and still resides in an FP32 register.
            x = self.to_storage(x, src_dtype)
        if dtype == torch.bool or dtype in INTEGER_DTYPES:
            return self.to_storage(x, dtype)
        if isinstance(x, Predicate):
            x = self._emit("T.simd.vdup", "1.0", '"float32"', x.name)
        if (
            use_compute_types
            and src_dtype is None
            and dtype != torch.float32
            and not isinstance(x, IntegerValue)
        ):
            # The widening half of Inductor's precision barrier can stay packed
            # until arithmetic needs it. A following store can use it directly.
            return x
        return self.to_storage(x, dtype)

    def _unary(self, intrinsic: str, value, *, precision=None) -> str:
        value = self.as_fp32(value)
        option = () if precision is None else (f"precision={precision!r}",)
        return self._emit(f"T.simd.{intrinsic}", value, "mask", *option)

    def _binary(self, intrinsic: str, left, right):
        if isinstance(left, IntegerValue) or isinstance(right, IntegerValue):
            return integer.binary(self._emit, intrinsic, left, right)
        left = self.as_fp32(left)
        right = self.as_fp32(right)
        return self._emit(f"T.simd.{intrinsic}", left, right, "mask")

    def _commutative_binary(self, intrinsic: str, left, right):
        for vector, scalar in ((left, right), (right, left)):
            if isinstance(vector, (str, PackedVector)) and type(scalar) in (int, float):
                scalar = c_float(scalar).value
                # Keep nonfinite immediates on the existing vector-broadcast path.
                if math.isfinite(scalar):
                    vector = self.as_fp32(vector)
                    return self._emit(
                        f"T.simd.{intrinsic}s", vector, repr(scalar), "mask"
                    )
        return self._binary(intrinsic, left, right)

    def add(self, left, right):
        return self._commutative_binary("vadd", left, right)

    def sub(self, left, right):
        return self._binary("vsub", left, right)

    def mul(self, left, right):
        return self._commutative_binary("vmul", left, right)

    def fma(self, x, y, z):
        """Explicit single-rounding x * y + z. Keep ordinary mul/add separate."""
        if any(isinstance(arg, IntegerValue) for arg in (x, y, z)):
            raise NotImplementedError(
                "TileLang SIMD fma requires floating-point inputs"
            )
        args = (self.as_fp32(x), self.as_fp32(y), self.as_fp32(z))
        # The logical expression stays pure for CSE. Destination selection
        # needs all consumers of this SIMD scope.
        return self._emit("fma", *args, "mask")

    def square(self, value):
        return self.mul(value, value)

    def truediv(self, left, right):
        return self._emit(
            "T.simd.vdiv", self.as_fp32(left), self.as_fp32(right), "mask"
        )

    def floordiv(self, left, right):
        return integer.divide(self._emit, left, right, floor=True)

    def truncdiv(self, left, right):
        return integer.divide(self._emit, left, right, floor=False)

    def floor(self, value):
        return simd_rounding.rounded(self, value, "ROUND_F")

    def ceil(self, value):
        return simd_rounding.rounded(self, value, "ROUND_C")

    def round(self, value):
        return simd_rounding.rounded(self, value, "ROUND_R")

    def trunc(self, value):
        return simd_rounding.rounded(self, value, "ROUND_Z")

    def sign(self, value):
        positive, negative = self.gt(value, 0), self.lt(value, 0)
        dtype = value.dtype if isinstance(value, IntegerValue) else torch.float32
        return self.sub(self.to_dtype(positive, dtype), self.to_dtype(negative, dtype))

    def fmod(self, left, right):
        if isinstance(left, IntegerValue) or isinstance(right, IntegerValue):
            raise NotImplementedError(
                "TileLang SIMD fmod requires floating-point inputs"
            )
        return simd_rounding.fmod(self, left, right)

    def remainder(self, left, right):
        r = self.fmod(left, right)
        opposite = self.logical_xor(self.lt(r, 0.0), self.lt(right, 0.0))
        adjust = self.logical_and(self.ne(r, 0.0), opposite)
        return self.where(adjust, self.add(r, right), r)

    def reciprocal(self, value):
        return self.truediv(1.0, value)

    def neg(self, value):
        if isinstance(value, IntegerValue):
            return self.sub(0, value)
        return self._unary("vneg", value)

    def exp(self, value):
        # NPU eager Exp flushes subnormal results to zero.
        return self._unary("vexp", value, precision="ftz_true")

    def log(self, value):
        # NPU eager log flushes positive FP32 subnormals to zero.
        return self._unary("vln", value, precision="ftz_true")

    def expm1(self, value):
        return simd_math.expm1(self, value)

    def log1p(self, value):
        return simd_math.log1p(self, value)

    def tanh(self, value):
        return simd_math.tanh(self, value)

    def erf(self, value):
        return simd_math.erf(self, value)

    def sigmoid(self, value):
        return self.reciprocal(self.add(self.exp(self.sub(0.0, value)), 1.0))

    def sqrt(self, value):
        # CANN Sqrt0ULP selects the corrected path only for FP32 inputs.
        precision = "ftz_true" if isinstance(value, PackedVector) else "ftz_false"
        return self._unary("vsqrt", value, precision=precision)

    def rsqrt(self, value):
        # NPU rsqrt uses the hardware square root (including flush-to-zero)
        # followed by correctly rounded division. Standalone sqrt differs.
        root = self._unary("vsqrt", value, precision="ftz_true")
        one = self.as_fp32(1.0)
        return self._emit("T.simd.vdiv", one, root, "mask", 'precision="exact"')

    def abs(self, value):
        if isinstance(value, IntegerValue):
            return self.where(self.lt(value, 0), self.neg(value), value)
        return self._unary("vabs", value)

    def relu(self, value):
        if isinstance(value, IntegerValue):
            return self._binary("vmax", value, 0)
        return self._unary("vrelu", value)

    def maximum(self, left, right):
        # Native ReLU lowering is maximum(x, +0), including int32 literal 0.
        for value, other in ((right, left), (left, right)):
            if isinstance(value, IntegerLiteral):
                value = value.value
            if (
                type(value) in (int, float)
                and value == 0
                and math.copysign(1.0, value) > 0
            ):
                return self.relu(other)
        return self._binary("vmax", left, right)

    def minimum(self, left, right):
        return self._binary("vmin", left, right)

    def _compare(self, op, left, right):
        if isinstance(left, IntegerValue) or isinstance(right, IntegerValue):
            return Predicate(integer.compare(self._emit, op, left, right))
        if isinstance(left, Predicate):
            left = self.to_dtype(left, torch.float32)
        if isinstance(right, Predicate):
            right = self.to_dtype(right, torch.float32)
        a, b = self.as_fp32(left), self.as_fp32(right)
        return Predicate(
            self._emit("T.simd.vcmp", a, b, "mask", f'op="{op}"', predicate=True)
        )

    def eq(self, left, right):
        return self._compare("eq", left, right)

    def ne(self, left, right):
        return self._compare("ne", left, right)

    def gt(self, left, right):
        return self._compare("gt", left, right)

    def ge(self, left, right):
        return self._compare("ge", left, right)

    def lt(self, left, right):
        return self._compare("lt", left, right)

    def le(self, left, right):
        return self._compare("le", left, right)

    def isnan(self, value):
        return self.ne(value, value)

    def isinf(self, value):
        return self.eq(self.abs(value), math.inf)

    def where(self, condition, left, right):
        if not isinstance(condition, Predicate):
            raise NotImplementedError("TileLang ops.where requires a boolean condition")
        if isinstance(left, IntegerValue) or isinstance(right, IntegerValue):
            return integer.binary(self._emit, "vsel", left, right, condition.name)
        if isinstance(left, Predicate) and isinstance(right, Predicate):
            return Predicate(
                self._emit(
                    "T.simd.psel", left.name, right.name, condition.name, predicate=True
                )
            )
        a, b = self.as_fp32(left), self.as_fp32(right)
        return self._emit("T.simd.vsel", a, b, condition.name)

    def _logical(self, op, *values):
        if not all(isinstance(x, Predicate) for x in values):
            raise NotImplementedError(
                "TileLang logical operators require boolean operands"
            )
        return Predicate(
            self._emit(
                f"T.simd.{op}", *(x.name for x in values), "mask", predicate=True
            )
        )

    def logical_and(self, left, right):
        return self._logical("pand", left, right)

    def logical_or(self, left, right):
        return self._logical("por", left, right)

    def logical_xor(self, left, right):
        return self._logical("pxor", left, right)

    def logical_not(self, value):
        return self._logical("pnot", value)

    and_ = logical_and
    or_ = logical_or

    def bitwise_left_shift(self, left, right):
        return integer.shift(self._emit, "vshl", left, right)

    def bitwise_right_shift(self, left, right):
        return integer.shift(self._emit, "vshr", left, right)

    # PyTorch overloads &, |, ^ and ~ for integers and bool. Integers
    # operate on every bit of a data register. Boolean values already live
    # in predicate registers, one bit per lane. _logical rejects other types.
    def bitwise_and(self, left, right):
        if isinstance(left, IntegerValue) or isinstance(right, IntegerValue):
            return self._binary("vand", left, right)
        return self.logical_and(left, right)

    def bitwise_or(self, left, right):
        if isinstance(left, IntegerValue) or isinstance(right, IntegerValue):
            return self._binary("vor", left, right)
        return self.logical_or(left, right)

    def bitwise_xor(self, left, right):
        if isinstance(left, IntegerValue) or isinstance(right, IntegerValue):
            return self._binary("vxor", left, right)
        return self.logical_xor(left, right)

    def bitwise_not(self, value):
        if isinstance(value, IntegerLiteral):
            return IntegerLiteral(~value.value, value.dtype)
        if isinstance(value, IntegerVector):
            low = self._emit("T.simd.vnot", value.low, "mask")
            high = (
                self._emit("T.simd.vnot", value.high, "mask")
                if value.high is not None
                else None
            )
            return IntegerVector(low, high)
        return self.logical_not(value)
