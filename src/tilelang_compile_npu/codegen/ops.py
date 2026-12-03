"""Translate LoopBody operations; kernel I/O and emission are explicit callbacks."""

from __future__ import annotations

import math
from collections.abc import Callable
from ctypes import c_float
from dataclasses import dataclass

import torch
from torch._inductor.ops_handler import DefaultHandler

from .indexing import FLOAT_DTYPES


@dataclass
class PackedVector:
    """FP16 or BF16 in the even lanes of a 256-byte SIMD register."""

    name: str
    dtype: torch.dtype
    fp32: str | None = None


class TileLangOpsHandler(DefaultHandler):
    """One complete ops handler, owned by a kernel for LoopBody replay."""

    def __init__(self, *, emit: Callable[[str], str], load: Callable, store: Callable):
        self._emit = emit
        self._load = load
        self._store = store

    def _default(self, name, args, kwargs):
        raise NotImplementedError(f"TileLang SIMD does not implement ops.{name}")

    def load(self, name, index):
        return self._load(name, index)

    def store(self, name, index, value, mode=None):
        return self._store(name, index, value, mode=mode)

    def constant(self, value, dtype=torch.float32):
        # OpOverrides.relu uses constant(0, torch.int32). This permits that
        # scalar literal, not integer vector arithmetic or integer buffers.
        if dtype == torch.int32 and type(value) is int:
            if -(2**31) <= value < 2**31:
                return value
        elif dtype in FLOAT_DTYPES and type(value) in (int, float):
            return float(value)
        raise NotImplementedError(
            f"TileLang SIMD unsupported constants: {value!r}, {dtype}"
        )

    def as_fp32(self, value) -> str:
        if isinstance(value, str):
            return value
        if isinstance(value, PackedVector):
            if value.fp32 is None:
                value.fp32 = self._emit(f'T.simd.vcvt({value.name}, "float32")')
            return value.fp32
        if type(value) not in (int, float):
            raise NotImplementedError(f"TileLang SIMD cannot broadcast {value!r}")
        value = c_float(value).value
        literal = repr(value) if math.isfinite(value) else f"float({str(value)!r})"
        return self._emit(f'T.simd.vdup({literal}, "float32", mask)')

    def to_storage(self, value, dtype: torch.dtype) -> str | PackedVector:
        if dtype == torch.float32:
            return self.as_fp32(value)
        if isinstance(value, PackedVector) and value.dtype == dtype:
            return value
        value = self.as_fp32(value)
        name = self._emit(
            f'T.simd.vcvt({value}, "{FLOAT_DTYPES[dtype]}", mask=mask, sat=False)'
        )
        return PackedVector(name, dtype)

    def to_dtype(self, x, dtype, src_dtype=None, use_compute_types=True):
        if dtype not in FLOAT_DTYPES or (
            src_dtype is not None and src_dtype not in FLOAT_DTYPES
        ):
            raise NotImplementedError(
                f"TileLang SIMD does not implement ops.to_dtype from {src_dtype} to {dtype}"
            )
        if src_dtype is not None:
            # An explicit cast observes its input's declared precision, even if
            # the producer was inlined and still resides in an FP32 register.
            x = self.to_storage(x, src_dtype)
        if use_compute_types and src_dtype is None and dtype != torch.float32:
            # The widening half of Inductor's precision barrier can stay packed
            # until arithmetic needs it. A following store can use it directly.
            return x
        return self.to_storage(x, dtype)

    def _unary(self, intrinsic: str, value, *, precision=None) -> str:
        value = self.as_fp32(value)
        option = "" if precision is None else f", precision={precision!r}"
        return self._emit(f"T.simd.{intrinsic}({value}, mask{option})")

    def _binary(self, intrinsic: str, left, right) -> str:
        left = self.as_fp32(left)
        right = self.as_fp32(right)
        return self._emit(f"T.simd.{intrinsic}({left}, {right}, mask)")

    def add(self, left, right):
        return self._binary("vadd", left, right)

    def sub(self, left, right):
        return self._binary("vsub", left, right)

    def mul(self, left, right):
        return self._binary("vmul", left, right)

    def truediv(self, left, right):
        return self._binary("vdiv", left, right)

    def reciprocal(self, value):
        return self.truediv(1.0, value)

    def exp(self, value):
        return self._unary("vexp", value, precision="ftz_false")

    def rsqrt(self, value):
        return self.reciprocal(self._unary("vsqrt", value, precision="ftz_false"))

    def relu(self, value):
        return self._unary("vrelu", value)

    def maximum(self, left, right):
        # Native ReLU lowering is maximum(x, +0), including int32 literal 0.
        for value, other in ((right, left), (left, right)):
            if (
                type(value) in (int, float)
                and value == 0
                and math.copysign(1.0, value) > 0
            ):
                return self.relu(other)
        left = self.as_fp32(left)
        right = self.as_fp32(right)
        # Ordered comparison selects a NaN on the right. A self-comparison
        # also preserves a NaN on the left.
        greater = self._emit(f'T.simd.vcmp({left}, {right}, mask, op="gt")')
        result = self._emit(f"T.simd.vsel({left}, {right}, {greater})")
        ordered = self._emit(f'T.simd.vcmp({left}, {left}, mask, op="eq")')
        return self._emit(f"T.simd.vsel({result}, {left}, {ordered})")
