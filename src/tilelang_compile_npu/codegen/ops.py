"""Translate LoopBody operations; kernel I/O and emission are explicit callbacks."""

from __future__ import annotations

import math
from collections.abc import Callable
from ctypes import c_float

import torch
from torch._inductor.ops_handler import DefaultHandler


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
        return self._store(name, index, self._as_vector(value), mode=mode)

    def constant(self, value, dtype=torch.float32):
        # OpOverrides.relu uses constant(0, torch.int32). This permits that
        # scalar literal, not integer vector arithmetic or integer buffers.
        if dtype == torch.int32 and type(value) is int:
            if -(2**31) <= value < 2**31:
                return value
        elif dtype == torch.float32 and type(value) in (int, float):
            return float(value)
        raise NotImplementedError(
            f"TileLang SIMD requires fp32 constants (or int32 literals): {value!r}, {dtype}"
        )

    def _as_vector(self, value) -> str:
        if isinstance(value, str):
            return value
        if type(value) not in (int, float):
            raise NotImplementedError(f"TileLang SIMD cannot broadcast {value!r}")
        value = c_float(value).value
        literal = repr(value) if math.isfinite(value) else f"float({str(value)!r})"
        return self._emit(f'T.simd.vdup({literal}, "float32", mask)')

    def _unary(self, intrinsic: str, value) -> str:
        value = self._as_vector(value)
        return self._emit(f"T.simd.{intrinsic}({value}, mask)")

    def _binary(self, intrinsic: str, left, right) -> str:
        left = self._as_vector(left)
        right = self._as_vector(right)
        return self._emit(f"T.simd.{intrinsic}({left}, {right}, mask)")

    def add(self, left, right):
        return self._binary("vadd", left, right)

    def sub(self, left, right):
        return self._binary("vsub", left, right)

    def mul(self, left, right):
        return self._binary("vmul", left, right)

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
        raise NotImplementedError(
            "TileLang SIMD only implements maximum(x, +0) for ReLU"
        )
