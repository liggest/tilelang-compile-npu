"""Rounding and floating-point residues on 64-lane FP32 registers."""

import math
from ctypes import c_float


def _integral(ops, value, mode):
    integer = ops._emit("T.simd.vcvt", value, '"int32"', "mask", f'round="{mode}"')
    return ops._emit("T.simd.vcvt", integer, '"float32"', "mask")


def _signed(ops, magnitude, sign_source):
    """Restore the original sign bit even when the magnitude rounded to zero."""
    bits = ops._emit("T.reinterpret", sign_source, '"int32x64"')
    sign = ops._emit(
        "T.simd.vand",
        bits,
        ops._emit("T.simd.vdup", "-2147483648", '"int32"', "mask"),
        "mask",
    )
    result = ops._emit("T.reinterpret", magnitude, '"int32x64"')
    return ops._emit(
        "T.reinterpret", ops._emit("T.simd.vor", result, sign, "mask"), '"float32x64"'
    )


def rounded(ops, value, mode):
    x = ops.as_fp32(value)
    # All larger finite FP32 inputs are integral. Bypass NaN and infinity
    # before converting so no exceptional input goes through a saturating cast.
    small = ops.lt(ops.abs(x), 2.0**23)
    safe = ops.where(small, x, 0.0)
    result = _integral(ops, safe, mode)
    return ops.where(small, _signed(ops, result, x), x)


def _subtract_multiple(ops, r, q, divisor):
    # |q| <= 2**22. Adding 1.5 * 2**23 puts q in the unit-spaced
    # FP32 interval [2**23, 2**24], rounding ties to even. Subtract in
    # reverse order to fold the negation into the exact difference.
    bias = 1.5 * 2.0**23
    negative = ops.sub(bias, ops.add(q, bias))
    return ops.fma(negative, divisor, r)


def _step(ops, r, divisor, *, scaled=False):
    q = ops._emit("T.simd.vdiv", r, divisor, "mask", 'precision="ftz_true"')
    if scaled:
        # Overflowing a scale yields q=0. Prevent 0 * inf in the FMA.
        divisor = ops.minimum(divisor, float.fromhex("0x1.fffffep127"))
    return _subtract_multiple(ops, r, q, divisor)


def _residue(ops, r, b):
    # CANN's compensated Fmod, with a 22-bit stride for the A5 hardware
    # divider (1 ulp). Max-finite / min-subnormal < 2**277, so the first
    # quotient is below 2**13. Each quotient below 2**22 incurs at most
    # 1/4 from division plus 1/2 from rounding to integer. The fused
    # subtraction is exact and leaves |r| < divisor for the next step.
    # Keep just three scale factors live. 110 = 5 * 22 fits in FP32.
    high = ops.mul(b, 2.0**110)
    anchors = (b, high, ops.mul(high, 2.0**110))
    for exponent in range(264, 22, -22):
        level, shift = divmod(exponent, 110)
        scale = anchors[level]
        if shift:
            scale = ops.mul(scale, 2.0**shift)
        r = _step(ops, r, scale, scaled=True)

    # Scale both operands for the last two steps. Every divisor is now at
    # least twice the smallest normal, so flushing a subnormal numerator
    # can only affect a quotient which rounds to zero anyway.
    tiny = ops.le(b, 2.0**-125)
    divisor = ops.where(tiny, ops.mul(b, 2.0**24), b)
    r = ops.where(tiny, ops.mul(r, 2.0**24), r)
    r = _step(ops, r, ops.mul(divisor, 2.0**22), scaled=True)
    r = _step(ops, r, divisor)
    r = ops.where(ops.lt(r, 0.0), ops.add(r, divisor), r)
    return ops.where(tiny, ops.mul(r, 2.0**-24), r)


def _scalar_residue(ops, r, b):
    # The greatest possible exponent of |x| is 127. Start at the smallest
    # multiple of 22 that keeps |x| / d < 2**22. Each scale is exact.
    # A normal FP32 reciprocal contributes < 1/4 absolute error to q,
    # and the product rounds with <= 1/8 extra error below 2**22.
    # Nearest-integer rounding thus leaves |r| < d, as in _residue.
    exponent = math.frexp(b)[1] - 1
    for i in range((127 - exponent) // 22, -1, -1):
        d = math.ldexp(b, 22 * i)
        # Keep the reciprocal normal even for a divisor close to FP32 max.
        if d > 2.0**126:
            q = ops.mul(ops.mul(r, 0.25), 4.0 / d)
        else:
            q = ops.mul(r, 1.0 / d)
        r = _subtract_multiple(ops, r, q, d)
    return ops.where(ops.lt(r, 0.0), ops.add(r, b), r)


def fmod(ops, left, right):
    x = ops.as_fp32(left)
    a = ops.abs(x)
    if type(right) in (int, float):
        magnitude = abs(c_float(right).value)
        if math.frexp(magnitude)[0] == 0.5 and 2.0**-126 <= magnitude < 2.0**105:
            # Exact binary scaling. Above the cutoff every FP32 value is
            # an integer multiple of the divisor, including the cutoff.
            safe = ops.where(ops.lt(a, magnitude * 2.0**23), a, 0.0)
            q = _integral(ops, ops.mul(safe, 1.0 / magnitude), "ROUND_Z")
            r = ops.fma(q, -magnitude, safe)
            return ops.where(ops.lt(a, math.inf), _signed(ops, r, x), math.nan)

        if 2.0**-125 <= magnitude < math.inf:
            valid = ops.lt(a, math.inf)
            needed = ops.logical_and(valid, ops.ge(a, magnitude))
            r = _scalar_residue(ops, ops.where(needed, a, 0.0), magnitude)
            return ops.where(valid, ops.where(needed, _signed(ops, r, x), x), math.nan)

    b = ops.abs(right)
    # Non-finite dividends and zero or NaN divisors produce NaN. A finite
    # dividend divided by infinity retains its original value and sign.
    valid = ops.logical_and(ops.lt(a, math.inf), ops.gt(b, 0.0))
    needed = ops.logical_and(valid, ops.ge(a, b))
    safe_a = ops.where(needed, a, 0.0)
    safe_b = ops.where(needed, b, 1.0)
    result = _residue(ops, safe_a, safe_b)
    signed = _signed(ops, result, x)
    return ops.where(valid, ops.where(needed, signed, x), math.nan)
