"""Composite math on FP32 SIMD registers, shared by Ascend and PTO.

TileLang has no register intrinsics for erf or expm1. Emit their arithmetic
through the same handler as their consumers so intermediate values stay in VF.
"""

import math


def _polynomial(ops, x, coefficients, *, fused=False):
    """Horner evaluation, with coefficients in ascending power order."""
    result = coefficients[-1]
    for coefficient in reversed(coefficients[:-1]):
        if fused:
            result = ops.fma(result, x, coefficient)
        else:
            result = ops.add(ops.mul(result, x), coefficient)
    return result


# CANN 9.2 asc-devkit, erf_3510_impl.h, ErfSubsectionCompute. These are
# ERF_C0 and the FP32 values of ERF_P2 and ERF_P1 in reverse order.
_ERF_CUTOFF = 1.00295997
_ERF_NEAR = (
    0.128379151,
    -0.376126647,
    0.112840049,
    -0.0268687736,
    0.00521348882,
    -0.000821309164,
    8.48349446e-5,
)
_ERF_TAIL = (
    0.62906003,
    0.912917674,
    0.159504309,
    -0.0402465835,
    0.00839653518,
    -0.00132752524,
    0.000112198715,
)


def erf(ops, value):
    x = ops.as_fp32(value)
    a = ops.abs(x)
    # Near zero approximate erf(x) / x - 1. For the tail approximate
    # -log2(erfc(a)) / a - 1. Keep the two chains independent.
    p = _polynomial(ops, ops.square(x), _ERF_NEAR, fused=True)
    local = ops.fma(p, x, x)
    q = _polynomial(ops, a, _ERF_TAIL, fused=True)
    log2_erfc = ops.neg(ops.fma(q, a, a))
    magnitude = ops.sub(1.0, ops.exp(ops.mul(log2_erfc, math.log(2.0))))
    tail = ops.where(ops.lt(x, 0.0), ops.neg(magnitude), magnitude)
    return ops.where(ops.lt(a, _ERF_CUTOFF), local, tail)


# CANN ops-math, arch35/expm1_dag.h, Expm1SimtCompute, on the interval
# where no range reduction is needed. Factor out x to preserve signed zero.
_EXPM1_NEAR = (1.0, 0.49999994, 0.166663975, 0.0416678302, 0.0083824126, 0.00138795073)


def expm1(ops, value):
    x = ops.as_fp32(value)
    local = ops.mul(x, _polynomial(ops, x, _EXPM1_NEAR))
    return ops.where(ops.lt(ops.abs(x), 0.41), local, ops.add(ops.exp(x), -1.0))


def log1p(ops, value):
    x = ops.as_fp32(value)
    # Correct log(u) for the rounding in u = 1 + x. Preserve x when the
    # sum rounded to one (including -0) and avoid inf/inf for +infinity.
    u = ops.add(x, 1.0)
    ratio = ops.truediv(x, ops.add(u, -1.0))
    result = ops.mul(ops.log(u), ratio)
    return ops.where(ops.eq(u, 1.0), x, ops.where(ops.eq(u, math.inf), u, result))


def tanh(ops, value):
    x = ops.as_fp32(value)
    # Keep the exponential argument nonpositive. Around zero the odd
    # series avoids cancellation and carries the sign of a zero input.
    a = ops.abs(x)
    e = ops.exp(ops.mul(a, -2.0))
    magnitude = ops.truediv(ops.sub(1.0, e), ops.add(e, 1.0))
    outer = ops.where(ops.lt(x, 0.0), ops.neg(magnitude), magnitude)
    local = _polynomial(ops, ops.square(x), (1.0, -1 / 3, 2 / 15, -17 / 315))
    return ops.where(ops.le(a, 0.125), ops.mul(x, local), outer)
