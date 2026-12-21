"""Emit a two-pass LayerNorm with the NPU's low-precision rounding order."""

from math import prod

import torch
from torch._inductor.utils import IndentedBuffer, ceildiv

from .indexing import FLOAT_DTYPES, flat_view
from .resources import LANES
from .row import MAX_WIDTH


def _load(tile, offset, dtype):
    if dtype == torch.float32:
        return f"T.simd.vld({tile}[{offset}])"
    return f'T.simd.vcvt(T.simd.vld({tile}[{offset}], "UNPK_B16"), "float32")'


def _moment(source, width, dtype, *, variance):
    # Fold the tail onto the start at a power-of-two distance. Each pair of
    # vectors produces one partial sum, so all partials fit in one register.
    # Compute the power of two before padding to a register. Padding first
    # can underflow the variance of short BF16 rows.
    scale = 1 << (width - 1).bit_length()
    span = max(LANES, scale // 2)
    groups = span // LANES
    paired = ceildiv(max(0, width - span), LANES)
    assert groups <= LANES

    def load_term(name, start):
        source.writeline(f"pos_{name} = {start} + group * {LANES}")
        source.writeline(
            f"mask_{name} = T.simd.update_mask(T.min({LANES}, {width} - pos_{name}), 32)"
        )
        source.writeline(f"{name} = {_load('x_tile', f'pos_{name}', dtype)}")
        if variance:
            source.splice(f"""
                diff_{name} = T.simd.vsub({name}, center, mask_{name})
                {name} = T.simd.vmul(diff_{name}, diff_{name}, mask_{name})
            """)
        # Masked multiplication zeroes the padded lanes. The power-of-two
        # scale precedes the sum to avoid overflowing on large finite rows.
        source.writeline(f"{name} = T.simd.vmuls({name}, {1 / scale}, mask_{name})")

    source.splice("""
        with T.SimdVF():
            full = T.simd.pset(32)
            one = T.simd.update_mask(1, 32)
    """)
    with source.indent():
        if variance:
            source.writeline('center = T.simd.vld(mu[0], "BRC_B32")')
        for start, stop in ((0, paired), (paired, groups)):
            if start == stop:
                continue
            source.writeline(f"for i in T.serial({stop - start}):")
            with source.indent():
                source.writeline(f"group = i + {start}")
                load_term("a", 0)
                if start < paired:
                    load_term("b", span)
                    source.writeline("a = T.simd.vadd(a, b, full)")
                source.splice("""
                    total = T.simd.vcadd(a, full)
                    T.simd.vsts(partials[group], total, one, "ONEPT_B32")
                """)
    out = "var" if variance else "mu"
    source.splice(f"""
        with T.SimdVF():
            valid = T.simd.update_mask({groups}, 32)
            one = T.simd.update_mask(1, 32)
            total = T.simd.vcadd(T.simd.vld(partials[0]), valid)
            avg = T.simd.vmuls(total, {scale / width}, one)
            T.simd.vsts({out}[0], avg, one)
    """)


def _inverse_std(source, eps):
    # Match CANN LayerNormV4's Newton refinement. Using 1/sqrt directly
    # changes the final FP16/BF16 rounding near quantization boundaries.
    # The second correction recovers 1 - s*rstd^2 with fused residuals
    # (1 - s*reciprocal) + s*(reciprocal - rstd^2).
    source.splice(f"""
        with T.SimdVF():
            mask = T.simd.update_mask(1, 32)
            s = T.simd.vadds(T.simd.vld(var[0]), {eps}, mask)
            one = T.simd.vdup(1.0, "float32", mask)
            half = T.simd.vdup(0.5, "float32", mask)
            reciprocal = T.simd.alloc_var("float32")
            reciprocal = T.simd.vdiv(one, s, mask)
            estimate = T.simd.vsqrt(reciprocal, mask)
            t = T.simd.vmul(T.simd.vmuls(s, -0.5, mask), estimate, mask)
            factor = T.simd.alloc_var("float32")
            factor = T.simd.vdup(1.5, "float32", mask)
            T.simd.vmula(factor, t, estimate, mask)
            inv_sqrt = T.simd.alloc_var("float32")
            inv_sqrt = T.simd.vmul(estimate, factor, mask)
            delta = T.simd.alloc_var("float32")
            delta = one
            T.simd.vmula(delta, T.simd.vmuls(s, -1.0, mask), reciprocal, mask)
            T.simd.vmula(reciprocal, T.simd.vmuls(inv_sqrt, -1.0, mask), inv_sqrt, mask)
            T.simd.vmula(delta, s, reciprocal, mask)
            T.simd.vmula(inv_sqrt, T.simd.vmul(delta, inv_sqrt, mask), half, mask)
            zero = T.simd.vdup(0.0, "float32", mask)
            inf = T.simd.vdup(float("inf"), "float32", mask)
            limit = T.simd.vdup({torch.finfo(torch.float32).max}, "float32", mask)
            overflow = T.simd.vcmp(s, limit, mask, op="gt")
            is_zero = T.simd.vcmp(s, zero, mask, op="eq")
            finite = T.simd.vsel(zero, inv_sqrt, overflow)
            result = T.simd.vsel(inf, finite, is_zero)
            T.simd.vsts(inv[0], result, mask)
    """)


def _normalize(source, width, dtype, affine):
    source.splice(f"""
        with T.SimdVF():
            center = T.simd.vld(mu[0], "BRC_B32")
            inverse = T.simd.vld(inv[0], "BRC_B32")
            for i in T.serial({ceildiv(width, LANES)}):
                offset = i * {LANES}
                mask = T.simd.update_mask(T.min({LANES}, {width} - offset), 32)
                x_val = {_load("x_tile", "offset", dtype)}
                y = T.simd.alloc_var("float32")
                y = T.simd.vmul(T.simd.vsub(x_val, center, mask), inverse, mask)
    """)
    with source.indent(2):
        for name, param_dtype in affine.items():
            source.writeline(
                f"{name}_val = {_load(name + '_tile', 'offset', param_dtype)}"
            )
        if len(affine) == 2:
            source.writeline("T.simd.vmadd(y, weight_val, bias_val, mask)")
        elif "weight" in affine:
            source.writeline("y = T.simd.vmul(y, weight_val, mask)")
        elif "bias" in affine:
            source.writeline("y = T.simd.vadd(y, bias_val, mask)")
        source.splice(f"""
            out = T.simd.vcvt(y, "{FLOAT_DTYPES[dtype]}", mask=mask, sat=False)
            T.simd.vsts(dst[offset], out, mask, "PK_B32")
        """)
    source.writeline(f"T.copy(dst[:{width}], output_flat[start:start + {width}])")


def layer_norm_source(shape, normalized_shape, dtype, affine, eps, outputs, max_blocks):
    """Generate one kernel for the live subset of output, mean and rstd."""
    width = prod(normalized_shape)
    assert 1 <= width <= MAX_WIDTH
    prefix = shape[: -len(normalized_shape)]
    stats = prefix + (1,) * len(normalized_shape)
    rows = prod(prefix)
    blocks = min(rows, max_blocks)
    padded = ceildiv(width, LANES) * LANES
    params = {"x": (shape, dtype)}
    if "output" in outputs:
        params.update({name: (normalized_shape, dt) for name, dt in affine.items()})
        params["output"] = (shape, dtype)
    for name in ("mean", "rstd"):
        if name in outputs:
            params[name] = (stats, torch.float32)
    args = ", ".join(
        f'{name}: T.Tensor({sizes}, "{FLOAT_DTYPES[dt]}")'
        for name, (sizes, dt) in params.items()
    )
    source = IndentedBuffer()
    source.splice(f"""
        import tilelang.ascend.language as T

        @T.prim_func
        def main({args}):
    """)
    with source.indent():
        for name, (sizes, dt) in params.items():
            source.writeline(flat_view(name, prod(sizes), dt))
        source.writeline(f"with T.Kernel({blocks}) as bx:")
    with source.indent(2):
        source.splice(f"""
            x_tile = T.alloc_shared(({padded},), "{FLOAT_DTYPES[dtype]}")
            partials = T.alloc_shared(({LANES},), "float32")
            mu = T.alloc_shared(({LANES},), "float32")
        """)
        if "output" in outputs or "rstd" in outputs:
            source.splice(f"""
                var = T.alloc_shared(({LANES},), "float32")
                inv = T.alloc_shared(({LANES},), "float32")
            """)
        if "output" in outputs:
            source.writeline(
                f'dst = T.alloc_shared(({padded},), "{FLOAT_DTYPES[dtype]}")'
            )
            for name, dt in affine.items():
                source.splice(f"""
                    {name}_tile = T.alloc_shared(({padded},), "{FLOAT_DTYPES[dt]}")
                    T.copy({name}_flat[:{width}], {name}_tile[:{width}])
                """)
        source.splice(f"""
            for iteration in T.serial({ceildiv(rows, blocks)}):
                row = iteration * {blocks} + bx
                if row < {rows}:
                    start = row * {width}
                    T.copy(x_flat[start:start + {width}], x_tile[:{width}])
        """)
    with source.indent(4):
        _moment(source, width, dtype, variance=False)
        if "output" in outputs or "rstd" in outputs:
            _moment(source, width, dtype, variance=True)
            _inverse_std(source, eps)
        if "output" in outputs:
            _normalize(source, width, dtype, affine)
        if "mean" in outputs:
            source.writeline("T.copy(mu[:1], mean_flat[row:row + 1])")
        if "rstd" in outputs:
            source.writeline("T.copy(inv[:1], rstd_flat[row:row + 1])")
    return source.getvalue()
