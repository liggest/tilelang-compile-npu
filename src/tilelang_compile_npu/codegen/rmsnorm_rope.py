"""Keep one head's RMSNorm and half rotation in SIMD registers."""

from itertools import count

from torch._inductor.utils import IndentedBuffer, ceildiv

from .indexing import FLOAT_DTYPES, flat_view
from .ops import TileLangOpsHandler
from .resources import LANES

MAX_TILE_ROWS = 64
HEAD_DIMS = (LANES, 2 * LANES)


def rmsnorm_rope_source(shape, dtype, eps, cores):
    batch, length, heads, width = shape
    assert width in HEAD_DIMS and 1 <= heads <= MAX_TILE_ROWS
    tokens = batch * length
    stride = heads * width
    table = (batch, length, 1, width)
    # Keep all heads of a token together. Even for long sequences the two
    # data tiles are bounded by 64 rows each (32 KiB each in FP32).
    tile = min(ceildiv(tokens, cores), MAX_TILE_ROWS // heads)
    tiles = ceildiv(tokens, tile)
    blocks = min(cores, tiles)
    dt = FLOAT_DTYPES[dtype]
    args = [
        f'{name}: T.Tensor({size}, "{dt}")'
        for name, size in (
            ("X", shape),
            ("W", (width,)),
            ("C", table),
            ("S", table),
            ("Y", shape),
        )
    ]
    source = IndentedBuffer()
    source.splice(f"""
        import tilelang.ascend.language as T

        @T.prim_func
        def main({", ".join(args)}):
            {flat_view("X", tokens * stride, dtype)}
            {flat_view("C", tokens * width, dtype)}
            {flat_view("S", tokens * width, dtype)}
            {flat_view("Y", tokens * stride, dtype)}
            with T.Kernel({blocks}) as bx:
                x = T.alloc_shared(({tile * stride},), "{dt}")
                w = T.alloc_shared(({width},), "{dt}")
                c = T.alloc_shared(({tile * width},), "{dt}")
                s = T.alloc_shared(({tile * width},), "{dt}")
                y = T.alloc_shared(({tile * stride},), "{dt}")
                T.copy(W[:], w[:])
                for i in T.serial({ceildiv(tiles, blocks)}):
                    start = (i * {blocks} + bx) * {tile}
                    if start < {tokens}:
                        valid = T.min({tile}, {tokens} - start)
                        T.copy(X_flat[start * {stride}:(start + valid) * {stride}], x[:valid * {stride}])
                        T.copy(C_flat[start * {width}:(start + valid) * {width}], c[:valid * {width}])
                        T.copy(S_flat[start * {width}:(start + valid) * {width}], s[:valid * {width}])
                        with T.SimdVF():
                            mask = T.simd.pset(32)
    """)
    registers = count()

    def emit(expr):
        name = f"v{next(registers)}"
        source.writeline(f"{name} = {expr}")
        return name

    ops = TileLangOpsHandler(emit=emit, load=None, store=None)
    offsets = range(0, width, LANES)

    def load(name, base):
        return [
            ops.as_fp32(ops.load_vector(f"{name}[{base} + {j}]", dtype))
            for j in offsets
        ]

    with source.indent(5):
        weights = load("w", 0)
        if width == LANES:
            # Exchange the two halves inside a single register.
            source.splice("""
                lanes = T.simd.vci(0, "int32")
                swap = T.simd.vxor(lanes, T.simd.vdup(32, "int32", mask), mask)
                first = T.simd.update_mask(32, 32)
            """)
        source.writeline("for token in T.serial(valid):")
        with source.indent():
            cos = load("c", f"token * {width}")
            sin = load("s", f"token * {width}")
            source.writeline(f"for head in T.serial({heads}):")
    with source.indent(7):
        source.writeline(f"pos = token * {stride} + head * {width}")
        values = load("x", "pos")
        squares = ops.square(values[0])
        if width == 2 * LANES:
            squares = ops.add(squares, ops.square(values[1]))
        total = emit(f"T.simd.vcadd({squares}, mask)")
        broadcast = emit(f"T.simd.vdupv({total}, mask)")
        inv = ops.rsqrt(ops.add(ops.mul(broadcast, 1.0 / width), eps))
        z = []
        for value, weight in zip(values, weights, strict=True):
            # BF16 rounds twice before RoPE, including with non-unit weights.
            norm = ops.to_storage(ops.mul(value, inv), dtype)
            z.append(ops.as_fp32(ops.to_storage(ops.mul(norm, weight), dtype)))
        if width == 2 * LANES:
            result = (
                ops.sub(ops.mul(z[0], cos[0]), ops.mul(z[1], sin[0])),
                ops.add(ops.mul(z[1], cos[1]), ops.mul(z[0], sin[1])),
            )
        else:
            other = emit(f"T.simd.vselr({z[0]}, swap)")
            rotated = emit(f"T.simd.vsel({ops.neg(other)}, {other}, first)")
            result = (ops.add(ops.mul(z[0], cos[0]), ops.mul(rotated, sin[0])),)
        for j, value in zip(offsets, result, strict=True):
            out = ops.to_storage(value, dtype)
            statement, _ = ops.render_vector_store(f"y[pos + {j}]", out)
            source.writeline(statement)
    with source.indent(4):
        source.writeline(
            f"T.copy(y[:valid * {stride}], Y_flat[start * {stride}:(start + valid) * {stride}])"
        )
    return source.getvalue()
