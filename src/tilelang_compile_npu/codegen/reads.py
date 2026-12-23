"""SIMT reads with one checked source coordinate per output element."""

from math import prod

from torch._inductor.utils import IndentedBuffer, ceildiv


def _coordinates(shape, lane):
    return [
        f"({lane} // {prod(shape[axis + 1 :])}) % {size}"
        for axis, size in enumerate(shape)
    ]


def read_source(
    shape,
    output,
    dtype,
    max_blocks,
    *,
    axis=None,
    index_dtype=None,
    offsets=(),
    fill=0.0,
):
    """Translate dense output coordinates to a padded or indirectly indexed input."""
    threads = 128
    count = prod(output)
    tiles = ceildiv(count, threads)
    blocks = min(max_blocks, tiles)
    args = [f'X: T.Tensor({shape}, "{dtype}")']
    if axis is not None:
        args.append(f'I: T.Tensor({output}, "{index_dtype}")')
    args.append(f'Y: T.Tensor({output}, "{dtype}")')
    source = IndentedBuffer()
    source.splice(f"""
        import tilelang.ascend.language as T

        @T.prim_func
        def main({", ".join(args)}):
            with T.Kernel({blocks}) as block:
                for tile in T.serial({ceildiv(tiles, blocks)}):
                    with T.SimtVF(threads={threads}):
                        for thread in T.Parallel({threads}):
                            lane = (tile * {blocks} + block) * {threads} + thread
                            if lane < {count}:
    """)
    with source.indent(6):
        coords = []
        for i, expr in enumerate(_coordinates(output, "lane")):
            source.writeline(f"d{i} = {expr}")
            coords.append(f"d{i}")
        dst = ", ".join(coords)
        if axis is not None:
            # Check in the original index dtype before narrowing to an address.
            source.writeline(f"idx = I[{dst}]")
            valid = f"0 <= idx and idx < {shape[axis]}"
            coords[axis] = 'T.Cast("int32", idx)'
        else:
            checks = []
            for i, offset in enumerate(offsets):
                if offset:
                    coords[i] = f"d{i} - ({offset})"
                if offset > 0:
                    checks.append(f"d{i} >= {offset}")
                if output[i] > shape[i] + offset:
                    checks.append(f"d{i} < {shape[i] + offset}")
            valid = " and ".join(checks)
        read = f"Y[{dst}] = X[{', '.join(coords)}]"
        if valid:
            source.writeline(f"if {valid}:")
            with source.indent():
                source.writeline(read)
            # Leave no uninitialized lanes even before a failed gather is reported.
            source.writeline("else:")
            with source.indent():
                source.writeline(f'Y[{dst}] = T.Cast("{dtype}", {fill!r})')
        else:
            source.writeline(read)
    if axis is not None:
        # PTO cannot lower traps inside a SIMT VF. Guard the load above too,
        # independently of this check, so a bad index can never escape into GM.
        check = ", ".join(_coordinates(output, "pos"))
        with source.indent(2):
            source.splice(f"""
                for group in T.serial({ceildiv(count, blocks)}):
                    pos = group * {blocks} + block
                    if pos < {count}:
                        idx = I[{check}]
                        T.device_assert({valid}, no_stack_info=True)
            """)
    return source.getvalue()
