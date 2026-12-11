"""Generate one SIMT kernel for a concatenated dense prefix and checked gather."""

from torch._inductor.utils import IndentedBuffer, ceildiv


def gather_concat_source(shape, count, prefix_width, dtype, max_blocks):
    rows, *indexed_sizes = shape
    width = prefix_width + count
    threads = 128
    tiles = ceildiv(rows * width, threads)
    blocks = min(max_blocks, tiles)
    indices = [
        f'I{axis}: T.Tensor(({count},), "int64")' for axis in range(len(indexed_sizes))
    ]
    arguments = [
        f'X: T.Tensor({shape}, "{dtype}")',
        *indices,
        f'A: T.Tensor(({rows}, {prefix_width}), "{dtype}")',
        f'Y: T.Tensor(({rows}, {width}), "{dtype}")',
    ]
    bounds = " and ".join(
        f"-{size} <= i{axis} and i{axis} < {size}"
        for axis, size in enumerate(indexed_sizes)
    )
    source = IndentedBuffer()
    source.splice(f"""
        import tilelang.ascend.language as T

        @T.prim_func
        def main({", ".join(arguments)}):
            with T.Kernel({blocks}) as block:
                for tile in T.serial({ceildiv(tiles, blocks)}):
                    with T.SimtVF(threads={threads}):
                        for thread in T.Parallel({threads}):
                            lane = (tile * {blocks} + block) * {threads} + thread
                            if lane < {rows * width}:
                                row = lane // {width}
                                column = lane % {width}
                                if column < {prefix_width}:
                                    Y[row, column] = A[row, column]
                                else:
                                    index = column - {prefix_width}
    """)
    with source.indent(7):
        for axis in range(len(indexed_sizes)):
            source.writeline(f"i{axis} = I{axis}[index]")
        source.writeline(f"if {bounds}:")
        with source.indent():
            for axis, size in enumerate(indexed_sizes):
                source.writeline(
                    f'u{axis} = T.Cast("int32", '
                    f"T.if_then_else(i{axis} < 0, i{axis} + {size}, i{axis}))"
                )
            address = ", ".join(["row", *(f"u{a}" for a in range(len(indices)))])
            source.writeline(f"Y[row, column] = X[{address}]")

    # Check each shared index tuple once outside the SIMT function. The
    # branch above guards the indirect load independently of the assertion.
    with source.indent(2):
        source.writeline(f"for group in T.serial({ceildiv(count, blocks)}):")
        with source.indent():
            source.writeline(f"index = group * {blocks} + block")
            source.writeline(f"if index < {count}:")
            with source.indent():
                for axis in range(len(indexed_sizes)):
                    source.writeline(f"i{axis} = I{axis}[index]")
                source.writeline(f"T.device_assert({bounds}, no_stack_info=True)")
    return source.getvalue()
