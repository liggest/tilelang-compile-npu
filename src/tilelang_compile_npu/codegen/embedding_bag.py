"""Generate a SIMT gather and segmented sum or mean for dense embedding tables."""

from torch._inductor.utils import IndentedBuffer, ceildiv


def embedding_bag_source(
    shape,
    count,
    bags,
    index_dtype,
    include_last_offset,
    max_blocks,
    *,
    dtype="float32",
    mode=0,
):
    rows, width = shape
    offsets = bags + int(include_last_offset)
    threads = 128
    tiles = ceildiv(bags * width, threads)
    blocks = min(max_blocks, tiles)
    # NPU sum and mean use include_last_offset to determine bag count. Even with
    # a short sentinel the final segment extends to indices.numel().
    end = (
        f"T.if_then_else(bag + 1 < {bags}, O[bag + 1], "
        f'T.Cast("{index_dtype}", {count}))'
    )
    valid = (
        f"(bag > 0 or start == 0) and 0 <= start and start <= end and end <= {count}"
    )
    value = 'W[T.Cast("int32", row), col]'
    result = "acc"
    if dtype != "float32":
        value = f'T.Cast("float32", {value})'
        result = f'T.Cast("{dtype}", acc)'
    # Guard each dependent load before narrowing. Check bounds once per bag
    # and index outside the VF because PTO cannot lower traps inside the loop.
    source = IndentedBuffer()
    source.splice(f"""
        import tilelang.ascend.language as T

        @T.prim_func
        def main(
            W: T.Tensor({shape}, "{dtype}"),
            I: T.Tensor(({count},), "{index_dtype}"),
            O: T.Tensor(({offsets},), "{index_dtype}"),
            Y: T.Tensor(({bags}, {width}), "{dtype}"),
        ):
            with T.Kernel({blocks}) as block:
                for tile in T.serial({ceildiv(tiles, blocks)}):
                    with T.SimtVF(threads={threads}):
                        for thread in T.Parallel({threads}):
                            lane = (tile * {blocks} + block) * {threads} + thread
                            if lane < {bags * width}:
                                bag = lane // {width}
                                col = lane % {width}
                                start = O[bag]
                                end = {end}
                                valid = {valid}
                                acc = T.alloc_var("float32", init=0.0)
                                if valid:
                                    for pos in T.serial(T.Cast("int32", start), T.Cast("int32", end)):
                                        row = I[pos]
                                        if 0 <= row and row < {rows}:
                                            acc += {value}
    """)
    if mode == 1:
        with source.indent(7):
            source.splice("""
                if start < end:
                    acc = acc / T.Cast("float32", end - start)
            """)
    with source.indent(6):
        source.writeline(f"Y[bag, col] = {result}")
    with source.indent(2):
        source.splice(f"""
            for group in T.serial({ceildiv(bags, blocks)}):
                bag = group * {blocks} + block
                if bag < {bags}:
                    start = O[bag]
                    end = {end}
                    T.device_assert({valid}, no_stack_info=True)
            for group in T.serial({ceildiv(count, blocks)}):
                pos = group * {blocks} + block
                if pos < {count}:
                    row = I[pos]
                    T.device_assert(0 <= row and row < {rows}, no_stack_info=True)
        """)
    return source.getvalue()
