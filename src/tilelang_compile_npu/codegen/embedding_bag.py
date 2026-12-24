"""Generate a SIMT gather and segmented sum or mean for dense embedding tables."""

from torch._inductor.utils import IndentedBuffer, ceildiv

_THREADS = 128
_GROUPED_THREADS = 512


def embedding_bag_tiles(bags, width, *, threads=_THREADS):
    return ceildiv(bags * width, threads)


def _threads_per_vf(bags, width, tables):
    if tables == 1:
        return _THREADS
    # On 950PR, larger VFs paid off from 32 logical blocks across all
    # live tables. Round each table separately before counting its blocks.
    tiles = embedding_bag_tiles(bags, width, threads=_GROUPED_THREADS)
    return 1024 if tables * tiles >= 32 else _GROUPED_THREADS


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
    other_table_rows=(),
):
    """Dispatch independent tables with common bag dimensions on one grid."""
    first_height, width = shape
    rows = (first_height, *other_table_rows)
    offsets = bags + int(include_last_offset)
    grouped = len(rows) > 1
    threads = _threads_per_vf(bags, width, len(rows))
    tiles = embedding_bag_tiles(bags, width, threads=threads)
    blocks = min(max_blocks, tiles)
    tasks = len(rows) * blocks
    grid = min(max_blocks, tasks)
    source = IndentedBuffer()
    source.splice("""
        import tilelang.ascend.language as T

        @T.prim_func
        def main(
    """)
    with source.indent():
        for n, height in enumerate(rows):
            i = n if grouped else ""
            source.splice(f"""\
                W{i}: T.Tensor(({height}, {width}), "{dtype}"),
                I{i}: T.Tensor(({count},), "{index_dtype}"),
                O{i}: T.Tensor(({offsets},), "{index_dtype}"),
                Y{i}: T.Tensor(({bags}, {width}), "{dtype}"),
            """)
    source.writeline("):")
    source.writeline(f"    with T.Kernel({grid}) as block:")

    def emit_table(i, height, block):
        # Even with a short sentinel, the last bag consumes all remaining indices.
        end = (
            f"T.if_then_else(bag + 1 < {bags}, O{i}[bag + 1], "
            f'T.Cast("{index_dtype}", {count}))'
        )
        valid = f"(bag > 0 or start == 0) and 0 <= start and start <= end and end <= {count}"
        value = f'W{i}[T.Cast("int32", row), col]'
        result = "acc"
        if dtype != "float32":
            value = f'T.Cast("float32", {value})'
            result = f'T.Cast("{dtype}", acc)'
        # Report invalid inputs at the load site. Keep the guards independent
        # of trap behaviour so an invalid value is never narrowed or dereferenced.
        source.splice(f"""\
            for tile in T.serial({ceildiv(tiles, blocks)}):
                with T.SimtVF(threads={threads}):
                    for thread in T.Parallel({threads}):
                        lane = (tile * {blocks} + {block}) * {threads} + thread
                        if lane < {bags * width}:
                            bag = lane // {width}
                            col = lane % {width}
                            start = O{i}[bag]
                            end = {end}
                            valid = {valid}
                            acc = T.alloc_var("float32", init=0.0)
                            T.device_assert(valid, no_stack_info=True)
                            if valid:
                                for pos in T.serial(T.Cast("int32", start), T.Cast("int32", end)):
                                    row = I{i}[pos]
                                    T.device_assert(0 <= row and row < {height}, no_stack_info=True)
                                    if 0 <= row and row < {height}:
                                        acc += {value}
        """)
        if mode == 1:
            with source.indent(5):
                source.splice("""
                    if start < end:
                        acc = acc / T.Cast("float32", end - start)
                """)
        with source.indent(4):
            source.writeline(f"Y{i}[bag, col] = {result}")

    # Each task owns one block of a single table, including its bounds checks.
    # Keep the single-table case free of dispatch loops and branches.
    with source.indent(2):
        if grouped:
            source.writeline(f"for wave in T.serial({ceildiv(tasks, grid)}):")
            with source.indent():
                source.writeline(f"task = wave * {grid} + block")
                for i, height in enumerate(rows):
                    base = i * blocks
                    source.writeline(f"if task >= {base} and task < {base + blocks}:")
                    with source.indent():
                        emit_table(i, height, f"(task - {base})")
        else:
            emit_table("", rows[0], "block")
    return source.getvalue()
