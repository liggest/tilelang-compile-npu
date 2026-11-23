"""Load generated Python source and compile its TileLang PrimFunc."""

from torch._inductor.codecache import PyCodeCache


def compile_kernel(
    source: str, *, target="ascend", execution_backend="tvm_ffi", **options
):
    """The generated wrapper module owns the returned callable."""
    import tilelang

    prim_func = PyCodeCache.load(source).main
    return tilelang.compile(
        prim_func,
        target=target,
        out_idx=None,
        execution_backend=execution_backend,
        **options,
    )
