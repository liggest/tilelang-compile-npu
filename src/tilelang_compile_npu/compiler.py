"""Load generated Python source and compile its TileLang PrimFunc."""

from torch._inductor.codecache import PyCodeCache


def compile_kernel(
    source: str,
    caller_allocated_fast_path=False,
    /,
    *,
    kernel_symbol=None,
    target="ascend",
    execution_backend="tvm_ffi",
    **options,
):
    """The generated wrapper module owns the returned callable."""
    import tilelang

    prim_func = PyCodeCache.load(source).main
    if kernel_symbol is not None:
        prim_func = prim_func.with_attr("global_symbol", kernel_symbol)
    kernel = tilelang.compile(
        prim_func,
        target=target,
        out_idx=None,
        execution_backend=execution_backend,
        **options,
    )

    if caller_allocated_fast_path and execution_backend == "tvm_ffi":
        launch = _CallerAllocatedKernel(kernel)
        wrap = kernel.execution_backend_spec.wrap_callable
        return launch if wrap is None else wrap(launch, kernel.prim_func)
    return kernel


class _CallerAllocatedKernel:
    """Use the packed TVM-FFI entry for the wrapper's preallocated buffers."""

    def __init__(self, kernel):
        self._adapter = kernel.adapter
        self._entry_name = str(kernel.prim_func.attrs["global_symbol"])
        self._entry = None
        self.get_kernel_source = kernel.get_kernel_source

    def __call__(self, *args):
        entry = self._entry
        if entry is None:
            from tilelang import tvm
            from tilelang.ascend.torch_exchange import install_torch_npu_stream_exchange

            install_torch_npu_stream_exchange()
            executable = self._adapter.get_exportable_executable()
            module = (
                executable.jit()
                if isinstance(executable, tvm.runtime.Executable)
                else executable
            )
            entry = self._entry = getattr(module, self._entry_name)
        # Torch tensors still drive current-stream acquisition through DLPack.
        return entry(*args)
