"""Load generated Python source and compile its TileLang PrimFunc."""

import hashlib
import re
from contextlib import contextmanager, nullcontext
from threading import RLock, get_ident

from torch._inductor.codecache import PyCodeCache


def kernel_definition(source, compile_options, label):
    """Build the same compile expression for wrappers and standalone candidates."""
    pass_configs = compile_options.get("pass_configs")
    if pass_configs is not None:
        from tilelang.transform.pass_config import PassConfigKey

        # Enum reprs are not Python expressions. Leave the original dict intact.
        compile_options = {
            **compile_options,
            "pass_configs": {
                key.value if isinstance(key, PassConfigKey) else key: value
                for key, value in pass_configs.items()
            },
        }
    key = (source, repr(dict(sorted(compile_options.items()))))
    digest = hashlib.sha256(repr(key).encode()).hexdigest()[:8]
    label = re.sub(r"[^A-Za-z0-9_]+", "_", label)[:40].strip("_")
    entry = f"tl_{label}_{digest}"
    expression = (
        f"_tlcn_compile_kernel({source!r}, True, "
        f"kernel_symbol={entry!r}, **{compile_options!r})"
    )
    # TileLang's device splitter appends _kernel to the host symbol.
    return key, f"{entry}_kernel", expression


_postproc_lock = RLock()


@contextmanager
def _pto_i64_cast_workaround():
    """Work around TileLang 0.1.16's b64 mask for vcvt(si64 -> f32)."""
    import tvm_ffi
    from tilelang.ascend.callback import register_ascend_postproc
    from tilelang.ascend.target import target_is_pto

    # The hook is process-wide. Limit the edit to our compiling thread and
    # preserve any existing consumer of the Ascend/PTO source callback.
    key = "tilelang_callback_ascend_postproc"
    owner = get_ident()
    with _postproc_lock:
        previous = tvm_ffi.get_global_func(key, allow_missing=True)

        def postproc(code, target):
            if get_ident() == owner and target_is_pto(target):
                # Match only the all-lane cast of reinterpreted i64 words
                # emitted by integer.to_float. A corrected backend is a no-op.
                code = code.replace(
                    ', pto.si64), pto.f32, pto.pbitcast(pto.pset_b32("PAT_ALL"), pto.mask_type("b64"))',
                    ', pto.si64), pto.f32, pto.pset_b32("PAT_ALL")',
                )
            return previous(code, target) if previous is not None else code

        register_ascend_postproc(postproc)
        installed = tvm_ffi.get_global_func(key)
        try:
            yield
        finally:
            # Do not overwrite a callback installed independently meanwhile.
            if tvm_ffi.get_global_func(key, allow_missing=True) == installed:
                if previous is None:
                    tvm_ffi.remove_global_func(key)
                else:
                    register_ascend_postproc(previous)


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
    pto_cast = (target == "pto" or execution_backend == "pto") and "int64x32" in source
    with _pto_i64_cast_workaround() if pto_cast else nullcontext():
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
