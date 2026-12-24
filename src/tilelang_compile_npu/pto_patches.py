"""Apply local workarounds to TileLang's generated PTODSL during compilation."""

from contextlib import contextmanager
from threading import RLock, get_ident


def _fix_i64_to_f32_mask(code: str) -> str:
    """Undo TileLang 0.1.16's b64 cast on the b32 mask required by vcvt."""
    # Only match the all-lane cast of reinterpreted i64 words emitted by
    # integer.to_float. Explicit masks and corrected backends pass through.
    return code.replace(
        ', pto.si64), pto.f32, pto.pbitcast(pto.pset_b32("PAT_ALL"), pto.mask_type("b64"))',
        ', pto.si64), pto.f32, pto.pset_b32("PAT_ALL")',
    )


# Each TileLang source marker selects a PTODSL rewrite. Matching rewrites
# share one callback and run in declaration order.
_PATCHES = (("int64x32", _fix_i64_to_f32_mask),)
_postproc_lock = RLock()


@contextmanager
def for_compile(source: str, *, target: str, execution_backend: str):
    """Install only the patches needed for this TileLang compilation."""
    if target != "pto" and execution_backend != "pto":
        yield
        return
    patches = [patch for marker, patch in _PATCHES if marker in source]
    if not patches:
        yield
        return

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
                for patch in patches:
                    code = patch(code)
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
