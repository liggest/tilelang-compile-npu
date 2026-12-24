"""PTO source patches are scoped to matching TileLang compilations."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from tilelang_compile_npu import pto_patches
from tilelang_compile_npu.compiler import compile_kernel

KEY = "tilelang_callback_ascend_postproc"
SOURCE = 'def main(x):\n    return T.reinterpret(x, "int64x32")\n'


@pytest.mark.parametrize(
    ("target", "backend", "source", "expected"),
    [
        ("ascend", "tvm_ffi", SOURCE, False),
        ("pto", "tvm_ffi", SOURCE.replace("int64x32", "int32x64"), False),
        ("pto", "tvm_ffi", SOURCE, True),
        ("ascend", "pto", SOURCE, True),
    ],
)
def test_compiler_scopes_pto_patches(monkeypatch, target, backend, source, expected):
    import tilelang
    import tvm_ffi

    before = tvm_ffi.get_global_func(KEY, allow_missing=True)

    def compile_frontend(prim_func, **options):
        callback = tvm_ffi.get_global_func(KEY, allow_missing=True)
        assert (callback != before) == expected

    monkeypatch.setattr(tilelang, "compile", compile_frontend)
    compile_kernel(source, target=target, execution_backend=backend)
    assert tvm_ffi.get_global_func(KEY, allow_missing=True) == before


def test_matching_patches_run_in_order(monkeypatch):
    import tvm_ffi
    from tilelang.backend.target import determine_target

    pto = determine_target("pto", return_object=True)
    patches = (
        ("int64x32", lambda code: code + "a"),
        ("float16x128", lambda code: code + "skip"),
        ("T.reinterpret", lambda code: code + "b"),
    )
    monkeypatch.setattr(pto_patches, "_PATCHES", patches)
    with pto_patches.for_compile(SOURCE, target="pto", execution_backend="tvm_ffi"):
        callback = tvm_ffi.get_global_func(KEY)
        assert callback("", pto) == "ab"


@pytest.mark.parametrize("existing", [False, True])
def test_pto_cast_workaround_is_local_to_the_compilation(existing):
    import tvm_ffi
    from tilelang.ascend.callback import register_ascend_postproc
    from tilelang.backend.target import determine_target

    original = tvm_ffi.get_global_func(KEY, allow_missing=True)
    pto = determine_target("pto", return_object=True)
    ascend = determine_target("ascend", return_object=True)
    bad = (
        "pto.vcvt(pto.vbitcast(r, pto.si64), pto.f32, "
        'pto.pbitcast(pto.pset_b32("PAT_ALL"), pto.mask_type("b64")), rnd="R", part="EVEN")'
    )
    good = (
        "pto.vcvt(pto.vbitcast(r, pto.si64), pto.f32, "
        'pto.pset_b32("PAT_ALL"), rnd="R", part="EVEN")'
    )
    suffix = "# existing" if existing else ""
    try:
        if existing:
            register_ascend_postproc(lambda code, target: code + suffix)
        elif original is not None:
            tvm_ffi.remove_global_func(KEY)
        before = tvm_ffi.get_global_func(KEY, allow_missing=True)
        with pytest.raises(RuntimeError, match="compile failure"):
            with pto_patches.for_compile(
                SOURCE, target="pto", execution_backend="tvm_ffi"
            ):
                callback = tvm_ffi.get_global_func(KEY)
                assert callback(bad, pto) == good + suffix
                for other in (
                    good,
                    bad.replace("si64", "si32"),
                    bad.replace("pto.f32", "pto.f16"),
                    bad.replace('pto.pset_b32("PAT_ALL")', "user_mask"),
                ):
                    assert callback(other, pto) == other + suffix
                assert callback(bad, ascend) == bad + suffix
                with ThreadPoolExecutor(max_workers=1) as pool:
                    assert pool.submit(callback, bad, pto).result() == bad + suffix
                raise RuntimeError("compile failure")
        assert tvm_ffi.get_global_func(KEY, allow_missing=True) == before
    finally:
        if original is not None:
            register_ascend_postproc(original)
        elif tvm_ffi.get_global_func(KEY, allow_missing=True) is not None:
            tvm_ffi.remove_global_func(KEY)
