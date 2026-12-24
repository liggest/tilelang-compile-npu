"""PTO source patches are scoped to matching TileLang compilations."""

import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pytest

from tilelang_compile_npu import pto_patches
from tilelang_compile_npu.compiler import compile_kernel

KEY = "tilelang_callback_ascend_postproc"
SOURCE = 'def main(x):\n    return T.reinterpret(x, "int64x32")\n'
ASSERT_SOURCE = "def main(x):\n    T.device_assert(x, no_stack_info=True)\n"


@pytest.mark.parametrize(
    ("target", "backend", "source", "expected"),
    [
        ("ascend", "tvm_ffi", SOURCE, False),
        ("pto", "tvm_ffi", SOURCE.replace("int64x32", "int32x64"), False),
        ("pto", "tvm_ffi", SOURCE, True),
        ("ascend", "pto", SOURCE, True),
        ("ascend", "tvm_ffi", ASSERT_SOURCE, False),
        ("pto", "tvm_ffi", ASSERT_SOURCE, True),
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


def test_only_traps_in_simt_are_rewritten():
    source = """\
def kernel():
    pto.trap()
    with pto.simt(128, 1, 1):
        if bad:
            pto.trap()
    with pto.simd():
        pto.trap()
    with pto.simt(512, 1, 1):
        for i in range(4):
            if bad:
                pto.trap()
    pto.trap()
"""
    fixed = pto_patches._fix_simt_trap(source)
    assert fixed.count("def _tlcn_simt_trap()") == 1
    assert fixed.endswith(
        source.replace("            pto.trap()", "            _tlcn_simt_trap()")
    )
    assert pto_patches._fix_simt_trap(fixed) == fixed
    upstream = source.replace("            pto.trap()", "            tl.simt_trap()")
    assert pto_patches._fix_simt_trap(upstream) == upstream


@pytest.mark.skipif(not shutil.which("ptoas"), reason="requires PTOAS")
def test_pto_simt_assert_keeps_a_conditional_fault_in_device_ir(tmp_path):
    from tilelang.contrib.pto_toolchain import compile_ptodsl_to_pto

    # Compile without launching the failure path on a shared device.
    source = """\
import tilelang.contrib.ptodsl as tl
from ptodsl import pto

@pto.jit(name="checked", kernel_kind="vector", target="a5", mode="explicit")
def checked(x: pto.ptr(pto.si32, "gm")):
    pto.init_core()
    with pto.simt(128, 1, 1):
        value = pto.load(x, pto.get_tid_x())
        if (tl.as_logical_bool(0 <= value)) == 0:
            pto.trap()
"""
    pto_file, llvm_file = tmp_path / "checked.pto", tmp_path / "checked.ll"
    compile_ptodsl_to_pto(
        pto_patches._fix_simt_trap(source),
        ["checked"],
        tmp_path / "checked.py",
        pto_file,
    )
    subprocess.run(
        [
            "ptoas",
            "--pto-arch=a5",
            "--pto-backend=vpto",
            "--emit-vpto-llvm-ir",
            pto_file,
            "-o",
            llvm_file,
        ],
        check=True,
    )
    ir = llvm_file.read_text()
    assert "simt_entry" in ir and "br i1" in ir
    assert "store volatile i8 0, ptr addrspace(1) inttoptr (i64 -1" in ir
    assert "llvm.hivm.TRAP" not in ir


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
