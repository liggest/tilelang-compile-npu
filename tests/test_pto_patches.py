"""PTO source patches are scoped to matching TileLang compilations."""

import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from tilelang_compile_npu import pto_patches
from tilelang_compile_npu.compiler import compile_kernel

KEY = "tilelang_callback_ascend_postproc"
SOURCE = 'def main(x):\n    return T.reinterpret(x, "int64x32")\n'
ASSERT_SOURCE = "def main(x):\n    T.device_assert(x, no_stack_info=True)\n"


def _fill_source(dtype="bfloat16", start=64, count=64):
    return f"""
import tilelang.ascend.language as T

@T.prim_func
def main(x: T.Tensor((1152,), "{dtype}"), y: T.Tensor((1152,), "{dtype}")):
    with T.Kernel(1):
        a = T.alloc_shared((1152,), "{dtype}")
        T.copy(x, a)
        with T.SimdVF():
            T.fill(a[{start}:{start + count}], 0.0)
        T.copy(a, y)
"""


def test_simd_fill_patch_is_local_to_pto_compilation(monkeypatch):
    import tilelang
    from torch._inductor.codecache import PyCodeCache

    source = _fill_source()
    original = PyCodeCache.load(source).main
    before = original.script()
    monkeypatch.setattr(tilelang, "compile", lambda func, **opts: func)
    for version, target, backend, expected in [
        ("0.1.16", "pto", "tvm_ffi", True),
        ("0.1.16", "ascend", "pto", True),
        ("0.1.16", "ascend", "tvm_ffi", False),
        ("0.1.17", "pto", "tvm_ffi", False),
    ]:
        monkeypatch.setattr(tilelang, "__version__", version)
        func = compile_kernel(source, target=target, execution_backend=backend)
        assert ("simd.vsts(" in func.script()) == expected
        assert ("T.fill(" in func.script()) != expected
        assert original.script() == before


def test_simd_fill_leaves_other_stores_untouched():
    from torch._inductor.codecache import PyCodeCache

    for source in [
        _fill_source("float32"),
        _fill_source(start=1, count=128),
        _fill_source(count=63),
        _fill_source().replace("0.0)", "1.0)"),
        _fill_source().replace("        with T.SimdVF():\n    ", ""),
        _fill_source()
        .replace("T.Kernel(1):", "T.Kernel(2) as bx:")
        .replace("a[64:128]", "a[64:128 + bx * 64]"),
        _fill_source()
        .replace("(1152,)", "(9, 128)")
        .replace("a[64:128]", "a[0:2, :64]"),
    ]:
        func = PyCodeCache.load(source).main
        assert pto_patches._fix_simd_zero_fill(func).script() == func.script()


@pytest.mark.npu
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("start,count", [(64, 64), (16, 128), (0, 1024)])
def test_pto_simd_fill_preserves_neighbors(dtype, start, count):
    kernel = compile_kernel(_fill_source(dtype, start, count), target="pto")
    x = torch.full((1152,), -3.25, dtype=getattr(torch, dtype))
    y = torch.full_like(x, 6.25, device="npu")
    kernel(x.npu(), y)
    x[start : start + count] = 0
    torch.testing.assert_close(y.cpu(), x, rtol=0, atol=0)


def test_l0c_patch_only_matches_compact_m_splits():
    from tilelang import tvm
    from tvm import tirx

    op = tvm.ir.Op.get("tl.ascend_copy_matrix_cc_to_ub")
    args = [tirx.IntImm("int32", 0)] * 26
    for index, value in {3: 112, 4: 50, 5: 112, 6: 64, 7: 1, 14: 1}.items():
        args[index] = tirx.IntImm("int32", value)
    call = tirx.Call("void", op, args)
    fixed = pto_patches._fix_l0c_m_split(call)
    assert isinstance(fixed.args[6], tirx.Mul)
    assert int(tvm.arith.Analyzer().simplify(fixed.args[6])) == 64
    assert all(fixed.args[i].same_as(arg) for i, arg in enumerate(args) if i != 6)
    assert pto_patches._fix_l0c_m_split(fixed) is None
    for index, value in [(7, 2), (7, 0), (14, 0), (6, 48), (5, 96), (4, 49)]:
        changed = args.copy()
        changed[index] = tirx.IntImm("int32", value)
        assert pto_patches._fix_l0c_m_split(tirx.Call("void", op, changed)) is None


def test_l0c_build_hooks_restore_after_error(monkeypatch):
    import tilelang
    import tvm_ffi

    keys = ("target.build.tilelang_pto", "target.build.tilelang_pto_without_compile")
    before = [tvm_ffi.get_global_func(key) for key in keys]
    source = "T.dual_copy(acc[:50, :], acc_ub[:25, :])"
    for version, target, expected in [
        ("0.1.16", "ascend", False),
        ("0.1.16", "pto", True),
        ("0.1.17", "pto", False),
    ]:
        monkeypatch.setattr(tilelang, "__version__", version)
        with pytest.raises(RuntimeError, match="build failure"):
            with pto_patches.for_compile(
                source, target=target, execution_backend="tvm_ffi"
            ):
                for key, orig in zip(keys, before, strict=True):
                    assert (tvm_ffi.get_global_func(key) != orig) == expected
                raise RuntimeError("build failure")
        assert [tvm_ffi.get_global_func(key) for key in keys] == before


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("m,n", [(64, 48), (64, 64), (48, 64), (64, 112)])
def test_compact_l0c_m_split(target, m, n):
    # Isolate the handoff from the matmul planner and SIMD epilogue.
    source = f"""
import tilelang.ascend.language as T

@T.prim_func
def main(A: T.Tensor(({m}, 64), "float32"), B: T.Tensor(({n}, 64), "float32"),
         C: T.Tensor(({m}, {n}), "float32")):
    with T.MixedKernel(1) as (bx, sid):
        a1 = T.alloc_l1(({m}, 64), "float32")
        b1 = T.alloc_l1(({n}, 64), "float32")
        a0 = T.alloc_l0a(({m}, 64), "float32")
        b0 = T.alloc_l0b(({n}, 64), "float32")
        acc = T.alloc_l0c(({m}, {n}), "float32")
        ub = T.alloc_shared(({m // 2}, {n}), "float32")
        T.set_hf32_mode(None)
        T.copy(A, a1)
        T.copy(B, b1)
        T.copy(a1, a0)
        T.copy(b1, b0)
        T.gemm(a0, b0, acc, transpose_B=True, clear_accum=True)
        T.dual_copy(acc, ub)
        T.copy(ub, C[sid * {m // 2}:(sid + 1) * {m // 2}, :])
"""
    kernel = compile_kernel(source, target=target)
    rng = torch.Generator().manual_seed(73)
    a, b = [torch.randint(-4, 5, (rows, 64), generator=rng).float() for rows in (m, n)]
    c = torch.full((m, n), float("nan"), device="npu")
    kernel(a.npu(), b.npu(), c)
    torch.testing.assert_close(c.cpu(), a @ b.T, rtol=0, atol=0)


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
