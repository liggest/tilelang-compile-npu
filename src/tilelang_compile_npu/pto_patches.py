"""Scope local PTO codegen and PTODSL workarounds to a single compilation."""

import ast
from contextlib import ExitStack, contextmanager
from threading import RLock, get_ident


def _fix_i64_to_f32_mask(code: str) -> str:
    """Undo TileLang 0.1.16's b64 cast on the b32 mask required by vcvt."""
    # Only match the all-lane cast of reinterpreted i64 words emitted by
    # integer.to_float. Explicit masks and corrected backends pass through.
    return code.replace(
        ', pto.si64), pto.f32, pto.pbitcast(pto.pset_b32("PAT_ALL"), pto.mask_type("b64"))',
        ', pto.si64), pto.f32, pto.pset_b32("PAT_ALL")',
    )


# PTODSL is traced in a subprocess. Keep the helper in the generated module
# so that it also participates in TileLang's PTO binary cache key.
# CANN 9.2 asc_assert_simt_impl.h uses a GM byte store to -1 in __trap().
# As in tile-ai/tilelang#5372, make that store volatile in the LLVM dialect.
_SIMT_TRAP = """\
def _tlcn_simt_trap():
    from ptodsl._surface_values import unwrap_surface_value
    from ptoas.mlir.dialects import llvm

    addr = unwrap_surface_value(pto.const(-1, dtype=pto.i64))
    gm = llvm.IntToPtrOp(llvm.PointerType.get(1), addr).res
    zero = unwrap_surface_value(pto.const(0, dtype=pto.i8))
    llvm.StoreOp(zero, gm, alignment=1, volatile_=True)


"""


def _fix_simt_trap(code: str) -> str:
    """Keep the AICore trap out of SIMT entries (Bisheng crashes on it)."""
    if "pto.trap()" not in code or "with pto.simt(" not in code:
        return code

    lines = code.splitlines(keepends=True)
    changed = False
    for scope in ast.walk(ast.parse(code)):
        if not isinstance(scope, ast.With) or not any(
            isinstance(item.context_expr, ast.Call)
            and ast.unparse(item.context_expr.func) == "pto.simt"
            for item in scope.items
        ):
            continue
        for node in ast.walk(scope):
            if (
                isinstance(node, ast.Expr)
                and lines[node.lineno - 1].strip() == "pto.trap()"
            ):
                lines[node.lineno - 1] = lines[node.lineno - 1].replace(
                    "pto.trap()", "_tlcn_simt_trap()"
                )
                changed = True
    return _SIMT_TRAP + "".join(lines) if changed else code


def _fix_l0c_m_split(call):
    """Restore the compact NZ pitch expression for a wide L0C-to-UB M split."""
    from tvm import tirx

    if getattr(call.op, "name", None) != "tl.ascend_copy_matrix_cc_to_ub":
        return None
    args = list(call.args)
    if len(args) != 26 or not all(
        isinstance(args[i], tirx.IntImm) for i in (3, 4, 5, 6, 7, 14)
    ):
        return None
    n, m, dst, src, split, nz2nd = (int(args[i]) for i in (3, 4, 5, 6, 7, 14))
    if (
        split != 1
        or nz2nd != 1
        or m <= 0
        or m % 2
        or n % 16
        or dst != n
        or src != (m + 15) // 16 * 16
        or src >= n
    ):
        return None

    # TileLang 0.1.16 checks literal source strides against N before looking
    # at the split mode. The NZ pitch counts 16-row panels along M. Keep the
    # exact product until PTODSL evaluates it, without changing either pitch.
    dtype = args[6].dtype
    args[6] = tirx.Mul(tirx.IntImm(dtype, src // 16), tirx.IntImm(dtype, 16))
    return tirx.Call(call.dtype, call.op, args, call.annotations, call.span)


def _fix_l0c_module(mod):
    from tvm import tirx

    @tirx.transform.prim_func_pass(opt_level=0)
    def rewrite(func, mod, ctx):
        body = tirx.stmt_functor.ir_transform(
            func.body, None, _fix_l0c_m_split, only_enable=["tirx.Call"]
        )
        return func.with_body(body)

    return rewrite(mod)


# Each TileLang source marker selects a PTODSL rewrite. Matching rewrites
# share one callback and run in declaration order.
_PATCHES = (
    ("int64x32", _fix_i64_to_f32_mask),
    ("T.device_assert(", _fix_simt_trap),
)
_compile_lock = RLock()


@contextmanager
def _scoped_hook(key, rewrite, *, optional=False):
    import tvm_ffi
    from tilelang.ascend.target import target_is_pto

    # The registry is process-wide. Only rewrite the compiling thread's input.
    owner = get_ident()
    previous = tvm_ffi.get_global_func(key, allow_missing=optional)

    def hook(value, target):
        if get_ident() == owner and target_is_pto(target):
            value = rewrite(value)
        return previous(value, target) if previous is not None else value

    tvm_ffi.register_global_func(key, hook, override=True)
    installed = tvm_ffi.get_global_func(key)
    try:
        yield
    finally:
        if tvm_ffi.get_global_func(key, allow_missing=True) == installed:
            if previous is None:
                tvm_ffi.remove_global_func(key)
            else:
                tvm_ffi.register_global_func(key, previous, override=True)


@contextmanager
def for_compile(source: str, *, target: str, execution_backend: str):
    """Install only the patches needed for this TileLang compilation."""
    if target != "pto" and execution_backend != "pto":
        yield
        return
    patches = [patch for marker, patch in _PATCHES if marker in source]
    fix_split = "T.dual_copy(acc" in source
    if fix_split:
        import tilelang

        fix_split = tilelang.__version__ == "0.1.16"
    if not patches and not fix_split:
        yield
        return

    def postproc(code):
        for patch in patches:
            code = patch(code)
        return code

    with _compile_lock, ExitStack() as hooks:
        if fix_split:
            # The C++ stride check runs before the source postprocessor.
            for key in (
                "target.build.tilelang_pto",
                "target.build.tilelang_pto_without_compile",
            ):
                hooks.enter_context(_scoped_hook(key, _fix_l0c_module))
        if patches:
            hooks.enter_context(
                _scoped_hook(
                    "tilelang_callback_ascend_postproc", postproc, optional=True
                )
            )
        yield
