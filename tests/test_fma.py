"""Explicit FP32 fused multiply-add in Loop IR and the shared SIMD renderers."""

import pytest
import torch
from test_codegen import make_kernel
from test_matmul_epilogue import offline_codegen as offline_codegen
from test_ops import OpsHarness, assert_fp32_equal, execute
from test_row_fusion import check_both_targets, single_kernel_source
from torch._inductor import virtualized
from torch._inductor.virtualized import V

from tilelang_compile_npu.codegen.kernel import _VectorProgram
from tilelang_compile_npu.codegen.ops import TileLangOpsHandler
from tilelang_compile_npu.codegen.resources import VFPressure
from tilelang_compile_npu.codegen.simd_program import SimdProgram
from tilelang_compile_npu.compiler import compile_kernel


@pytest.fixture
def vector_program():
    program = _VectorProgram()
    simd = TileLangOpsHandler(
        emit=program.emit, record=program.record, load=None, store=None
    )
    return program, simd


def test_fma_single_rounding_and_scalar_broadcast():
    x = torch.full((64,), 1.0 + 2**-13)
    y = 1.0 - 2**-13
    emitter = OpsHarness()
    simd = emitter.ops
    a = emitter.load("x", None)
    fused = simd.fma(a, y, -1.0)
    separate = simd.add(simd.mul(a, y), -1.0)
    actual, _ = execute(emitter, {"x": x}, result=fused, valid=63)
    expected = torch.full_like(x, -(2**-26))
    expected[-1] = 0
    assert_fp32_equal(actual, expected)
    actual, _ = execute(emitter, {"x": x}, result=separate)
    assert_fp32_equal(actual, torch.zeros_like(x))
    with pytest.raises(NotImplementedError, match="floating-point"):
        simd.fma(a, simd.constant(3, torch.int32), a)


def test_fma_is_pure_and_tracks_all_three_inputs_across_simt(vector_program):
    program, simd = vector_program
    a, b, c = (simd.load_vector(f"{v}[offset]", torch.float32) for v in "abc")
    f = simd.fma(a, b, c)
    assert simd.fma(a, b, c) == f
    later = simd.fma(f, f, a)
    staged = simd.render_vector_store("staged[offset]", f)
    output = simd.render_vector_store("out[offset]", later)
    original = simd.render_vector_store("original[offset]", a)
    before = program.render([staged]).getvalue()
    assert before.count("T.simd.vmadd(") == 1
    assert f'{f} = T.simd.alloc_var("float32")\n{f} = {a}\n' in before
    assert f"T.simd.vmadd({f}, {b}, {c}, mask)" in before
    after = program.render([output, original]).getvalue()
    # Here a survives the first FMA, but c is free. The same logical
    # expression can select different destinations on either side of SIMT.
    assert f"{f} = {c}\nT.simd.vmula({f}, {a}, {b}, mask)" in after
    assert after.count("T.simd.vmadd(") == after.count("T.simd.vmula(") == 1
    assert program.render([staged]).getvalue() == before
    assert f"T.simd.vmadd({later}, {f}, {a}, mask)" in after
    for operand in (a, b, c):
        with pytest.raises(NotImplementedError, match="dependent indirect reads"):
            program.render([output], unavailable=[operand])


@pytest.mark.parametrize(
    "live,op,initial,copies",
    [
        ("", "vmadd", 0, 0),
        ("x", "vmula", 2, 0),
        ("xy", "vmula", 2, 0),
        ("z", "vmadd", 0, 0),
        ("xz", "vmadd", 0, 1),
        ("xyz", "vmadd", 0, 1),
    ],
)
def test_fma_store_liveness_and_pressure(vector_program, live, op, initial, copies):
    program, simd = vector_program
    args = [simd.load_vector(v, torch.float32) for v in "xyz"]
    f = simd.fma(*args)
    # Unused consumers must not keep the inputs live in this stage.
    simd.add(args[0], args[2])
    outputs = [f, *(args["xyz".index(v)] for v in live)]
    plan = program.schedule(outputs=outputs)
    assert plan.pressure.vectors == 4
    assert plan.pressure.reuse_savings == 1 - copies
    assert plan.pressure.protected_copies == copies
    writes = [
        simd.render_vector_store(f"out{i}[offset]", r) for i, r in enumerate(outputs)
    ]
    src = program.render(writes).getvalue()
    assert f"{f} = {args[initial]}\nT.simd.{op}({f}," in src
    assert "T.simd.vadd(" not in src
    assert src.count("T.simd.vsts(") == len(outputs)


def test_fma_chain_keeps_shared_multipliers_and_reuses_each_addend(vector_program):
    program, simd = vector_program
    x, y, z = (simd.load_vector(v, torch.float32) for v in "xyz")
    for _ in range(32):
        z = simd.fma(x, y, z)
    out = simd.sub(z, x)
    plan = program.schedule(outputs=[out])
    assert plan.body.getvalue().count("T.simd.vmula(") == 32
    assert plan.pressure.protected_copies == 0
    assert plan.pressure.peak(1, reduction=False, assume_reuse=True) == (3, 1)


def test_invariant_and_explicit_store_lifetimes():
    program = SimdProgram("pre0_reg")
    simd = TileLangOpsHandler(
        emit=program.emit, record=program.record, load=None, store=None
    )
    x, y = (simd.load_vector(v, torch.float32) for v in ("x", "y"))
    # bias is defined in an enclosing loop. It cannot be a tied destination.
    f = simd.fma(x, y, "bias")
    statement, reads = simd.render_vector_store("out[0]", f)
    program.write(statement, *reads)
    statement, reads = simd.render_vector_store("original[0]", x)
    program.write(statement, *reads)
    first = program.schedule()
    assert first.pressure.protected_copies == 1
    assert "T.simd.vmadd(" in first.body.getvalue()
    g = simd.fma("bias", x, y)
    statement, reads = simd.render_vector_store("next[0]", g)
    program.write(statement, *reads)
    again = program.schedule()
    assert again.pressure.protected_copies == 1
    assert f"{g} = {y}\nT.simd.vmula({g}, bias, {x}, mask)" in again.body.getvalue()


@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_explicit_fma_selects_addend_in_real_graphs(offline_codegen, target):
    def reused(x, y, z):
        return torch.ops.prims.fma.default(x, y, z) - x

    args = tuple(torch.empty(17, 256) for _ in range(3))
    for fn in (reused, lambda x, y, z: reused(x, y, z).sum(-1)):
        source = single_kernel_source(offline_codegen(fn, args, target))
        assert source.count("T.simd.vmula(") == 1
        assert "T.simd.vmadd(" not in source
        assert " = fma(" not in source


def test_unrolled_rows_reserve_invariant_registers_once():
    outer = SimdProgram("bias")
    bias = outer.emit("T.simd.vld(bias_ub[0])")
    row = SimdProgram("row")
    ops = TileLangOpsHandler(emit=row.emit, record=row.record, load=None, store=None)
    x, y = (ops.load_vector(v, torch.float32) for v in ("x", "y"))
    z = ops.fma(x, y, bias)
    row.write(f"T.simd.vsts(out[0], {z}, mask)", z)
    row.write(f"T.simd.vsts(other[0], {bias}, mask)", bias)
    plan = row.schedule(shared_vectors=outer.definitions)
    assert plan.pressure.vectors == 3  # Two local operands and the result.
    assert plan.pressure.peak(2, reduction=False) == (7, 2)
    assert "T.simd.vmadd(" in plan.body.getvalue()
    assert VFPressure(15, 4, shared_vectors=2).allows_unroll(2, reduction=False)
    assert not VFPressure(15, 4, shared_vectors=3).allows_unroll(2, reduction=False)
    assert not VFPressure(1, 5).allows_unroll(2, reduction=False)


def fma_around_matmul(x, w, scale, bias):
    # Both addends survive the entire row loop. Neither can be overwritten
    # by vmula, even when this row no longer needs the addend.
    weight = torch.ops.prims.fma.default(w, w, scale) - w
    mm = torch.mm(x, weight.T)
    return torch.ops.prims.fma.default(mm, mm, bias) - mm


@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_fma_respects_matmul_loop_scopes(offline_codegen, target):
    args = (
        torch.empty(256, 64),
        torch.empty(1024, 64),
        torch.empty(64),
        torch.empty(1024),
    )
    source = single_kernel_source(offline_codegen(fma_around_matmul, args, target))
    assert "T.simd.vmadd(pre1_reg" in source
    assert "T.simd.vmadd(post_reg" in source
    assert "T.simd.vmula(post_reg" not in source
    post = source.split("acc_flat = T.reshape(acc_ub")[1]
    assert (
        post.index("T.simd.vld(") < post.index("for ") < post.index("acc_flat[offset]")
    )


@pytest.mark.npu
@pytest.mark.parametrize("m,n", [(32, 32), (256, 1024)])
def test_fma_around_matmul_on_device(tmp_path, monkeypatch, m, n):
    # Exact small integers make the reference independent of Cube rounding.
    rng = torch.Generator().manual_seed(38)
    args = tuple(
        torch.randint(-2, 3, shape, generator=rng).float()
        for shape in ((m, 64), (n, 64), (64,), (n,))
    )
    check_both_targets(fma_around_matmul, args, tmp_path, monkeypatch)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fma_preserves_explicit_casts(vector_program, dtype):
    program, simd = vector_program
    x = simd.load_vector("x[offset]", torch.float32)
    rounded = simd.to_dtype(x, dtype, src_dtype=torch.float32)
    result = simd.fma(rounded, 2.0, x)
    output = simd.to_storage(result, dtype)
    store = simd.render_vector_store("out[offset]", output)
    source = program.render([store]).getvalue()
    before, after = source.split("T.simd.vmadd(")
    assert before.count("T.simd.vcvt(") == 2
    assert after.count("T.simd.vcvt(") == 1
    assert before.count("sat=False") == after.count("sat=False") == 1


@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_erf_in_row_and_matmul_phases(offline_codegen, target):
    x, w = torch.empty(32, 64), torch.empty(32, 64)
    row = single_kernel_source(offline_codegen(lambda t: t.erf().sum(-1), (x,), target))
    assert "T.simd.vcadd(" in row and "T.simd.vmadd(value" in row
    mm = single_kernel_source(
        offline_codegen(lambda a, b: torch.mm(a, b.erf().T).erf(), (x, w), target)
    )
    assert "T.simd.vmadd(pre1_reg" in mm and "T.simd.vmadd(post_reg" in mm


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    "case", ["direct", "alias", "reuse-z", "preserve-both", "separate"]
)
def test_fma_on_device(target, case):
    def expression(loads, index):
        ops = virtualized.ops
        x = loads["x"](index)
        if case == "alias":
            return ops.sub(ops.fma(x, x, x), x)
        z = loads["z"](index)
        y = loads["y"](index)
        if case == "separate":
            return ops.add(ops.mul(x, y), z)
        f = ops.fma(x, y, z)
        if case == "direct":
            return f
        product = ops.mul(f, x)
        return product if case == "reuse-z" else ops.add(product, z)

    # The final active lane of the second vector is a rounding witness too.
    x = torch.tensor(
        [1 + 2**-13, 3.0, -0.0, 0.0, torch.inf, torch.nan, -2.0, -torch.inf]
    )
    y = torch.tensor([1 - 2**-13, -0.5, 1.0, -1.0, 0.0, 3.0, -2.0, 1.0])
    z = torch.tensor([-1.0, 2.0, -0.0, 0.0, 1.0, 1.0, torch.inf, -1.0])
    x, y, z = (t.repeat(9)[:65] for t in (x, y, z))
    alias = case == "alias"
    expected = (
        (x.double() * x + x).float() - x if alias else (x.double() * y + z).float()
    )
    if case == "separate":
        expected = x * y + z
    if case in ("reuse-z", "preserve-both"):
        expected = expected * x
        if case == "preserve-both":
            expected = expected + z
    inputs = {"x": x} if alias else {"x": x, "y": y, "z": z}
    kernel, graph = make_kernel(
        (65,), inputs={key: (65,) for key in inputs}, expression=expression
    )
    with V.set_graph_handler(graph):
        source = kernel.codegen()
    if case == "separate":
        assert "T.simd.vmul(" in source and "T.simd.vadd(" in source
        assert "T.simd.vmadd(" not in source and "T.simd.vmula(" not in source
    else:
        op = "vmula" if case == "reuse-z" else "vmadd"
        assert source.count(f"T.simd.{op}(") == 1
    call = compile_kernel(source, target=target)
    buffers = {key: tensor.npu() for key, tensor in inputs.items()}
    buffers["result"] = torch.empty_like(buffers["x"])
    call(*(buffers[name] for name in kernel.call_args))
    assert_fp32_equal(buffers["result"].cpu(), expected)
