"""Native matmul LoopBody fusion and the two-AIV to Cube handoff."""

import ast
import re
from unittest.mock import patch

import pytest
import torch
from test_matmul_epilogue import lower_kernel_source, wrapper_kernels
from test_matmul_epilogue import offline_codegen as offline_codegen
from torch._inductor import config
from torch._inductor.codecache import PyCodeCache
from torch._inductor.loop_body import LoopBody
from torch._inductor.scheduler import Scheduler
from torch._inductor.utils import run_and_get_code

import tilelang_compile_npu as tlcn
from tilelang_compile_npu import compiler
from tilelang_compile_npu.scheduling import TileLangScheduling


def scaled_mm(x, weight, scale):
    return torch.mm(x, (weight * scale).T)


def scaled_lhs_mm(x, weight, scale):
    return torch.mm(x * scale, weight.T)


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("reduction", [True, False])
def test_horizontal_extension_preserves_private_matmul_operand(reduction, target):
    def model(x, weight, scale):
        y = torch.mm(x, (weight * scale).T)
        if reduction:
            return y, weight.float().amax(-1)
        a = weight + 1
        return y, a, torch.relu(a)

    tlcn.install()
    with config.patch(force_disable_caches=True), torch.inference_mode():
        args = tuple(t.npu() for t in inputs(96))
        compiled = torch.compile(
            model,
            fullgraph=True,
            dynamic=False,
            options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
        )
        actual, (wrapper,) = run_and_get_code(compiled, *args)
        torch.testing.assert_close(actual, model(*args))
    kernels = list(wrapper_kernels(wrapper).values())
    assert len(kernels) == 2
    assert sum("T.MixedKernel(" in source for source in kernels) == 1


@pytest.mark.parametrize("fn,m,n", [(scaled_lhs_mm, 16, 32), (scaled_mm, 32, 16)])
def test_fp32_short_prologue_tiles_keep_producer_separate(fn, m, n, offline_codegen):
    args = (torch.empty(m, 64), torch.empty(n, 64), torch.empty(64))
    wrapper = offline_codegen(fn, args, "ascend")
    sources = wrapper_kernels(wrapper).values()
    assert len(sources) == 2
    assert any("T.set_hf32_mode(None)" in source for source in sources)
    assert all("T.MixedKernel(" not in source for source in sources)


def escaped_rhs(x, weight, scale):
    rhs = weight * scale
    return torch.mm(x, rhs.T), rhs


def unsupported_row_scale(x, weight, scale):
    return torch.mm(x, (weight * scale.reshape(-1, 1)).T)


def inputs(k, m=32, n=32):
    rng = torch.Generator().manual_seed(43)
    x = (torch.randint(-15, 16, (m, k), generator=rng) / 32).bfloat16()
    weight = (torch.randint(-63, 64, (n, k), generator=rng) / 128).bfloat16()
    scale = (torch.randint(-113, 114, (k,), generator=rng) / 64).bfloat16()
    # A halfway BF16 product, followed by cancellation after rounding.
    x[0, :] = 0
    x[0, :2] = torch.tensor([1.0, -1.0])
    weight[0, :2] = torch.tensor([1.5, 1.515625])
    scale[:2] = torch.tensor([1.0078125, 1.0])
    return x, weight, scale


def check_reference(args):
    x, weight, scale = args
    wide_rhs = weight.float() * scale.float()
    rhs = wide_rhs.bfloat16().float()
    expected = (x.float() @ rhs.T).bfloat16()
    torch.testing.assert_close(scaled_mm(*args), expected, rtol=0, atol=0)
    assert expected[0, 0] == 0
    assert (x.float() @ wide_rhs.T).bfloat16()[0, 0] != 0
    for start in range(0, x.shape[1], 32):
        omitted = rhs.clone()
        omitted[:, start : start + 32] = 0
        assert torch.any((x.float() @ omitted.T).bfloat16() != expected)
    return expected


def check_fused_wrapper(
    wrapper, k, m=32, n=32, *, slot="rhs", blocks=1, epilogue=False
):
    ((kernel, source),) = wrapper_kernels(wrapper).items()
    call = next(
        node
        for node in ast.walk(ast.parse(wrapper))
        if isinstance(node, ast.FunctionDef) and node.name == "call"
    )
    calls = [
        node
        for node in ast.walk(call)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    (launch,) = [node for node in calls if node.func.id == kernel]
    assert len(launch.args) == 4
    (allocate,) = [node for node in calls if node.func.id.startswith("empty_strided")]
    assert ast.literal_eval(allocate.args[0]) == (m, n)
    assert f"T.MixedKernel({blocks})" in source
    slot_index = 0 if slot == "lhs" else 1
    assert f'pre{slot_index}_staged = T.alloc_shared((16, 32), "bfloat16")' in source
    assert f"T.Pipelined({k // 32}, num_stages=1)" in source
    rounded = source.index(', "bfloat16", mask=mask, sat=False)')
    assert source.index("T.simd.vmul(") < rounded < source.index("T.simd.vsts(")
    axis, l1 = ("row", "a_l1") if slot == "lhs" else ("col", "b_l1")
    assert f"[{axis}:{axis} + 32, kk:kk + 32]" in source
    staging = source.index(f"T.dual_copy(pre{slot_index}_staged, {l1})")
    assert source.index("T.simd.vsts(") < staging < source.index("T.gemm(")
    assert ("T.dual_copy(acc[" in source) == epilogue
    return source


def check_device_source(source, target, tmp_path, *, epilogue=False):
    code = lower_kernel_source(PyCodeCache.load(source).main, target)
    if target == "ascend":
        (tmp_path / "ascend.cpp").write_text(code)
        assert code.count("asc_copy_ub2l1(") == 2
        flags = {
            int(flag)
            for flag in re.findall(r"asc_sync_intra_wait\(PIPE_MTE1, (\d+)\)", code)
        }
        assert any(flag + 16 in flags for flag in flags)
        assert ("asc_copy_l0c2gm(" in code) != epilogue
        assert ("asc_copy_ub2gm" in code) == epilogue
    else:
        mlir = PyCodeCache.load(code).main_kernel.compile().mlir_text()
        (tmp_path / "pto.mlir").write_text(mlir)
        assert mlir.count("pto.mte_ub_l1 ") == 2
        flags = {
            int(flag)
            for flag in re.findall(r"pto.wait_intra_block <PIPE_MTE1>, (\d+)", mlir)
        }
        assert any(flag + 16 in flags for flag in flags)
        assert "pto.mad " in mlir
        assert ("pto.mte_l0c_gm " in mlir) != epilogue
        assert ("pto.mte_ub_gm " in mlir) == epilogue


@pytest.mark.parametrize("k", [96, 64, 32])
def test_matmul_prologue_source(k, offline_codegen, monkeypatch, tmp_path):
    args = inputs(k)
    check_reference(args)
    native_check = Scheduler.check_prologue_fusion_heuristics_fusable
    codegen_template = TileLangScheduling.codegen_template
    vetoes = []

    def observe(scheduling, template_node, epilogue_nodes, prologue_nodes):
        assert not epilogue_nodes
        (producer,) = prologue_nodes
        assert isinstance(producer._body, LoopBody)
        assert "ops.mul(" in producer._body.debug_str()
        assert not native_check(
            scheduling.scheduler,
            producer,
            template_node,
            lambda reason, *args: vetoes.append(reason),
        )
        return codegen_template(
            scheduling, template_node, epilogue_nodes, prologue_nodes
        )

    monkeypatch.setattr(TileLangScheduling, "codegen_template", observe)
    sources = []
    for target in ("ascend", "pto"):
        wrapper = offline_codegen(scaled_mm, args, target)
        (tmp_path / f"{target}-wrapper.py").write_text(wrapper)
        source = check_fused_wrapper(wrapper, k)
        sources.append(source)
        check_device_source(source, target, tmp_path)
    assert sources[0] == sources[1]
    (tmp_path / "frontend.py").write_text(sources[0])
    assert (
        vetoes
        == [
            "prologue fusion that must be upcast to fp32 not profitable for low precision templates"
        ]
        * 2
    )


@pytest.mark.parametrize("case", ["escape", "row-scale", "disabled"])
def test_matmul_prologue_split_source(case, offline_codegen):
    args = inputs(96)
    if case == "row-scale":
        args = (*args[:2], args[2][: args[1].shape[0]].clone())
    fn = {"escape": escaped_rhs, "row-scale": unsupported_row_scale}.get(
        case, scaled_mm
    )
    with config.patch(prologue_fusion=case != "disabled"):
        wrapper = offline_codegen(fn, args, "ascend")
    pointwise, cube = wrapper_kernels(wrapper).values()
    assert "T.SimdVF(" in pointwise and "T.gemm(" in cube
    assert "T.MixedKernel(" not in wrapper


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    ("fn", "k"),
    [(scaled_mm, 96), (scaled_mm, 64), (escaped_rhs, 96), (unsupported_row_scale, 96)],
)
def test_compiled_matmul_prologue(fn, k, target, monkeypatch, tmp_path):
    tlcn.install()
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    actual_compile = compiler.compile_kernel
    launches = []

    def observe(source, *compile_args, **options):
        kernel = actual_compile(source, *compile_args, **options)

        def launch(*args):
            launches.append((source, args))
            return kernel(*args)

        return launch

    cpu_args = inputs(k)
    if fn is unsupported_row_scale:
        cpu_args = (*cpu_args[:2], cpu_args[2][: cpu_args[1].shape[0]].clone())
    expected = check_reference(cpu_args) if fn is scaled_mm else fn(*cpu_args)
    compiled = torch.compile(
        fn,
        fullgraph=True,
        options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
    )
    with config.patch(force_disable_caches=True), torch.inference_mode():
        args = tuple(arg.to("npu:0") for arg in cpu_args)
        with patch.object(compiler, "compile_kernel", side_effect=observe):
            actual, (wrapper,) = run_and_get_code(compiled, *args)
    (tmp_path / "wrapper.py").write_text(wrapper)
    result = (
        tuple(tensor.cpu() for tensor in actual)
        if isinstance(actual, tuple)
        else actual.cpu()
    )
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    if fn is scaled_mm:
        ((source, (x, weight, scale, output)),) = launches
        assert source == check_fused_wrapper(wrapper, k)
        assert x.data_ptr() == args[0].data_ptr()
        assert weight is args[1] and scale is args[2] and output is actual
    else:
        ((pointwise, pointwise_args), (cube, cube_args)) = launches
        assert "T.SimdVF(" in pointwise and "T.gemm(" in cube
        assert "T.MixedKernel(" not in wrapper
        assert pointwise_args[-1].data_ptr() == cube_args[1].data_ptr()
        if fn is escaped_rhs:
            assert pointwise_args[-1] is actual[1]


GEOMETRIES = [
    pytest.param("lhs", 64, 48, 6, False, id="lhs-m64-n48"),
    pytest.param("rhs", 48, 64, 6, False, id="rhs-m48-n64"),
    pytest.param("lhs", 32, 16, 1, False, id="lhs-m32-n16"),
    pytest.param("rhs", 13, 64, 2, False, id="rhs-m13-n64"),
    pytest.param("rhs", 64, 128, 8, True, id="rhs-m64-n128-relu"),
]


def scaled_matmul(slot, epilogue):
    matmul = scaled_lhs_mm if slot == "lhs" else scaled_mm
    if not epilogue:
        return matmul

    def graph(x, weight, scale):
        return matmul(x, weight, scale).relu()

    return graph


@pytest.mark.parametrize(("slot", "m", "n", "blocks", "epilogue"), GEOMETRIES)
def test_matmul_prologue_geometry_source(
    slot, m, n, blocks, epilogue, offline_codegen, tmp_path
):
    args = inputs(96, m, n)
    graph = scaled_matmul(slot, epilogue)
    sources = []
    for target in ("ascend", "pto"):
        wrapper = offline_codegen(graph, args, target)
        source = check_fused_wrapper(
            wrapper, 96, m, n, slot=slot, blocks=blocks, epilogue=epilogue
        )
        sources.append(source)
        check_device_source(source, target, tmp_path, epilogue=epilogue)
    assert sources[0] == sources[1]
    (tmp_path / "frontend.py").write_text(sources[0])


def test_matmul_prologue_partial_round(offline_codegen, tmp_path):
    m, n, k = 96, 320, 96
    args = inputs(k, m, n)
    sources = []
    for target in ("ascend", "pto"):
        wrapper = offline_codegen(scaled_mm, args, target)
        source = check_fused_wrapper(wrapper, k, m, n, blocks=28)
        assert "T.serial((57 - bx) // 28)" in source
        check_device_source(source, target, tmp_path)
        sources.append(source)
    assert sources[0] == sources[1]


@pytest.mark.npu
@pytest.mark.parametrize(("slot", "m", "n", "blocks", "epilogue"), GEOMETRIES)
def test_compiled_matmul_prologue_geometry(slot, m, n, blocks, epilogue, tmp_path):
    tlcn.install()
    graph = scaled_matmul(slot, epilogue)
    cpu_args = inputs(96, m, n)
    args = tuple(arg.to("npu:0") for arg in cpu_args)
    expected = graph(*args)
    sources = []
    for target in ("ascend", "pto"):
        compiled = torch.compile(
            graph,
            fullgraph=True,
            options={
                "npu_backend": "tilelang",
                "tilelang_options": {"target": target},
            },
        )
        with config.patch(force_disable_caches=True), torch.inference_mode():
            actual, (wrapper,) = run_and_get_code(compiled, *args)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        (tmp_path / f"{target}-wrapper.py").write_text(wrapper)
        sources.append(
            check_fused_wrapper(
                wrapper, 96, m, n, slot=slot, blocks=blocks, epilogue=epilogue
            )
        )
    assert sources[0] == sources[1]


def scaled_rhs_contiguous(x, weight, scale):
    return (x @ (weight * scale)).relu()


def scaled_both(x, weight, x_scale, weight_scale):
    return ((x * x_scale) @ (weight * weight_scale).T).relu()


def scaled_both_contiguous(x, weight, x_scale, weight_scale):
    return ((x * x_scale) @ (weight * weight_scale)).relu()


def shifted_addmm(x, weight, a, b, bias, residual):
    return (torch.addmm(bias, x + a, (weight + b).T) + residual).relu()


def affine_rhs(x, weight, scale, shift):
    return x @ (weight.float() * scale.float() + shift.float()).to(x.dtype).T


def cast_rhs(x, weight, bias):
    return (x @ (weight + bias).to(x.dtype).T).relu()


EXTENDED_CASES = [
    pytest.param("lhs", 1, 16, 32, id="lhs-m1-k32"),
    pytest.param("lhs", 13, 32, 96, id="lhs-m13-k96"),
    pytest.param("lhs", 48, 64, 96, id="lhs-m48-k96"),
    pytest.param("rhs", 64, 48, 96, id="rhs-n48-k96"),
    pytest.param("rhs-contiguous", 48, 48, 96, id="rhs-contiguous-n48-k96"),
    pytest.param("affine", 32, 32, 64, id="rhs-affine"),
    pytest.param("cast", 32, 32, 64, id="rhs-fp32-to-fp16"),
    pytest.param("both", 48, 48, 96, id="dual-transposed"),
    pytest.param("both-contiguous", 48, 48, 32, id="dual-contiguous-k32"),
    pytest.param("lhs", 65, 64, 63, id="lhs-last-row"),
    pytest.param("rhs", 32, 48, 63, id="rhs-partial-k"),
    pytest.param("ordinary", 65, 77, 37, id="ordinary-mnk-tail"),
    pytest.param("both", 1, 16, 7, id="dual-empty-aiv-and-piece"),
    pytest.param("add-half", 65, 80, 35, id="dual-fp16-add-tail"),
    pytest.param("add-half", 65, 80, 97, id="dual-fp16-peeled-k-tail"),
    pytest.param("add", 50, 55, 47, id="dual-fp32-add-tail"),
    pytest.param("add-contiguous", 50, 55, 47, id="dual-fp32-contiguous-tail"),
    pytest.param("fp32-rhs-contiguous", 48, 768, 768, id="fp32-ordinary-rhs-search"),
    pytest.param("fp32-rhs", 48, 768, 767, id="fp32-transposed-rhs-search-tail"),
    pytest.param("fp32-rhs-contiguous", 33, 768, 129, id="fp32-ordinary-rhs-odd-m"),
    pytest.param("fp32-rhs-contiguous", 16, 16, 13, id="fp32-ordinary-rhs-short-k"),
    pytest.param("fp32-rhs", 16, 32, 64, id="fp32-transposed-rhs-short-m"),
    pytest.param("fp32-rhs-relu", 16, 32, 63, id="fp32-transposed-rhs-epilogue"),
    pytest.param("both-contiguous", 65, 80, 35, id="dual-contiguous-tail"),
    pytest.param("both", 128, 256, 512, id="pipeline-dual-k512"),
    pytest.param("both-contiguous", 256, 512, 320, id="pipeline-odd-k-steps"),
    pytest.param("rhs", 128, 256, 512, id="pipeline-rhs-k512"),
    pytest.param("both", 128, 256, 257, id="short-single-k-lane"),
    pytest.param("both-contiguous", 128, 256, 321, id="short-ordinary-k-tail"),
    pytest.param("lhs", 128, 256, 511, id="short-left-only-k-tail"),
    pytest.param("rhs", 128, 256, 289, id="short-right-only-k-tail"),
    pytest.param("both-contiguous", 128, 256, 513, id="pipeline-ordinary-k-tail"),
    pytest.param("both", 128, 256, 1023, id="pipeline-dual-k-tail"),
    pytest.param("both", 127, 240, 1023, id="dual-mnk-tail"),
    pytest.param("both", 257, 272, 321, id="multi-wave-mnk-tail"),
    pytest.param("both-contiguous", 128, 240, 512, id="ordinary-n-tail"),
]


def extended_graph(case, m, n, k):
    if case.startswith("fp32-rhs"):
        transposed = not case.endswith("contiguous")

        def fp32_rhs(x, w, bias):
            rhs = w + bias
            result = x @ (rhs.T if transposed else rhs)
            return result.relu() if case.endswith("relu") else result

        shape = (n, k) if transposed else (k, n)
        rng = torch.Generator().manual_seed(911)
        args = tuple(
            torch.randint(-2, 3, s, generator=rng).float()
            for s in ((m, k), shape, (shape[-1],))
        )
        return fp32_rhs, args, {1}
    x, weight, scale = inputs(k, m, n)
    if case == "ordinary":

        def ordinary(x, w, bias):
            return x @ (w + bias)

        return ordinary, (x, weight.T.contiguous(), torch.ones(n, dtype=x.dtype)), {1}
    if case.startswith("add"):
        transpose = case != "add-contiguous"

        def add_both(x, w, a, b):
            rhs = w + b
            return ((x + a) @ (rhs.T if transpose else rhs)).relu()

        # Nonzero offsets must never be added to inactive lanes.
        dtype = torch.float16 if case == "add-half" else torch.float32
        shape = (n, k) if transpose else (k, n)
        rng = torch.Generator().manual_seed(911)
        args = tuple(
            torch.randint(-2, 3, s, generator=rng).to(dtype)
            for s in ((m, k), shape, (k,), (shape[-1],))
        )
        return add_both, args, {0, 1}
    if case == "rhs-contiguous":
        return scaled_rhs_contiguous, (x, weight.T.contiguous(), scale[:n].clone()), {1}
    if case == "both":
        return scaled_both, (x, weight, scale, scale.flip(0)), {0, 1}
    if case == "both-contiguous":
        return (
            scaled_both_contiguous,
            (
                x,
                weight.T.contiguous(),
                scale,
                scale.flip(0).repeat((n + k - 1) // k)[:n].clone(),
            ),
            {0, 1},
        )
    if case == "affine":
        shift = -torch.full_like(scale, 1.5)
        return affine_rhs, (x, weight, scale, shift), {1}
    if case == "cast":
        return cast_rhs, (x.half(), weight.float(), scale.float() / 32), {1}
    return scaled_matmul(case, epilogue=True), (x, weight, scale), {int(case == "rhs")}


def check_extended_wrapper(wrapper, slots):
    ((kernel, source),) = wrapper_kernels(wrapper).items()
    call = next(
        node
        for node in ast.walk(ast.parse(wrapper))
        if isinstance(node, ast.FunctionDef) and node.name == "call"
    )
    calls = [
        node.func.id
        for node in ast.walk(call)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    assert calls.count(kernel) == 1
    assert sum(name.startswith("empty_strided") for name in calls) == 1
    assert source.count("T.MixedKernel(") == 1
    assert {
        slot for slot in range(2) if f"pre{slot}_staged = T.alloc_shared" in source
    } == slots
    return source


@pytest.mark.parametrize(("case", "m", "n", "k"), EXTENDED_CASES)
def test_extended_prologue_source(
    case, m, n, k, offline_codegen, tmp_path, monkeypatch
):
    import tilelang

    def lower_only(program, *, target, **kwargs):
        return lower_kernel_source(program, target)

    monkeypatch.setattr(tilelang, "compile", lower_only)
    fn, args, slots = extended_graph(case, m, n, k)
    sources = []
    for target in ("ascend", "pto"):
        wrapper = offline_codegen(fn, args, target)
        source = check_extended_wrapper(wrapper, slots)
        # These cases use 32-wide tiles for small shapes and 64 for large BF16.
        wide_k = k >= 256 and args[0].dtype == torch.bfloat16
        tile_k = 64 if wide_k else 32
        remainder = k % tile_k
        peeled = k > 2 * tile_k and remainder != 0
        assert source.count("T.gemm(") == (2 if peeled else 1)
        sources.append(source)
        if case == "affine":
            x, weight, scale, shift = args
            eager_low = x @ (weight * scale + shift).T
            assert eager_low[0, 0] == 0
            assert fn(*args)[0, 0] != 0
            multiply = source.index("T.simd.vmul(")
            add = source.index("T.simd.vadd(", multiply)
            mul_result = source[:multiply].rsplit(None, 2)[-2]
            assert f"T.simd.vcvt({mul_result}," not in source[multiply:add]
            rounded = source.index(', "bfloat16", mask=mask, sat=False)', add)
            assert rounded < source.index("T.simd.vsts(", add)
        if case.endswith("contiguous") or case == "ordinary":
            assert "transpose_B=False" in source
            if remainder and not peeled and k > tile_k:
                assert "b_l0[:valid_k, :]" in source
        if case.startswith("fp32-rhs"):
            assert "T.set_hf32_mode(None)" in source
            assert ("T.dual_copy(acc" in source) == case.endswith("relu")
            if k < tile_k:
                assert f"b_l0[:{k}, :]" in source
            if (m, n) == (48, 768):
                # Direct stores use a 48-row pitch even in a 64-row tile.
                assert "T.alloc_l0c((64, 32)," in source
                assert "T.copy(a_l1[:48, :], a_l0[:48, :])" in source
                assert source.count("acc[:48, :], transpose_B=") == (2 if peeled else 1)
        main = partial = source
        if peeled:
            main, partial = source.split(f"kk = {k - remainder}\n")
            assert "valid_k" not in source
            if (m, n) == (48, 768):
                assert "T.gemm(a_l0[:48, :], b_l0, acc[:48, :]" in main
            else:
                assert "T.gemm(a_l0, b_l0, acc" in main
            assert "clear_accum=False" in partial
            rhs = (
                f"b_l0[:{remainder}, :]"
                if case.endswith("contiguous")
                else f"b_l0[:, :{remainder}]"
            )
            assert rhs in partial
            if (m, n) == (128, 256):
                assert "T.simd.vdup(0.0," not in main
                assert "T.dual_copy(arg" in main
        if (m, n) == (127, 240):
            for slot, guard in enumerate(("row + 32 <= 127", "col + 64 <= 240")):
                start = main.index(f"if {guard}:")
                end = main.index(f"T.dual_copy(pre{slot}_staged,", start)
                full, edge = main[start:end].split("else:")
                assert "T.dual_copy(arg" in full and "T.simd.vdup(" not in full
                assert "T.simd.vdup(" not in edge and "T.copy(arg" in edge
        if remainder:
            # The handoff is full-sized but MAD must ignore the unused K
            # positions for either physical layout of the right operand.
            width = remainder if peeled or k < tile_k else "valid_k"
            rhs = (
                f"b_l0[:{width}, :]"
                if case.endswith("contiguous") or case == "ordinary"
                else f"b_l0[:, :{width}]"
            )
            assert f":{width}], {rhs}," in partial
            assert "T.simd.vsts(flat[" not in partial
            for slot in slots:
                staged = f"pre{slot}_staged"
                store = partial.index(f"T.simd.vsts({staged}")
                copy = partial.index(f"T.dual_copy({staged},", store)
                assert store < copy < partial.index("T.gemm(")
        if wide_k:
            stages = (
                2
                if (m, n, k)
                in {
                    (128, 256, 512),
                    (256, 512, 320),
                    (128, 256, 513),
                    (128, 256, 1023),
                }
                else 1
            )
            assert f"T.Pipelined({k // 64}, num_stages={stages})" in source
            assert ("{a_l1: 2, b_l1: 2, a_l0: 2, b_l0: 2}" in source) == (stages == 2)
        code = compiler.compile_kernel(source, target=target)
        if target == "ascend":
            assert "asc_copy_ub2l1(" in code and "asc_mmad(" in code
            if k >= 256:
                assert "asc_sync_intra_wait(PIPE_MTE1," in code
                assert "asc_sync_intra_arrive(PIPE_MTE3," in code
        else:
            code = PyCodeCache.load(code).main_kernel.compile().mlir_text()
            assert "pto.mte_ub_l1 " in code and "pto.mad " in code
            if k >= 256:
                assert "pto.wait_intra_block <PIPE_MTE1>" in code
                assert "pto.set_intra_block <PIPE_MTE3>" in code
        (tmp_path / f"{target}-device.txt").write_text(code)
    assert sources[0] == sources[1]


def test_prologue_pieces_can_fill_one_wider_mad(offline_codegen, monkeypatch):
    from dataclasses import replace

    from tilelang_compile_npu.codegen import matmul_tiling

    choose = matmul_tiling._plan_prologue

    def wide(plan, slots, **kwargs):
        return replace(choose(plan, slots, **kwargs), tile_k=128)

    monkeypatch.setattr(matmul_tiling, "_plan_prologue", wide)
    fn, args, slots = extended_graph("rhs", 128, 256, 512)
    sources = []
    for target in ("ascend", "pto"):
        source = check_extended_wrapper(offline_codegen(fn, args, target), slots)
        assert source.count("T.gemm(") == 1
        assert "T.Pipelined(4, num_stages=2)" in source
        assert "for pre1_piece in T.unroll(2)" in source
        assert "b_l1[:, pre1_piece * 64:pre1_piece * 64 + 64]" in source
        lower_kernel_source(PyCodeCache.load(source).main, target)
        sources.append(source)
    assert sources[0] == sources[1]


def test_keep_exposed_operand_in_dual_candidate(offline_codegen):
    def graph(x, weight, scale):
        left, right = x * scale, weight * scale
        return torch.mm(left, right.T), left

    wrapper = offline_codegen(graph, inputs(64), "ascend")
    pointwise, cube = wrapper_kernels(wrapper).values()
    assert "T.SimdVF(" in pointwise and "T.gemm(" in cube
    assert "pre1_staged = T.alloc_shared" in cube
    assert "pre0_staged = T.alloc_shared" not in cube


@pytest.mark.parametrize(
    "n,k,elements",
    [
        (32, 32, 16 * 32 + 17 * 32 + 64 + 17 * 32),  # Includes NZ scratch.
        (32, 63, 16 * 32 + 17 * 32 + 64 + 17 * 32),  # Tail stays in the loop.
        (16, 32, 8 * 16 + 11 * 16 + 64),  # One C0 per piece, direct to L1.
        (16, 97, 8 * 16 + 11 * 16 + 64),  # No NZ scratch even with a peeled step.
    ],
)
def test_prologue_ub_budget(offline_codegen, n, k, elements):
    from tilelang_compile_npu.lowering import matmul

    args = inputs(k, n=n)
    required = elements * torch.bfloat16.itemsize
    for limit, fused in [(required, True), (required - 1, False)]:
        with patch.object(matmul, "vector_ub_capacity", return_value=limit):
            wrapper = offline_codegen(scaled_mm, args, "ascend")
        assert ("pre1_staged" in wrapper) == fused
        assert len(wrapper_kernels(wrapper)) == (1 if fused else 2)


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("k,stages,peeled", [(1024, 2, 0), (1023, 2, 1), (257, 1, 1)])
def test_prologue_ub_budget_counts_pipeline_and_tail(
    offline_codegen, target, k, stages, peeled
):
    from tilelang_compile_npu.lowering import matmul

    fn, args, _ = extended_graph("both", 128, 256, k)
    # Staged operands, dense inputs and scales may rotate. The accumulator
    # and output are outside the K loop. Only NZ scratch has a second site.
    producers = (2 * (16 + 32) * 64 + 2 * 64) * 2
    epilogue = 16 * 64 * (4 + 2)
    nz_bytes = ((16 + 1) + (32 + 1)) * 64 * 2
    required = stages * producers + epilogue + (stages + peeled) * nz_bytes
    for limit in (required - 1, required):
        with patch.object(matmul, "vector_ub_capacity", return_value=limit):
            kernels = wrapper_kernels(offline_codegen(fn, args, target))
        if limit < required:
            assert len(kernels) > 1
        else:
            (source,) = kernels.values()
            for slot in (0, 1):
                assert source.count(f"T.dual_copy(pre{slot}_staged,") == 1 + peeled


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("k", [512, 513])
def test_strict_addmm_prologue_ub_budget(offline_codegen, k, target):
    from tilelang_compile_npu.lowering import matmul

    shapes = [(128, k), (256, k), (k,), (k,), (256,), (128, 256)]
    args = [torch.empty(shape, dtype=torch.bfloat16) for shape in shapes]
    # Both backends access at least 34,048 bytes after lowering. With K=512
    # counting only the static copy sites would allow fusion at 27,648 bytes.
    for limit in (28_000, 34_047, 64 * 1024):
        with (
            config.patch(emulate_precision_casts=True),
            patch.object(matmul, "vector_ub_capacity", return_value=limit),
        ):
            wrapper = offline_codegen(shifted_addmm, args, target)
        if limit < 34_048:
            assert len(wrapper_kernels(wrapper)) > 1
        else:
            source = check_extended_wrapper(wrapper, {0, 1})
            assert "T.Pipelined(8, num_stages=2)" in source


SHORT_M_CASES = [
    ("direct", 33, 128),
    ("relu", 33, 128),
    ("addmm", 33, 128),
    ("ordinary", 47, 129),
    # M=48 starts with a 16-row tile, too narrow for an FP32 LHS producer.
    ("addmm", 48, 128),
    ("addmm", 49, 129),
]


def short_m_graph(case, m, k):
    n = 1024
    if case == "ordinary":
        return extended_graph("add-contiguous", m, n, k)

    def shifted_mm(x, weight, a):
        product = (x + a) @ weight.T
        return product if case == "direct" else product.relu()

    shapes = [(m, k), (n, k), (k,)]
    if case == "addmm":
        shapes.extend([(k,), (n,), (m, n)])
    # Small integers keep both FP16 and FP32 comparisons exact.
    rng = torch.Generator().manual_seed(1714)
    dtype = torch.float16 if case == "addmm" else torch.float32
    args = tuple(torch.randint(-2, 3, s, generator=rng).to(dtype) for s in shapes)
    if case == "addmm":
        return shifted_addmm, args, {0, 1}
    return shifted_mm, args, {0}


@pytest.mark.parametrize("case,m,k", SHORT_M_CASES)
def test_short_m_prologue_source(case, m, k, offline_codegen):
    fn, args, slots = short_m_graph(case, m, k)
    with config.patch(emulate_precision_casts=True):
        ascend, pto = (
            check_extended_wrapper(offline_codegen(fn, args, target), slots)
            for target in ("ascend", "pto")
        )
    assert ascend == pto
    assert "T.alloc_l0a((64, 32)," in ascend
    copy = "T.copy(a_l1[:48, :], a_l0[:48, :])" if m <= 48 else "T.copy(a_l1, a_l0)"
    assert ascend.count(copy) == (2 if k % 32 else 1)
    if case == "direct":
        assert "T.gemm(a_l0[:48, :], b_l0, acc[:48, :]" in ascend
        assert "T.dual_copy(acc" not in ascend
    else:
        half = (m + 1) // 2
        assert f"T.gemm(a_l0[:{2 * half}, :], b_l0, acc[:{2 * half}, :]" in ascend
        assert f"T.dual_copy(acc[:{2 * half}, :], acc_ub[:{half}, :])" in ascend
    if case == "ordinary":
        assert "transpose_B=False" in ascend
    if case == "addmm":
        assert "T.gemm(ones_l0" in ascend


@pytest.mark.npu
@pytest.mark.parametrize("case,m,k", SHORT_M_CASES)
def test_compiled_short_m_prologue(case, m, k, tmp_path):
    with config.patch(emulate_precision_casts=True):
        check_compiled_prologue(*short_m_graph(case, m, k), tmp_path, repeat=False)


@pytest.mark.npu
@pytest.mark.parametrize(("case", "m", "n", "k"), EXTENDED_CASES)
def test_compiled_extended_prologue(case, m, n, k, tmp_path):
    check_compiled_prologue(*extended_graph(case, m, n, k), tmp_path, repeat=k >= 256)


def check_compiled_prologue(fn, cpu_args, slots, tmp_path, *, repeat):
    tlcn.install()

    def guarded(x):
        # Keep zero storage offset but poison the GM region after the input.
        buf = torch.full((x.numel() + 64,), float("nan"), dtype=x.dtype, device="npu")
        return buf[: x.numel()].view_as(x).copy_(x)

    args = tuple(guarded(arg) for arg in cpu_args)
    sources = []
    with config.patch(force_disable_caches=True), torch.inference_mode():
        expected = fn(*args)
        for target in ("ascend", "pto"):
            compiled = torch.compile(
                fn,
                fullgraph=True,
                options={
                    "npu_backend": "tilelang",
                    "tilelang_options": {"target": target},
                },
            )
            actual, (wrapper,) = run_and_get_code(compiled, *args)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            sources.append(check_extended_wrapper(wrapper, slots))
            if repeat:
                changed = (-args[0], *args[1:])
                for operands in (changed, args, changed):
                    torch.testing.assert_close(
                        compiled(*operands), fn(*operands), rtol=0, atol=0
                    )
            (tmp_path / f"{target}-wrapper.py").write_text(wrapper)
    assert sources[0] == sources[1]
