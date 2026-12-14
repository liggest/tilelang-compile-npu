"""Exercise both Vector stages in one native Inductor matmul group."""

import ast
from unittest.mock import patch

import pytest
import torch
from test_matmul_epilogue import lower_kernel_source, wrapper_kernels
from test_matmul_epilogue import offline_codegen as offline_codegen
from test_matmul_prologue import inputs
from torch._inductor import config
from torch._inductor.codecache import PyCodeCache
from torch._inductor.scheduler import Scheduler
from torch._inductor.utils import run_and_get_code

import tilelang_compile_npu as tlcn
from tilelang_compile_npu import compiler
from tilelang_compile_npu.lowering.matmul import TileLangMatmulBuffer
from tilelang_compile_npu.scheduling import TileLangScheduling


def rhs_composition(x, weight, scale, bias):
    return (torch.mm(x, (weight * scale).T) + bias).relu()


def lhs_composition(x, weight, scale, bias):
    return (torch.mm(x * scale, weight) + bias).relu()


def escape_rhs(x, weight, scale, bias):
    scaled = weight * scale
    return (torch.mm(x, scaled.T) + bias).relu(), scaled


def escape_mm(x, weight, scale, bias):
    mm = torch.mm(x, (weight * scale).T)
    return (mm + bias).relu(), mm


def unsupported_rhs(x, weight, scale, bias):
    return (torch.mm(x, (weight + scale.reshape(-1, 1)).T) + bias).relu()


def composition_inputs(dtype, side="rhs"):
    x, weight, scale = (arg.to(dtype) for arg in inputs(96))
    bias = (torch.arange(32) / 32 - 0.5).to(dtype)
    half_ulp = 2**-8 if dtype == torch.bfloat16 else 2**-11
    # Pre-GEMM rounding turns the first dot product into an exact zero.
    x[0, :2] = torch.tensor([-1.0, 1.0])
    weight[0, :2] = torch.tensor([1.5, 1.5 + 4 * half_ulp])
    scale[:2] = torch.tensor([1 + 2 * half_ulp, 1.0])
    bias[0] = 0
    # Post-GEMM rounding cancels the bias before ReLU at output [1, 1].
    x[1].zero_()
    x[1, 32:34] = 1
    weight[1, 32:34] = torch.tensor([1.0, half_ulp])
    scale[32:34] = 1
    bias[1] = -1
    if side == "lhs":
        return weight, x.T.contiguous(), scale, bias
    return x, weight, scale, bias


def check_rounding(args):
    x, weight, scale, bias = args
    dtype = x.dtype
    wide_rhs = weight.float() * scale.float()
    acc = x.float() @ wide_rhs.to(dtype).float().T
    rounded_mm = acc.to(dtype).float()
    expected = (rounded_mm + bias.float()).to(dtype).relu()
    torch.testing.assert_close(rhs_composition(*args), expected, rtol=0, atol=0)
    assert expected[0, 0] == expected[1, 1] == 0
    assert (x.float() @ wide_rhs.T)[0, 0] > 0
    assert (acc + bias.float())[1, 1] > 0
    return expected


def check_composed_wrapper(wrapper, dtype, side):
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
    assert len(launch.args) == 5
    (allocate,) = [node for node in calls if node.func.id.startswith("empty_strided")]
    assert ast.literal_eval(allocate.args[0]) == (32, 32)

    assert "T.MixedKernel(1)" in source
    assert "T.Pipelined(3, num_stages=1)" in source
    convert = f', "{str(dtype).removeprefix("torch.")}", mask=mask, sat=False)'
    l1 = "b_l1" if side == "rhs" else "a_l1"
    positions = (
        source.index("T.simd.vmul("),
        source.index(convert),
        source.index("T.simd.vsts("),
        source.index(f"T.dual_copy(pre{int(side == 'rhs')}_staged, {l1})"),
        source.index("T.gemm("),
        source.index("T.dual_copy(acc["),
        source.index(convert, source.index("T.dual_copy(acc[")),
        source.index("T.simd.vadd("),
        source.index("T.simd.vrelu("),
    )
    assert list(positions) == sorted(positions)
    assert "T.copy(acc[" not in source and "T.copy(acc," not in source
    return source


def check_target_lowering(source, target, tmp_path):
    code = lower_kernel_source(PyCodeCache.load(source).main, target)
    if target == "ascend":
        (tmp_path / "ascend.cpp").write_text(code)
        assert code.count("asc_copy_ub2l1(") == 2
        assert "asc_sync_intra_wait(PIPE_MTE1, 1)" in code
        assert "asc_sync_intra_wait(PIPE_MTE1, 17)" in code
        assert "asc_sync_intra_wait(PIPE_MTE3, 0)" in code
        assert "asc_mmad(" in code and "asc_copy_l0c2ub(" in code
        assert "asc_copy_l0c2gm(" not in code
    else:
        mlir = PyCodeCache.load(code).main_kernel.compile().mlir_text()
        (tmp_path / "pto.mlir").write_text(mlir)
        assert mlir.count("pto.mte_ub_l1 ") == 2
        assert "pto.wait_intra_block <PIPE_MTE1>, 1" in mlir
        assert "pto.wait_intra_block <PIPE_MTE1>, 17" in mlir
        assert "pto.wait_intra_block <PIPE_MTE3>, 0" in mlir
        assert "pto.mad " in mlir and "pto.mte_l0c_ub " in mlir
        assert "pto.mte_l0c_gm " not in mlir


@pytest.mark.parametrize("first", ["prologue", "epilogue"])
def test_matmul_composition_both_fusion_orders(
    first, offline_codegen, monkeypatch, tmp_path
):
    possible_fusions = Scheduler.get_possible_fusions
    # TorchNPU's fusion loop calls the backend directly.
    fuse = TileLangScheduling.fuse
    accepted = []

    def preferred_order(self, nodes, is_reorder_round):
        pairs = possible_fusions(self, nodes, is_reorder_round)
        slot = 1 if first == "prologue" else 0
        return sorted(pairs, key=lambda pair: not pair[slot].is_template())

    def record(self, node1, node2):
        result = fuse(self, node1, node2)
        if isinstance(result.get_template_node(), TileLangMatmulBuffer):
            pre, _, post = result.get_prologue_template_epilogue(
                list(result.get_nodes())
            )
            accepted.append((bool(pre), bool(post)))
        return result

    monkeypatch.setattr(Scheduler, "get_possible_fusions", preferred_order)
    monkeypatch.setattr(TileLangScheduling, "fuse", record)
    dtype = torch.bfloat16
    args = composition_inputs(dtype)
    check_rounding(args)

    sources = []
    for target in ("ascend", "pto"):
        accepted.clear()
        wrapper = offline_codegen(rhs_composition, args, target)
        assert accepted, "expected at least one TileLang matmul fusion"
        assert accepted[0] == (first == "prologue", first == "epilogue")
        assert accepted[-1] == (True, True)
        (tmp_path / f"{target}-wrapper.py").write_text(wrapper)
        source = check_composed_wrapper(wrapper, dtype, "rhs")
        sources.append(source)
        check_target_lowering(source, target, tmp_path)
    assert sources[0] == sources[1]


@pytest.mark.parametrize(
    ("side", "dtype"),
    [("lhs", torch.bfloat16), ("lhs", torch.float16), ("rhs", torch.float16)],
)
def test_matmul_composition_input_slot_and_dtype(
    side, dtype, offline_codegen, tmp_path
):
    fn = lhs_composition if side == "lhs" else rhs_composition
    args = composition_inputs(dtype, side)
    if side == "rhs":
        check_rounding(args)
    sources = []
    for target in ("ascend", "pto"):
        wrapper = offline_codegen(fn, args, target)
        source = check_composed_wrapper(wrapper, dtype, side)
        sources.append(source)
        check_target_lowering(source, target, tmp_path)
    assert sources[0] == sources[1]


@pytest.mark.parametrize(
    ("fn", "prologue", "epilogue", "fused"),
    [
        (rhs_composition, False, True, "epilogue"),
        (rhs_composition, True, False, "prologue"),
        (rhs_composition, False, False, None),
        (escape_rhs, True, True, "epilogue"),
        (escape_mm, True, True, "prologue"),
        (unsupported_rhs, True, True, "epilogue"),
    ],
)
def test_matmul_composition_split(fn, prologue, epilogue, fused, offline_codegen):
    dtype = torch.bfloat16
    args = composition_inputs(dtype)
    if fn is unsupported_rhs:
        x, weight, scale, bias = args
        args = (x, weight, scale[: weight.shape[0]].clone(), bias)
    with config.patch(prologue_fusion=prologue, epilogue_fusion=epilogue):
        wrapper = offline_codegen(fn, args, "ascend")
    sources = tuple(wrapper_kernels(wrapper).values())
    assert len(sources) == (2 if fused else 3)
    (cube,) = [source for source in sources if "T.gemm(" in source]
    assert ("T.MixedKernel(" in cube) == bool(fused)
    assert ("T.dual_copy(pre1_staged, b_l1)" in cube) == (fused == "prologue")
    assert ("T.dual_copy(acc[" in cube) == (fused == "epilogue")


@pytest.mark.parametrize("transpose", [True, False])
def test_matmul_aliased_input_slots(transpose, offline_codegen):
    def graph(value):
        rhs = value.T if transpose else value.view(96, 32)
        return torch.mm(value, rhs)

    value = torch.empty((32, 96), dtype=torch.bfloat16)
    wrapper = offline_codegen(graph, (value,), "ascend")
    ((kernel, source),) = wrapper_kernels(wrapper).items()
    main = ast.parse(source).body[-1]
    lhs, rhs, _ = main.args.args
    assert ast.literal_eval(lhs.annotation.args[0]) == (32, 96)
    assert ast.literal_eval(rhs.annotation.args[0]) == (
        (32, 96) if transpose else (96, 32)
    )
    (launch,) = [
        node
        for node in ast.walk(ast.parse(wrapper))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == kernel
    ]
    assert len(launch.args) == 3
    lhs, rhs, _ = launch.args
    assert isinstance(lhs, ast.Name)
    if transpose:
        assert isinstance(rhs, ast.Name) and rhs.id == lhs.id
    else:
        assert ast.unparse(rhs) == f"reinterpret_tensor({lhs.id}, (96, 32), (32, 1), 0)"


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    ("side", "dtype"),
    [
        ("rhs", torch.bfloat16),
        ("lhs", torch.bfloat16),
        ("rhs", torch.float16),
        ("lhs", torch.float16),
    ],
)
def test_compiled_matmul_composition(side, dtype, target, monkeypatch, tmp_path):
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

    cpu_args = composition_inputs(dtype, side)
    fn = rhs_composition if side == "rhs" else lhs_composition
    expected = check_rounding(cpu_args) if side == "rhs" else fn(*cpu_args)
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
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    ((source, launch_args),) = launches
    assert source == check_composed_wrapper(wrapper, dtype, side)
    assert launch_args[-1] is actual
    assert {arg.data_ptr() for arg in launch_args[:-1]} == {
        arg.data_ptr() for arg in args
    }
