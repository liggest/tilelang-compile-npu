"""Native TemplateBuffer fusion, generated source and NPU matmul epilogues."""

import ast
import re
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch._inductor import config
from torch._inductor.codecache import PyCodeCache
from torch._inductor.debug import DebugContext
from torch._inductor.decomposition import select_decomp_table
from torch._inductor.fx_passes.post_grad import post_grad_passes
from torch._inductor.graph import GraphLowering
from torch._inductor.utils import run_and_get_code
from torch._inductor.virtualized import V
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

import tilelang_compile_npu as tlcn
from tilelang_compile_npu import compiler


def add_bias(x, weight, bias):
    return torch.mm(x, weight.t()) + bias


def relu_bias(x, weight, bias):
    return add_bias(x, weight, bias).relu()


def escape_mm(x, weight, bias):
    mm = torch.mm(x, weight.t())
    return mm, (mm + bias).relu()


def relu_residual(x, weight, residual):
    return (torch.mm(x, weight.t()) + residual).relu()


def scale_rows(x, weight, scale):
    return torch.mm(x, weight.t()) * scale


def combined_operands(x, weight, pre_scale, residual, bias, row_scale):
    mm = torch.mm(x, (weight * pre_scale).t())
    return (mm + residual + bias).relu() * row_scale


def escape_residual(x, weight, residual):
    mm = torch.mm(x, weight.t())
    return mm, (mm + residual).relu()


def inputs(m, n, dtype):
    half_ulp = 2**-8 if dtype == torch.bfloat16 else 2**-11
    col = torch.arange(n)
    x = torch.zeros((m, 64), dtype=dtype)
    x[:, :2] = 1
    x[:, 32] = torch.arange(m) / 8
    weight = torch.zeros((n, 64), dtype=dtype)
    weight[:, 0] = (col % 8 - 2) / 2
    weight[:, 1] = half_ulp
    weight[:, 32] = (col // 8 + 1) / 8
    bias = ((col % 7 - 3) / 4).to(dtype)
    # The first column is a positive tie at one. Its rounded matmul value
    # cancels the bias, whereas adding to the accumulator leaves half an ULP.
    weight[0, 0], weight[0, 32], bias[0] = 1, 0, -1
    return x, weight, bias


FUSED_CASES = [
    (relu_bias, m, 64, dtype)
    for dtype in (torch.bfloat16, torch.float16)
    for m in (32, 13, 1)
] + [
    (add_bias, 13, 64, torch.bfloat16),
    (relu_bias, 2, 64, torch.bfloat16),
    (relu_bias, 13, 48, torch.bfloat16),
]


def case_id(case):
    fn, m, n, dtype = case
    return f"{fn.__name__}-m{m}-n{n}-{str(dtype).removeprefix('torch.')}"


@pytest.fixture
def offline_codegen(monkeypatch):
    from torch._inductor.runtime.hints import DeviceProperties
    from torch_npu.npu import _backends
    from torch_npu.utils._dynamo import _NpuBackendScope
    from torch_npu.utils._dynamo_device import NpuInterface

    tlcn.install()
    props = SimpleNamespace(
        name="Ascend950DT",
        cube_core_num=28,
        vector_core_num=56,
        L2_cache_size=112 << 20,
    )

    def forbidden(*args, **kwargs):
        pytest.fail("Source-only test attempted real NPU initialization")

    monkeypatch.setattr(torch.npu, "_lazy_init", forbidden)
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    monkeypatch.setattr(torch.npu, "get_device_properties", lambda device=None: props)
    monkeypatch.setattr(NpuInterface, "current_device", staticmethod(lambda: 0))
    monkeypatch.setattr(
        NpuInterface.Worker,
        "get_device_properties",
        staticmethod(lambda device=None: props),
    )
    monkeypatch.setattr(_backends, "get_soc_version", lambda: 260)

    # Without Triton-Ascend, Inductor's reduction planner queries the cached
    # DeviceProperties factory directly. Keep fake NPU data out of its cache.
    create = DeviceProperties.create

    def device_properties(device):
        if device.type != "npu":
            return create(device)
        return DeviceProperties(
            type=device.type,
            index=device.index,
            multi_processor_count=props.vector_core_num,
            cc=props.name,
        )

    monkeypatch.setattr(DeviceProperties, "create", staticmethod(device_properties))

    def codegen(fn, args, target, *, pattern_matcher=True):
        mode = FakeTensorMode()
        fake = [
            FakeTensor(
                mode, torch.empty_like(arg, device="meta"), torch.device("npu:0")
            )
            for arg in args
        ]
        with (
            _NpuBackendScope("tilelang"),
            DebugContext(),
            torch.inference_mode(),
            mode,
            V.set_fake_mode(mode),
            config.patch(
                tilelang_options={"target": target},
                cpp_wrapper=False,
                pattern_matcher=pattern_matcher,
            ),
        ):
            gm = make_fx(
                fn, decomposition_table=select_decomp_table(), tracing_mode="fake"
            )(*fake)
            post_grad_passes(gm, is_inference=True)
            graph = GraphLowering(gm, fake, is_inference=True)
            with V.set_graph_handler(graph):
                graph.run(*fake)
                wrapper, _ = graph.codegen()
        return wrapper.value

    return codegen


def wrapper_kernels(wrapper):
    tree = ast.parse(wrapper)
    return {
        node.targets[0].id: ast.literal_eval(node.value.args[0])
        for node in tree.body
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "_tlcn_compile_kernel"
        )
    }


def check_fused_wrapper(wrapper, fn, case):
    _, m, n, dtype = case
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
    assert len([node for node in calls if node.func.id == kernel]) == 1
    assert (
        len([node for node in calls if node.func.id.startswith("empty_strided")]) == 1
    )
    assert all(
        node.id != "buf0" for node in ast.walk(call) if isinstance(node, ast.Name)
    )
    assert "T.MixedKernel(" in source and "T.dual_copy(" in source
    assert "T.copy(acc[" not in source
    assert source.count("T.simd.vrelu(") == int(fn is relu_bias)
    assert len(ast.parse(source).body[-1].args.args) == 4
    dtype_name = str(dtype).removeprefix("torch.")
    round_mm = source.index(f', "{dtype_name}", mask=mask, sat=False)')
    add = source.index("T.simd.vadd(")
    assert round_mm < add
    assert f'T.Tensor({(m, n)}, "{dtype_name}")' in source
    if m < 16:
        assert f"T.fill(a_l1[{m}:16, :], 0)" in source
        assert f"T.dual_copy(acc[:{2 * ((m + 1) // 2)}, :]" in source
    if m % 2 == 0:
        assert "if sid ==" not in source
        assert re.search(r"out_row = row \+ \d+ \* sid", source)
    else:
        assert "if sid == 0:" in source
        assert ("if sid == 1:" in source) == (m > 1)
    return source


@pytest.mark.parametrize(
    "m, capacity, expected",
    [
        (32, 4097, 0),
        (32, 4096, 4),
        (32, 4095, 4),
        (32, None, 4),
        (13, 1665, 0),
        (1, 129, 0),
    ],
)
def test_matmul_store_capacity(offline_codegen, m, capacity, expected):
    # Each logical BF16 row occupies 128 bytes, regardless of tile padding or sid.
    props = torch.npu.get_device_properties(0)
    if capacity is None:
        del props.L2_cache_size
    else:
        props.L2_cache_size = capacity
    args = inputs(m, 64, torch.bfloat16)
    for target in ("ascend", "pto"):
        wrapper = offline_codegen(relu_bias, args, target)
        (source,) = wrapper_kernels(wrapper).values()
        stores = [
            line
            for line in source.splitlines()
            if "T.copy(" in line and "[out_row:" in line
        ]
        assert len(stores) == (2 if m > 1 and m % 2 else 1)
        assert all(line.endswith(f"l2_cache_ctrl={expected})") for line in stores)
        assert source.count("l2_cache_ctrl=") == len(stores)


def lower_kernel_source(program, target):
    import tilelang
    from tilelang.ascend.target import normalize_ascend_target, normalize_pto_target

    context = normalize_ascend_target(target) or normalize_pto_target(target)
    with context:
        return tilelang.lower(
            program,
            target=context,
            enable_host_codegen=False,
            enable_device_compile=False,
        ).kernel_source


@pytest.mark.parametrize(
    "case", ["gelu", "residual", "scaled", "short", "small", "few_rounds"]
)
def test_pair_rows_only_for_independent_nontrivial_work(offline_codegen, case):
    x, w = torch.empty(1024, 64), torch.empty(2048, 64)
    if case == "gelu":

        def fn(x, w):
            return torch.nn.functional.gelu(x @ w.T)

        args = (x, w)
    elif case == "residual":

        def fn(x, w, residual):
            return x @ w.T + residual

        args = (x, w, torch.empty(1024, 2048))
    elif case == "scaled":

        def fn(x, w, scale):
            return torch.sigmoid(x @ w.T) * scale

        args = (x, w, torch.empty(1024, 1))
    else:

        def fn(x, w, bias):
            value = x @ w.T + bias
            return value.sigmoid() if case == "small" else value.relu()

        if case == "small":
            x, w = torch.empty(16, 64), torch.empty(64, 64)
        elif case == "few_rounds":
            x, w = torch.empty(256, 128), torch.empty(256, 128)
        args = (x, w, torch.empty(w.shape[0]))
    sources = []
    for target in ("ascend", "pto"):
        (source,) = wrapper_kernels(offline_codegen(fn, args, target)).values()
        sources.append(source)
        assert "T.dual_copy(acc" in source
        assert ("for lane in T.unroll(2):" in source) == (case == "gelu")
        if case in ("residual", "scaled", "small", "few_rounds"):
            assert source.index("for vector in T.serial(") < source.index(
                "mask = T.simd.update_mask("
            )
        if case == "short":
            assert source.index("T.simd.vld(") < source.index("for vector in T.serial(")
    assert sources[0] == sources[1]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("transpose_rhs", [False, True])
@pytest.mark.parametrize("m,full_rounds", [(320, 2), (352, 3), (448, 4)])
def test_single_segment_row_optimization_threshold(
    offline_codegen, dtype, transpose_rhs, m, full_rounds
):
    def fn(x, weight, bias):
        rhs = weight.T if transpose_rhs else weight
        return torch.sigmoid(x @ rhs + bias)

    # At 88 tiles only 4 of 28 cores get a fourth tile. At 112 all do.
    shape = (256, 128) if transpose_rhs else (128, 256)
    args = [torch.empty(s, dtype=dtype) for s in ((m, 128), shape, (256,))]
    sources = []
    with config.patch(emulate_precision_casts=True):
        for target in ("ascend", "pto"):
            (source,) = wrapper_kernels(offline_codegen(fn, args, target)).values()
            sources.append(source)
            assert "T.MixedKernel(28)" in source
            assert "acc = T.alloc_l0c((32, 32)," in source
            assert ("for lane in T.unroll(2):" in source) == (full_rounds == 4)
            post = source.split("acc_flat = T.reshape(acc_ub")[1]
            assert (post.index("T.simd.vld(") < post.index("for ")) == (
                full_rounds == 4
            )
            assert (post.index("mask = T.simd.update_mask(") < post.index("for ")) == (
                full_rounds == 4
            )
    assert sources[0] == sources[1]


@pytest.mark.parametrize(
    "m,n,pair", [(50, 3136, False), (51, 3136, True), (51, 3072, False)]
)
def test_segment_row_pair_requires_even_count_and_static_width(
    offline_codegen, m, n, pair
):
    def fn(x, weight, bias):
        return torch.sigmoid(x @ weight.T + bias)

    args = [torch.empty(shape) for shape in ((m, 768), (n, 768), (n,))]
    sources = []
    for target in ("ascend", "pto"):
        (source,) = wrapper_kernels(offline_codegen(fn, args, target)).values()
        sources.append(source)
        # Two segments, 25 or 26 rows per Vector subcore. At N=3072 the
        # last tile needs a dynamic 48-column mask even with an even row count.
        assert "acc = T.alloc_l0c((64, 112)," in source
        segment = source.split("segment_col = segment * 64")[1]
        assert segment.index("T.simd.vld(") < segment.index("for ")
        assert ("for lane in T.unroll(2):" in segment) == pair
    assert sources[0] == sources[1]


def scaled_outputs(a, weight, bias, residual, scale):
    product = torch.addmm(bias, a, weight.T, alpha=1.5, beta=-0.5)
    result = product + residual
    return result, result.relu() * scale


def scaled_inputs(m, n, dtype):
    shapes = [(m, 768), (n, 768), (n,), (m, n), (m, 1)]
    rng = torch.Generator().manual_seed(73)
    return tuple(torch.randint(-1, 2, s, generator=rng).to(dtype) for s in shapes)


@pytest.mark.parametrize(
    "m,n,dtype,tm,tn",
    [
        (50, 1344, torch.float32, 64, 48),
        (65, 640, torch.bfloat16, 48, 48),
        (68, 768, torch.float32, 48, 64),
        (97, 688, torch.float32, 48, 80),
        (129, 768, torch.float32, 48, 96),
        (50, 3072, torch.float32, 64, 112),
        (50, 3072, torch.float16, 64, 112),
    ],
)
def test_segmented_epilogue(offline_codegen, monkeypatch, m, n, dtype, tm, tn):
    import tilelang

    def lower_only(program, *, target, **kwargs):
        return lower_kernel_source(program, target)

    monkeypatch.setattr(tilelang, "compile", lower_only)
    args = scaled_inputs(m, n, dtype)
    sources = []
    for target in ("ascend", "pto"):
        wrapper = offline_codegen(scaled_outputs, args, target)
        (source,) = wrapper_kernels(wrapper).values()
        sources.append(source)
        assert f"acc = T.alloc_l0c(({tm}, {tn})," in source
        half = (min(m, tm) + 1) // 2
        # The scale is broadcast separately for each row.
        assert f"for vector in T.serial({half}):" in source
        assert "for lane in T.unroll(" not in source
        padded = half + int(tn % 64 != 0)
        assert f"acc_ub = T.alloc_shared(({padded}, {tn})," in source
        assert f"arg3_ub = T.alloc_shared(({padded}, {tn})," in source
        assert source.count("l2_cache_ctrl=0") == 2
        if n % tn:
            assert "col:col + valid_n], " in source
            assert "[:valid_n])" in source
            rows = "valid_rows" if m > tm else str(half)
            assert f"arg3_ub[:{rows}, :valid_n]" in source
            assert source.count("col:col + valid_n], l2_cache_ctrl=0") == 2
        if tn > 64:
            width = "valid_n" if n % tn else str(tn)
            segments = "(valid_n + 63) // 64" if n % tn else "2"
            assert f"for segment in T.serial({segments})" in source
            assert f"offset = vector * {tn} + segment_col" in source
            assert f"T.simd.update_mask(T.min(64, {width} - segment_col), 32)" in source
            bias = "arg2_ub" if dtype == torch.float32 else "bias_ub"
            assert f"{bias} = T.alloc_shared((128,)" in source
            assert f"{bias}[segment_col]" in source
            segment = source.split("segment_col = segment * 64")[1]
            assert (
                segment.index("mask = T.simd.update_mask(")
                < segment.index(f"T.simd.vld({bias}[segment_col]")
                < segment.index("for ")
                < segment.index("T.simd.vld(acc_flat[offset])")
            )
            assert "arg3_ub[vector, segment_col]" in source
            if dtype == torch.float32:
                assert source.count("[vector, segment_col],") == 2
            else:
                assert source.count('mask, "PK_B32")') == 2
        if dtype != torch.float32:
            assert "T.simd.vaxpy(" in source and '"UNPK_B16"' in source
        if dtype == torch.bfloat16:
            # The last M tile has only 17 valid rows. AIV1 still participates.
            assert source.index("T.dual_copy(acc") < source.index("if valid_rows > 0:")
        code = compiler.compile_kernel(source, target=target)
        if target == "ascend":
            assert "asc_copy_l0c2ub" in code and "asc_copy_ub2gm_align" in code
        else:
            mlir = PyCodeCache.load(code).main_kernel.compile().mlir_text()
            assert "pto.mte_l0c_ub " in mlir and "pto.mte_ub_gm " in mlir
            assert "dst_mode(split_m), nz2nd" in mlir
    assert sources[0] == sources[1]


def test_two_column_tiles_with_ordinary_rhs(offline_codegen, monkeypatch):
    from tilelang_compile_npu.codegen import matmul_tiling

    def force_tile(plan, **kwargs):
        return replace(plan, tile_m=64, tile_n=64, tile_k=64)

    def graph(a, b, bias, residual, scale):
        return scaled_outputs(a, b.T, bias, residual, scale)

    monkeypatch.setattr(matmul_tiling, "_plan_output_tiles", force_tile)
    a, weight, *args = scaled_inputs(65, 96, torch.float32)
    for target in ("ascend", "pto"):
        wrapper = offline_codegen(graph, (a, weight.T.contiguous(), *args), target)
        (source,) = wrapper_kernels(wrapper).values()
        assert "valid_n = T.min(96 - col, 64)" in source
        assert "b_l1[:valid_n, :], transpose=True" in source
        assert "T.simd.update_mask(valid_n, 32)" in source
        assert "arg3_ub[:valid_rows, :valid_n]" in source
        assert source.count("col:col + valid_n], l2_cache_ctrl=0") == 2
        lower_kernel_source(PyCodeCache.load(source).main, target)


@pytest.mark.parametrize("tn,n", [(96, 192), (112, 160), (128, 256)])
def test_wide_packed_epilogue_with_compatible_nz_pitch(
    offline_codegen, monkeypatch, tn, n
):
    from tilelang_compile_npu.codegen import matmul_tiling

    # Isolate the SIMD path from the search's 64-row cap and the PTO pitch check.
    def force_tile(plan, **kwargs):
        return replace(plan, tile_m=tn, tile_n=tn, tile_k=64)

    monkeypatch.setattr(matmul_tiling, "_plan_output_tiles", force_tile)
    args = scaled_inputs(tn, n, torch.float16)
    for target in ("ascend", "pto"):
        (source,) = wrapper_kernels(
            offline_codegen(scaled_outputs, args, target)
        ).values()
        assert "T.simd.vaxpy(" in source
        assert 'T.simd.vld(bias_ub[segment_col], "UNPK_B16")' in source
        assert 'T.simd.vld(arg3_ub[vector, segment_col], "UNPK_B16")' in source
        assert source.count('mask, "PK_B32")') == 2
        if n % tn == 0:
            assert "for segment in T.serial(2):" in source
        code = lower_kernel_source(PyCodeCache.load(source).main, target)
        if target == "pto":
            mlir = PyCodeCache.load(code).main_kernel.compile().mlir_text()
            assert "pto.mte_l0c_ub " in mlir


def test_epilogue_budget_includes_padding_and_each_live_output(offline_codegen):
    from tilelang_compile_npu.lowering import matmul

    args = scaled_inputs(50, 1344, torch.float32)
    # Two padded inputs, two outputs, bias and row scale (32-byte aligned).
    required = (2 * 26 * 48 + 2 * 25 * 48 + 64 + 56) * 4
    for limit, fused in [(required, True), (required - 1, False)]:
        with patch.object(matmul, "vector_ub_capacity", return_value=limit) as query:
            wrapper = offline_codegen(scaled_outputs, args, "ascend")
        query.assert_called_once_with("Ascend950DT")
        assert (len(wrapper_kernels(wrapper)) == 1) == fused


def test_pure_cube_does_not_query_ub_capacity(offline_codegen):
    from tilelang_compile_npu.lowering import matmul

    args = torch.empty(32, 64), torch.empty(64, 32)
    with patch.object(matmul, "vector_ub_capacity") as query:
        wrapper = offline_codegen(torch.mm, args, "ascend")
    assert "T.gemm(" in wrapper
    query.assert_not_called()


@pytest.mark.parametrize("case", FUSED_CASES, ids=case_id)
def test_matmul_epilogue_source(case, offline_codegen, monkeypatch, tmp_path):
    import tilelang

    fn, m, n, dtype = case
    args = inputs(m, n, dtype)
    a, weight, bias = args
    raw = a.float() @ weight.float().t()
    expected = ((raw.to(dtype)).float() + bias.float()).to(dtype)
    unrounded = (raw + bias.float()).to(dtype)
    if fn is relu_bias:
        expected, unrounded = expected.relu(), unrounded.relu()
    torch.testing.assert_close(fn(*args), expected, rtol=0, atol=0)
    assert torch.all(expected[:, 0] == 0) and torch.all(unrounded[:, 0] > 0)

    def lower_source(program, *, target, out_idx, execution_backend):
        assert out_idx is None and execution_backend == "tvm_ffi"
        buffers = [program.buffer_map[param] for param in program.params]
        assert [tuple(map(int, buf.shape)) for buf in buffers] == [
            (m, 64),
            (n, 64),
            (n,),
            (m, n),
        ]
        assert [str(buf.dtype) for buf in buffers] == [
            str(dtype).removeprefix("torch.")
        ] * 4
        return lower_kernel_source(program, target)

    monkeypatch.setattr(tilelang, "compile", lower_source)
    sources = []
    for target in ("ascend", "pto"):
        wrapper = offline_codegen(fn, args, target, pattern_matcher=fn is not add_bias)
        (tmp_path / f"{target}-wrapper.py").write_text(wrapper)
        source = check_fused_wrapper(wrapper, fn, case)
        sources.append(source)
        code = compiler.compile_kernel(source, target=target)
        if target == "ascend":
            (tmp_path / "ascend.cpp").write_text(code)
            assert "asc_mmad" in code and "asc_copy_l0c2ub" in code
            assert "asc_copy_l0c2gm" not in code
        else:
            (tmp_path / "pto.py").write_text(code)
            mlir = PyCodeCache.load(code).main_kernel.compile().mlir_text()
            (tmp_path / "pto.mlir").write_text(mlir)
            assert "pto.mad " in mlir and "pto.mte_l0c_ub " in mlir
            assert "pto.mte_l0c_gm " not in mlir
    assert sources[0] == sources[1]
    (tmp_path / "frontend.py").write_text(sources[0])


@pytest.mark.parametrize("activation", [torch.relu, torch.sigmoid])
def test_matmul_name_includes_bias_and_activation(activation, offline_codegen):
    def fn(x, weight, bias):
        return activation(torch.mm(x, weight.t()) + bias)

    args = tuple(torch.empty(shape) for shape in ((256, 64), (16, 64), (16,)))
    wrapper = offline_codegen(fn, args, "ascend", pattern_matcher=False)
    (name,) = wrapper_kernels(wrapper)
    assert name.startswith(f"tl_mm_add_{activation.__name__}_")
    assert f"# TileLang compute: mm, add, {activation.__name__}\n" in wrapper


@pytest.mark.parametrize("n,k,tn,stages", [(3072, 1024, 128, 2), (1024, 3072, 80, 3)])
def test_bf16_projection_with_leading_singleton(offline_codegen, n, k, tn, stages):
    def graph(x, weight, residual):
        return torch.nn.functional.linear(x, weight) + residual

    args = tuple(
        torch.empty(shape, dtype=torch.bfloat16)
        for shape in ((1, 128, k), (n, k), (1, 128, n))
    )
    sources = []
    with config.patch(emulate_precision_casts=True):
        for target in ("ascend", "pto"):
            wrapper = offline_codegen(graph, args, target)
            (source,) = wrapper_kernels(wrapper).values()
            assert f"acc = T.alloc_l0c((64, {tn})," in source
            assert f"T.Pipelined({k // 128}, num_stages={stages})" in source
            assert "T.dual_copy(acc" in source and "T.simd.vadd(" in source
            assert ("valid_n" in source) == (n % tn != 0)
            sources.append(source)
    assert sources[0] == sources[1]


@pytest.mark.parametrize("m,n,k,tile", [(512, 512, 512, 64), (32, 928, 32, 32)])
def test_matmul_epilogue_partial_round_source(m, n, k, tile, offline_codegen):
    dtype = torch.bfloat16
    args = tuple(torch.empty(shape, dtype=dtype) for shape in ((m, k), (n, k), (n,)))
    sources = []
    for target in ("ascend", "pto"):
        wrapper = offline_codegen(relu_bias, args, target)
        source = check_fused_wrapper(wrapper, relu_bias, (relu_bias, m, n, dtype))
        sources.append(source)
        # The searched and default output grids both end in a partial round.
        assert f"acc = T.alloc_l0c(({tile}, {tile})," in source
        tiles = (m // tile) * (n // tile)
        assert "T.MixedKernel(28)" in source
        assert f"T.serial(({tiles + 27} - bx) // 28)" in source
        assert "if tile <" not in source
        code = lower_kernel_source(PyCodeCache.load(source).main, target)
        if target == "ascend":
            assert code.count("asc_copy_ub2gm_align(") == 2
        else:
            mlir = PyCodeCache.load(code).main_kernel.compile().mlir_text()
            assert mlir.count("pto.mte_ub_gm ") == 2
    assert sources[0] == sources[1]


@pytest.mark.parametrize("fn", [escape_mm, escape_residual])
def test_matmul_epilogue_fusion_boundary(fn, offline_codegen):
    x, weight, bias = inputs(13, 64, torch.bfloat16)
    if fn is escape_residual:
        bias = bias.expand_as(x).contiguous()
    wrapper = offline_codegen(fn, (x, weight, bias), "ascend")
    sources = list(wrapper_kernels(wrapper).values())
    assert len(sources) == 2
    assert "T.gemm(" in sources[0] and "T.copy(acc[" in sources[0]
    assert "T.SimdVF(" in sources[1]
    assert all("T.MixedKernel(" not in source for source in sources)


@pytest.fixture(
    params=[
        pytest.param((relu_residual, 13, 48, torch.bfloat16), id="residual-odd-n48"),
        pytest.param((relu_residual, 1, 64, torch.float16), id="residual-single-row"),
        pytest.param((relu_residual, 64, 96, torch.float16), id="residual-multi-tile"),
        pytest.param((scale_rows, 13, 64, torch.bfloat16), id="scale-odd"),
        pytest.param((scale_rows, 1, 48, torch.float16), id="scale-single-row"),
        pytest.param(
            (scale_rows, 32, 64, torch.bfloat16, torch.float32), id="scale-fp32"
        ),
        pytest.param((combined_operands, 32, 32, torch.bfloat16), id="combined-bf16"),
        pytest.param((combined_operands, 32, 32, torch.float16), id="combined-fp16"),
    ]
)
def operand_case(request):
    fn, m, n, dtype, *scale_dtype = request.param
    x, weight, bias = inputs(m, n, dtype)
    row = torch.arange(m).unsqueeze(1)
    col = torch.arange(n)
    residual = ((row % 3 - col % 5) / 8).to(dtype)
    residual[:, 0] = -1
    scale = ((row % 13 - 6) / 8).to(scale_dtype[0] if scale_dtype else dtype)
    if fn is relu_residual:
        return fn, (x, weight, residual)
    if fn is scale_rows:
        return fn, (x, weight, scale)
    pre_scale = ((torch.arange(x.shape[-1]) % 3 + 3) / 4).to(dtype)
    pre_scale[:2] = 1
    bias[0] = 0
    return fn, (x, weight, pre_scale, residual, bias, scale)


def check_operand_wrapper(wrapper, fn, args):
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
    assert len(launch.args) == len(args) + 1
    (allocate,) = [node for node in calls if node.func.id.startswith("empty_strided")]
    expected = (args[0].shape[0], args[1].shape[0])
    assert ast.literal_eval(allocate.args[0]) == expected
    assert source.count("T.MixedKernel(") == 1
    assert source.count("T.gemm(") == 1
    assert "T.dual_copy(acc[" in source
    assert "T.copy(acc[" not in source
    post = source[source.index("T.dual_copy(acc[") :]
    assert "T.fill(" not in post
    dtype = str(args[0].dtype).removeprefix("torch.")
    first_op = "T.simd.vmul(" if fn is scale_rows else "T.simd.vadd("
    assert post.index(f', "{dtype}", mask=mask, sat=False)') < post.index(first_op)
    parameters = ast.parse(source).body[-1].args.args
    assert Counter(
        ast.literal_eval(param.annotation.args[0]) for param in parameters[:-1]
    ) == Counter(tuple(arg.shape) for arg in args)
    if fn is not scale_rows:
        assert "T.simd.vadd(" in source and "T.simd.vrelu(" in source
    if fn is not relu_residual:
        assert "T.simd.vmul(" in source
        dist = "BRC_B32" if args[-1].dtype == torch.float32 else "BRC_B16"
        assert f', "{dist}")' in source
    if fn is combined_operands:
        assert "T.dual_copy(pre1_staged, b_l1)" in source
    return source


def test_matmul_epilogue_operands_source(operand_case, offline_codegen, tmp_path):
    fn, args = operand_case
    sources = []
    for target in ("ascend", "pto"):
        wrapper = offline_codegen(fn, args, target)
        (tmp_path / f"{target}-wrapper.py").write_text(wrapper)
        source = check_operand_wrapper(wrapper, fn, args)
        code = lower_kernel_source(PyCodeCache.load(source).main, target)
        if target == "ascend":
            assert "asc_mmad" in code and "asc_copy_l0c2ub" in code
        else:
            mlir = PyCodeCache.load(code).main_kernel.compile().mlir_text()
            assert "pto.mad " in mlir and "pto.mte_l0c_ub " in mlir
        sources.append(source)
    assert sources[0] == sources[1]
    (tmp_path / "frontend.py").write_text(sources[0])


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_compiled_matmul_epilogue_operands(operand_case, target, monkeypatch, tmp_path):
    fn, cpu_args = operand_case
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

    options = {"npu_backend": "tilelang", "tilelang_options": {"target": target}}
    with config.patch(force_disable_caches=True), torch.inference_mode():
        args = tuple(arg.to("npu:0") for arg in cpu_args)
        expected = fn(*args)
        if fn is combined_operands:
            x, weight, pre_scale, residual, bias, scale = args
            mm = torch.mm(x, (weight * pre_scale).t())
            # Inductor keeps inlined pointwise arithmetic in FP32 after mm rounds.
            expected = (
                (mm.float() + residual.float() + bias.float()).relu() * scale.float()
            ).to(x.dtype)
        compiled = torch.compile(fn, fullgraph=True, dynamic=False, options=options)
        with patch.object(compiler, "compile_kernel", side_effect=observe):
            actual, (wrapper,) = run_and_get_code(compiled, *args)
        (tmp_path / "wrapper.py").write_text(wrapper)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    ((source, launch_args),) = launches
    assert source == check_operand_wrapper(wrapper, fn, cpu_args)
    assert launch_args[-1] is actual
    assert {arg.data_ptr() for arg in launch_args[:-1]} == {
        arg.data_ptr() for arg in args
    }
    assert actual.is_contiguous()
    (tmp_path / "frontend.py").write_text(source)


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    "case", [*FUSED_CASES, (escape_mm, 13, 64, torch.bfloat16)], ids=case_id
)
def test_compiled_matmul_epilogue(case, target, monkeypatch, tmp_path):
    fn, m, n, dtype = case
    tlcn.install()
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    actual_compile = compiler.compile_kernel
    launches = []
    sources = []

    def observe(source, *compile_args, **options):
        (tmp_path / f"kernel_{len(sources)}.py").write_text(source)
        sources.append(source)
        kernel = actual_compile(source, *compile_args, **options)

        def launch(*args):
            launches.append((source, args))
            return kernel(*args)

        return launch

    with config.patch(force_disable_caches=True), torch.inference_mode():
        args = tuple(arg.to("npu:0") for arg in inputs(m, n, dtype))
        expected = fn(*args)
        options = {"npu_backend": "tilelang", "tilelang_options": {"target": target}}
        # The default post-grad rewrite folds a returned mm + bias into
        # addmm. Keep the explicit rounding boundary in this test.
        if fn is add_bias:
            options["pattern_matcher"] = False
        compiled = torch.compile(
            fn,
            backend="inductor",
            options=options,
            dynamic=False,
            fullgraph=True,
        )
        with patch.object(compiler, "compile_kernel", side_effect=observe):
            actual, (wrapper,) = run_and_get_code(compiled, *args)
        (tmp_path / "wrapper.py").write_text(wrapper)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    if fn is escape_mm:
        assert len(launches) == 2
        assert "T.copy(acc[" in launches[0][0]
        assert launches[0][1][-1] is actual[0]
    else:
        ((source, launch_args),) = launches
        assert source == check_fused_wrapper(wrapper, fn, case)
        assert len(launch_args) == 4 and launch_args[-1] is actual
        assert (
            actual.dtype == dtype and actual.shape == (m, n) and actual.is_contiguous()
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_variable_n_width_keeps_vector_consumer_separate(offline_codegen, dtype):
    x = torch.empty(65, 257, dtype=dtype)
    w = torch.empty(77, 257, dtype=dtype)

    def fn(a, weight):
        return torch.mm(a, weight.t()).relu()

    for target in ("ascend", "pto"):
        wrapper = offline_codegen(fn, (x, w), target)
        cube, vector = wrapper_kernels(wrapper).values()
        assert "T.gemm(" in cube and "T.MixedKernel" not in cube
        assert "T.simd.vrelu(" in vector

        bias = torch.empty(77, dtype=dtype)
        wrapper = offline_codegen(torch.addmm, (bias, x, w.t()), target)
        assert "torch.ops.aten.addmm.default(" in wrapper and not wrapper_kernels(
            wrapper
        )
