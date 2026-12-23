"""CPU dataflow and target lowering for the standalone Cube template."""

import ast
from contextlib import nullcontext
from importlib.metadata import version
from types import SimpleNamespace

import pytest
import sympy
import torch
from torch._inductor import ir
from torch._inductor.codecache import PyCodeCache
from torch._inductor.graph import GraphLowering
from torch._inductor.virtualized import V

import tilelang_compile_npu as tlcn
from tilelang_compile_npu.codegen.matmul import (
    _plan_output_tiles,
    matmul_source,
    plan_matmul,
)
from tilelang_compile_npu.compiler import compile_kernel
from tilelang_compile_npu.lowering.matmul import TileLangMatmulBuffer, matmul_template


def compile_cube(source, *args, dtype, target, **options):
    """Exercise both targets and only xfail the known FP16 store limitation."""
    from tilelang import tvm

    try:
        return compile_kernel(source, *args, target=target, **options)
    except tvm.error.InternalError as error:
        known_error = (
            "PTO L0C-to-GM currently supports quant_pre 0 (no conversion) "
            "or 16 (float32-to-bfloat16), got 1"
        )
        if (
            target == "pto"
            and dtype == torch.float16
            and version("tilelang") == "0.1.16"
            and str(error).strip().endswith(known_error)
        ):
            pytest.xfail(
                "TileLang 0.1.16 rejects PTO FP32-to-FP16 L0C-to-GM stores (#4132)"
            )
        raise


def make_plan(m, n, k, dtype, *, transpose_rhs, max_blocks=2):
    return plan_matmul(
        (m, k),
        (k, n),
        lhs_stride=(k, 1),
        rhs_stride=(1, k) if transpose_rhs else (n, 1),
        dtype=dtype,
        max_blocks=max_blocks,
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"lhs_shape": (32, 64, 1)},
        {"lhs_shape": (sympy.Symbol("m", positive=True), 64)},
        {"lhs_shape": (0, 64)},
        {"lhs_shape": (17, 64)},  # PTO FP16 L0C store.
        {"lhs_shape": (17, 64), "rhs_shape": (64, 24), "dtype": torch.float32},
        {"lhs_shape": (32, 0), "rhs_shape": (0, 64), "lhs_stride": (0, 1)},
        {"rhs_shape": (64, 63)},
        {"rhs_shape": (32, 64)},
        {"lhs_stride": (1, 32)},
        {"rhs_stride": (1, 65)},
        {"rhs_stride": (64, 0)},
        {"lhs_offset": 1},
        {"rhs_offset": 1},
        {"dtype": torch.float64},
        {"max_blocks": 0},
    ],
)
def test_plan_rejects_unsupported_shapes_and_layouts(changes):
    metadata = dict(
        lhs_shape=(32, 64),
        rhs_shape=(64, 64),
        lhs_stride=(64, 1),
        rhs_stride=(1, 64),
        dtype=torch.float16,
        max_blocks=2,
    )
    assert plan_matmul(**(metadata | changes)) is None


class CpuCube:
    """Replay indexing, accumulation and direct stores with CPU tensors."""

    def __init__(self, output):
        self.block = 0
        self.output_storage = output.untyped_storage().data_ptr()

    Tensor = staticmethod(lambda shape, dtype: (shape, dtype))
    prim_func = staticmethod(lambda fn: fn)
    serial = staticmethod(range)
    min = staticmethod(min)
    fill = staticmethod(torch.Tensor.fill_)

    @staticmethod
    def set_hf32_mode(mode):
        assert mode is None

    def annotate_buffer_versions(self, versions):
        (self.stages,) = set(versions.values())

    def Pipelined(self, length, *, num_stages):
        # Replay the data dependencies in order, without hardware overlap.
        assert 1 < num_stages == self.stages <= length
        return range(length)

    @staticmethod
    def alloc_l1(shape, dtype):
        return torch.full(shape, float("nan"), dtype=getattr(torch, dtype))

    alloc_l0a = alloc_l0b = alloc_l0c = alloc_l1

    def Kernel(self, blocks):
        return nullcontext(self.block)

    def copy(self, source, destination, *, transpose=False):
        if transpose:
            source = source.t()
        assert destination.shape == source.shape
        if destination.untyped_storage().data_ptr() == self.output_storage:
            assert source.dtype == torch.float32
            assert destination.isnan().all(), "each output tile is written once"
        destination.copy_(source)

    @staticmethod
    def gemm(a, b, accumulator, *, transpose_B, clear_accum):
        assert transpose_B and accumulator.dtype == torch.float32
        product = a.float() @ b.float().t()
        if clear_accum:
            accumulator.copy_(product)
        else:
            accumulator.add_(product)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "m,n,k,transpose_rhs,tile_k",
    [
        (32, 64, 64, True, 64),
        (32, 64, 64, False, 64),
        (8, 64, 64, True, 64),
        (1, 64, 64, True, 64),
        (3, 16, 32, True, 32),
        (13, 48, 48, False, 16),
        (13, 48, 80, False, 16),
        (96, 80, 48, True, 16),
        (32, 64, 384, True, 128),
        (64, 128, 512, True, 128),
        (3, 16, 2, True, 16),
        (32, 64, 63, False, 64),
        (13, 48, 257, True, 256),
        (32, 64, 513, False, 256),
    ],
)
def test_generated_matmul_dataflow(dtype, m, n, k, transpose_rhs, tile_k):
    check_cube_dataflow(dtype, m, n, k, transpose_rhs, tile_k)


def check_cube_dataflow(
    dtype, m, n, k, transpose_rhs, tile_k, batch_shape=(), *, max_blocks=2
):
    generator = torch.Generator().manual_seed(77)
    a = (torch.randint(-83, 97, (*batch_shape, m, k), generator=generator) / 256).to(
        dtype
    )
    rhs_shape = batch_shape + ((n, k) if transpose_rhs else (k, n))
    b_storage = (torch.randint(-61, 69, rhs_shape, generator=generator) / 256).to(dtype)
    b = b_storage.transpose(-1, -2) if transpose_rhs else b_storage
    plan = plan_matmul(
        a.shape,
        b.shape,
        lhs_stride=a.stride(),
        rhs_stride=b.stride(),
        dtype=dtype,
        max_blocks=max_blocks,
    )
    assert plan is not None
    plan = _plan_output_tiles(plan, max_blocks)
    assert plan.rhs_transposed == transpose_rhs
    assert plan.rhs_storage_shape == rhs_shape
    assert plan.tile_k == tile_k
    assert plan.blocks <= max_blocks
    out = torch.full((*batch_shape, m, n), float("nan"), dtype=dtype)
    runtime = CpuCube(out)
    tree = ast.parse(matmul_source(plan))
    tree.body.pop(0)
    namespace = {"T": runtime}
    exec(compile(tree, "<generated Cube CPU check>", "exec"), namespace)
    for block in range(plan.blocks):
        runtime.block = block
        namespace["main"](a, b_storage, out)
    torch.testing.assert_close(out, (a.float() @ b.float()).to(dtype), rtol=0, atol=0)


@pytest.mark.parametrize("transpose_rhs", [False, True])
@pytest.mark.parametrize(
    "m,n,k,batch",
    [
        (17, 64, 63, ()),
        (50, 3072, 256, ()),
        (65, 2048, 257, ()),
        (129, 768, 257, (3,)),
    ],
)
def test_output_tail_dataflow(m, n, k, batch, transpose_rhs):
    check_cube_dataflow(torch.float32, m, n, k, transpose_rhs, 64, batch, max_blocks=28)


@pytest.mark.parametrize("transpose_rhs", [False, True])
def test_fp32_tile_pads_mad_and_crops_output(transpose_rhs):
    plan = make_plan(13, 24, 256, torch.float32, transpose_rhs=transpose_rhs)
    assert plan is not None
    assert (plan.tile_m, plan.tile_n, plan.tile_k, plan.blocks) == (16, 32, 256, 1)
    source = matmul_source(plan)
    assert "T.set_hf32_mode(None)" in source
    assert "T.fill(a_l1[13:16, :], 0)" in source
    assert "T.fill(b_l1[24:32, :], 0)" in source
    assert "T.gemm(a_l0, b_l0, acc," in source
    assert "T.copy(acc[:13, :24], C[" in source


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "m,n,k,transpose_rhs",
    [
        (32, 64, 64, True),
        (8, 64, 64, True),
        (1, 64, 64, True),
        (3, 16, 64, True),
        (13, 48, 80, False),
        (96, 80, 48, False),
        (64, 128, 512, True),
    ],
)
def test_matmul_lowers_through_compiler_source_abi(
    monkeypatch, target, dtype, m, n, k, transpose_rhs
):
    import tilelang
    from tilelang.engine.lower import lower

    plan = make_plan(m, n, k, dtype, transpose_rhs=transpose_rhs)
    assert plan is not None
    if n == 64:
        assert plan.tile_n == 64
    source = matmul_source(plan)

    def lower_source(prim_func, *, target, out_idx, execution_backend):
        assert out_idx is None
        assert execution_backend == "tvm_ffi"
        buffers = [prim_func.buffer_map[param] for param in prim_func.params]
        assert [tuple(int(size) for size in buf.shape) for buf in buffers] == [
            (m, k),
            plan.rhs_storage_shape,
            (m, n),
        ]
        type_name = str(dtype).removeprefix("torch.")
        assert [str(buf.dtype) for buf in buffers] == [type_name] * 3
        return lower(
            prim_func,
            target=target,
            enable_host_codegen=False,
            enable_device_compile=False,
        ).kernel_source

    monkeypatch.setattr(tilelang, "compile", lower_source)
    code = compile_cube(source, dtype=dtype, target=target)

    if target == "ascend":
        assert "asc_mmad" in code
        assert "asc_copy_l0c2ub" not in code
        assert "vcvt" not in code
        (store,) = [line for line in code.splitlines() if "asc_copy_l0c2gm(" in line]
        valid_m = min(m, plan.tile_m)
        assert f", {plan.tile_n}, {valid_m}, {n}, {plan.tile_m}, " in store
        quant_mode = 1 if dtype == torch.float16 else 16
        assert f"static_cast<asc_quant_mode>({quant_mode})" in store
    else:
        kernel = PyCodeCache.load(code).main_kernel
        pto_ir = kernel.compile().mlir_text()
        assert "pto.mad " in pto_ir
        assert ("pto.mad_acc " in pto_ir) == (k > plan.tile_k)
        assert "pto.mte_l0c_ub" not in pto_ir
        assert "pto.vcvt" not in pto_ir
        (store,) = [line for line in pto_ir.splitlines() if "pto.mte_l0c_gm " in line]
        assert "!pto.ptr<f32, l0c>" in store
        assert "pre_quant(" in store
        if dtype == torch.bfloat16:
            assert "mode = f32_bf16" in store
        else:
            assert "!pto.ptr<f16, gm>" in store


@pytest.mark.parametrize(
    "m,n,k,dtype,tiles,blocks",
    [
        (50, 768, 768, torch.float32, (64, 32, 64), 24),
        (50, 3072, 768, torch.float32, (64, 112, 64), 28),
        (68, 768, 768, torch.float32, (48, 64, 64), 24),
        (129, 768, 768, torch.float32, (48, 96, 64), 24),
        (128, 1024, 1024, torch.float32, (64, 80, 64), 26),
        (128, 3072, 1024, torch.float32, (64, 112, 64), 28),
        (128, 1024, 2048, torch.bfloat16, (64, 80, 128), 26),
        (128, 3072, 1024, torch.bfloat16, (128, 112, 128), 28),
    ],
)
def test_projection_plan(m, n, k, dtype, tiles, blocks):
    plan = make_plan(m, n, k, dtype, transpose_rhs=True, max_blocks=28)
    plan = _plan_output_tiles(plan, 28)
    assert (plan.tile_m, plan.tile_n, plan.tile_k) == tiles
    assert plan.blocks == blocks
    assert 2 * max(plan.tile_m, plan.tile_n) * plan.tile_k * dtype.itemsize <= 65536
    source = matmul_source(plan)
    assert f"T.Pipelined({k // plan.tile_k}, num_stages=2)" in source
    if n % plan.tile_n:
        assert "T.fill(b_l1[valid_n:" in source
        rows = "" if m % plan.tile_m == 0 else str(m)
        assert f"T.copy(acc[:{rows}, :valid_n]" in source


def test_direct_m_tail_keeps_compact_l0_pitch():
    plan = make_plan(68, 768, 768, torch.float32, transpose_rhs=True, max_blocks=28)
    source = matmul_source(_plan_output_tiles(plan, 28))
    # The second 48-row tile has 20 valid rows. Its physical pitch is 32.
    assert "padded_m = T.min(80 - row, 48)" in source
    assert "T.copy(a_l1[:padded_m, :], a_l0[:padded_m, :])" in source
    assert "T.gemm(a_l0[:padded_m, :], b_l0, acc[:padded_m, :]" in source
    assert "T.copy(acc[:valid_m, :], C[" in source


@pytest.mark.parametrize(
    "cores,tn,blocks", [(24, 128, 24), (28, 112, 28), (32, 96, 32), (36, 96, 32)]
)
def test_output_tiles_follow_device_capacity(cores, tn, blocks):
    plan = make_plan(
        50, 3072, 768, torch.float32, transpose_rhs=False, max_blocks=cores
    )
    plan = _plan_output_tiles(plan, cores)
    assert (plan.tile_m, plan.tile_n, plan.blocks) == (64, tn, blocks)


@pytest.mark.parametrize(
    "m,n,k,transpose",
    [(32, 64, 1024, False), (64, 64, 1024, True), (128, 1024, 513, True)],
)
def test_projection_keeps_original_plan(m, n, k, transpose):
    plan = make_plan(m, n, k, torch.float32, transpose_rhs=transpose, max_blocks=28)
    assert _plan_output_tiles(plan, 28) is plan


@pytest.mark.parametrize(
    "case",
    [
        "dense",
        "input-transpose",
        "graph-transpose",
        "lazy-transpose",
        "lazy-reshape",
        "input-offset",
        "view-offset",
        "unaligned",
    ],
)
def test_matmul_template_uses_finalized_storage_layout(monkeypatch, case):
    # Exercise the real Inductor IR without constructing fake NPU tensors.
    tlcn.install()
    monkeypatch.setattr(
        torch.npu,
        "get_device_properties",
        lambda index: SimpleNamespace(cube_core_num=32),
    )
    m = 8 if case == "graph-transpose" else 32
    k = 63 if case == "unaligned" else 64
    n = 48
    device = torch.device("npu:0")
    dtype = torch.float16
    graph = GraphLowering(
        torch.fx.symbolic_trace(lambda x, y: x @ y), is_inference=True
    )

    a_layout = ir.FixedLayout(device, dtype, [m, k])
    rhs_logical = ir.FixedLayout(device, dtype, [k, n], [1, k])
    if case == "input-transpose":
        rhs_base = rhs_logical
    elif case in ("graph-transpose", "lazy-transpose"):
        rhs_base = ir.FixedLayout(device, dtype, [n, k])
    else:
        rhs_base = ir.FixedLayout(device, dtype, [k, n])
    a_buf = ir.InputBuffer(name="left", layout=a_layout)
    b_buf = ir.InputBuffer(name="right", layout=rhs_base)
    graph.graph_inputs = {"left": a_buf, "right": b_buf}

    with V.set_graph_handler(graph):
        a, b = ir.TensorBox.create(a_buf), ir.TensorBox.create(b_buf)
        if case == "view-offset":
            view_layout = ir.FixedLayout(device, dtype, [m, k], offset=k)
            a = ir.TensorBox.create(ir.ReinterpretView(data=a_buf, layout=view_layout))
        if case == "input-offset":
            graph.graph_input_storage_offsets["left"] = sympy.Integer(1)
        if case == "graph-transpose":
            b = ir.TensorBox.create(ir.ReinterpretView(data=b_buf, layout=rhs_logical))
        if case == "lazy-reshape":
            load = a_buf.make_loader()
            producer = ir.Pointwise.create(
                device=device,
                dtype=dtype,
                inner_fn=lambda i: load(i[1:]),
                ranges=[1, m, k],
            )
            view = ir.View.create(producer.data, [m, k])
            assert type(view) is ir.View
            a = ir.TensorBox(data=view)
        if case == "lazy-transpose":
            producer = ir.Pointwise.create(
                device=device, dtype=dtype, inner_fn=b.make_loader(), ranges=[n, k]
            )
            view = ir.PermuteView.create(producer.data, [1, 0])
            assert isinstance(view, ir.PermuteView)
            b = ir.TensorBox(data=view)
        result = matmul_template(a, b)

    if case in ("input-offset", "view-offset"):
        assert result is None and not graph.operations
        return

    operations = graph.operations
    if case == "lazy-transpose":
        (scaled_weight, operation) = operations
        b_buf = scaled_weight
    elif case == "lazy-reshape":
        a_buf, operation = operations
    else:
        (operation,) = operations
    assert isinstance(operation, TileLangMatmulBuffer)
    assert result.data.data is operation
    transposed = case in ("input-transpose", "graph-transpose", "lazy-transpose")
    assert operation.plan.rhs_transposed == transposed
    lhs, rhs = operation.inputs
    assert lhs.get_name() == a_buf.get_name() and rhs.get_name() == b_buf.get_name()
    assert rhs.get_size() == ([n, k] if transposed else [k, n])
    assert rhs.get_stride() == ([k, 1] if transposed else [n, 1])
    assert result.get_size() == [m, n] and result.get_stride() == [n, 1]
