"""Dataflow and device checks for source emitted from real pointwise LoopBodies."""

import ast
import math
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import sympy
import torch
from test_fusion import native_graph
from torch._inductor import config, ir, virtualized
from torch._inductor.graph import GraphLowering
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.virtualized import V

from tilelang_compile_npu.codegen.fusion import private_buffers
from tilelang_compile_npu.codegen.kernel import TileLangKernel


def make_kernel(
    shape=(64,), *, inputs=None, expression=None, inference=True, max_blocks=4
):
    shape = tuple(sympy.sympify(size) for size in shape)
    graph = GraphLowering(
        torch.fx.symbolic_trace(lambda a, b: a + b), is_inference=inference
    )
    if inputs is None:
        inputs = {"left": shape, "right": shape}
    graph.graph_inputs = {
        name: ir.InputBuffer(
            name=name,
            layout=ir.FixedLayout(torch.device("cpu"), torch.float32, list(size)),
        )
        for name, size in inputs.items()
    }
    if expression is None:

        def expression(loads, index):
            return virtualized.ops.add(loads["left"](index), loads["right"](index))

    with V.set_graph_handler(graph):
        loaders = {
            name: value.make_loader() for name, value in graph.graph_inputs.items()
        }
        pointwise = ir.Pointwise(
            device=torch.device("cpu"),
            dtype=torch.float32,
            ranges=list(shape),
            inner_fn=lambda index: expression(loaders, index),
        )
        output = ir.ComputedBuffer(
            name="result",
            layout=ir.FixedLayout(torch.device("cpu"), torch.float32, list(shape)),
            data=pointwise,
        )
        graph.name_to_buffer["result"] = output
        sizes, body, _ = output.get_default_sizes_body()
        node = SchedulerNode.__new__(SchedulerNode)
        node.node, node._sizes, node._body = output, sizes, body
        node.outputs = [SimpleNamespace(get_name=lambda: "result")]
    return TileLangKernel(node, max_blocks=max_blocks), graph


class SharedTile:
    def __init__(self, shape, dtype, *, data=None):
        if data is not None:
            self.data = data.view(getattr(torch, dtype)).view(shape)
            return
        self.data = torch.empty(shape, dtype=getattr(torch, dtype))
        if self.data.is_floating_point():
            self.data.fill_(torch.nan)

    def __getitem__(self, key):
        return self.data[key:] if isinstance(key, int) else self.data[key]


class CpuTileLang:
    """CPU dataflow check; actual device masks/copies are tested on NPU."""

    def __init__(self):
        self.block = self.grid = 0
        self.simd = SimpleNamespace(
            update_mask=lambda valid, bits: torch.arange(2048 // bits) < valid,
            vld=self.load,
            vcvt=self.convert,
            vdup=lambda value, dtype, mask: torch.full(
                mask.shape, value, dtype=getattr(torch, dtype)
            ).masked_fill_(~mask, 0),
            vdupv=lambda value, mask: torch.where(mask, value[0].expand(64), 0.0),
            vadd=lambda a, b, mask: torch.where(mask, a + b, 0.0),
            vadds=lambda a, b, mask: torch.where(mask, a + b, 0.0),
            vsub=lambda a, b, mask: torch.where(mask, a - b, 0.0),
            vmul=lambda a, b, mask: torch.where(mask, a * b, 0.0),
            vmuls=lambda a, b, mask: torch.where(mask, a * b, 0.0),
            vrelu=lambda value, mask: torch.where(
                mask, torch.where(value == 0, 0.0, torch.relu(value)), 0.0
            ),
            vsts=self.store,
        )

    @staticmethod
    def load(pointer, dist=None):
        values = pointer[:64].clone()
        if dist is None:
            return values
        assert dist == "UNPK_B16" and values.element_size() == 2
        even_lanes = torch.zeros(128, dtype=values.dtype)
        even_lanes[::2] = values
        return even_lanes

    @staticmethod
    def convert(value, dtype, *, mask=None, sat=True):
        if dtype == "float32":
            assert mask is None and value.shape == (128,)
            return value[::2].float()
        assert not sat and value.dtype == torch.float32
        even_lanes = torch.zeros(128, dtype=getattr(torch, dtype))
        even_lanes[::2][mask] = value[mask].to(even_lanes.dtype)
        return even_lanes

    @staticmethod
    def store(pointer, value, mask, dist=None, extent=64):
        if dist == "ONEPT_B32":
            assert value.element_size() == 4
            extent = 1
        elif dist is not None:
            assert dist == "PK_B32" and value.shape == (128,)
            value = value[::2]
        assert pointer.dtype == value.dtype
        assert not mask[extent:].any()
        pointer[:extent][mask[:extent]] = value[:extent][mask[:extent]]

    @staticmethod
    def Tensor(shape, dtype, data=None):
        if data is not None:
            return data.view(getattr(torch, dtype)).view(shape)
        return shape, dtype

    @staticmethod
    def view(tile, shape, dtype):
        # The padded DMA destination and the flat SIMD view share storage.
        return SharedTile(shape, dtype, data=tile.data)

    @staticmethod
    def prim_func(fn):
        return fn

    def Kernel(self, grid):
        self.grid = grid
        return nullcontext(self.block)

    serial = staticmethod(range)
    Pipelined = staticmethod(lambda rounds, num_stages: range(rounds))
    annotate_buffer_versions = staticmethod(lambda versions: None)
    ceildiv = staticmethod(lambda value, divisor: (value + divisor - 1) // divisor)
    min = staticmethod(min)
    alloc_shared = SharedTile
    fill = staticmethod(lambda tile, value: tile.data.fill_(value))
    SimdVF = staticmethod(nullcontext)

    @staticmethod
    def copy(source, destination):
        if isinstance(source, SharedTile):
            source = source.data
        if isinstance(destination, SharedTile):
            destination = destination.data
        destination.copy_(source)


def execute(kernel, graph, buffers):
    with V.set_graph_handler(graph):
        source = kernel.codegen()
    if source is None:
        return None
    tree = ast.parse(source)
    tree.body.pop(0)  # Supply CPU T in place of tilelang.ascend.language.
    runtime = CpuTileLang()
    namespace = {"T": runtime}
    exec(compile(tree, "<generated pointwise CPU check>", "exec"), namespace)
    args = [buffers[name] for name in kernel.call_args]
    namespace["main"](*args)
    for block in range(1, runtime.grid):
        runtime.block = block
        namespace["main"](*args)
    return runtime


@pytest.mark.parametrize(
    "size", [1, 7, 8, 9, 63, 64, 65, 127, 128, 129, 1025, 4097, 32769]
)
def test_dense_tiles_and_bounded_grid_cover_every_element(size):
    kernel, graph = make_kernel((size,))
    left = torch.arange(size, dtype=torch.float32)
    right = left.flip(0) * -0.25
    result = torch.full((size,), float("nan"))
    runtime = execute(kernel, graph, {"left": left, "right": right, "result": result})
    torch.testing.assert_close(result, left + right, rtol=0, atol=0)
    assert runtime.grid == min(
        math.ceil(size / kernel.plan().tile_size), kernel.max_blocks
    )
    assert kernel.call_args == ["left", "right", "result"]


@pytest.mark.parametrize(
    "shape", [(2, 3, 65), (2, 1, 3, 129), (2, 3, 1025), (9, 65), (9, 1024)]
)
def test_bias_scalar_and_combined_expression_preserve_rank_and_rows(shape):
    def expression(load, index):
        x = virtualized.ops.sub(load["x"](index), load["bias"](index[-1:]))
        x = virtualized.ops.mul(x, virtualized.ops.constant(0.25, torch.float32))
        x = virtualized.ops.add(x, load["scale"]([]))
        return virtualized.ops.maximum(x, virtualized.ops.constant(0, torch.float32))

    kernel, graph = make_kernel(
        shape,
        inputs={"x": shape, "bias": (shape[-1],), "scale": ()},
        expression=expression,
    )
    x, bias, scale = torch.randn(shape), torch.randn(shape[-1]), torch.tensor(-0.5)
    result = torch.full(shape, float("nan"))
    execute(kernel, graph, {"x": x, "bias": bias, "scale": scale, "result": result})
    torch.testing.assert_close(result, torch.relu((x - bias) * 0.25 + scale))
    assert result.shape == shape
    assert kernel.has_bias


@pytest.mark.parametrize(
    ("width", "packed"), [(8, True), (16, True), (32, True), (64, True), (24, False)]
)
def test_aligned_narrow_bias_repeats_in_flat_tiles(width, packed):
    def expression(loads, index):
        return virtualized.ops.add(loads["x"](index), loads["bias"](index[-1:]))

    shape = (1, 13, width)
    kernel, graph = make_kernel(
        shape, inputs={"x": shape, "bias": (width,)}, expression=expression
    )
    x = torch.arange(math.prod(shape), dtype=torch.float32).view(shape)
    bias = -2 * torch.arange(width, dtype=torch.float32)
    result = torch.full_like(x, float("nan"))
    execute(kernel, graph, {"x": x, "bias": bias, "result": result})

    torch.testing.assert_close(result, x + bias, rtol=0, atol=0)
    assert kernel.plan().pack_bias_rows == packed


@pytest.mark.parametrize("width", [24, 129])
def test_per_row_scalar_broadcast_from_native_loopbody(width):
    x = torch.arange(1, 13 * width + 1, dtype=torch.float32).view(1, 13, width)
    scale = torch.arange(1, 14, dtype=torch.float32).view(1, 13, 1)
    with native_graph(torch.mul, (x, scale), realize=False) as (graph, scheduler):
        (node,) = scheduler.nodes
        kernel = TileLangKernel(node, max_blocks=4)
        actual = torch.full_like(x, float("nan"))
        buffers = dict(zip(graph.graph_inputs, (x, scale), strict=True))
        buffers[graph.get_output_names()[0]] = actual
        execute(kernel, graph, buffers)

    assert any(item.access.kind == "row_scalar" for item in kernel.plan().inputs)
    torch.testing.assert_close(actual, x * scale, rtol=0, atol=0)


def test_distinct_loads_of_the_same_input_get_separate_tiles():
    def expression(loads, indices):
        row, column = indices
        bias = loads["x"]([column])
        scale = loads["x"]([row])
        return virtualized.ops.add(virtualized.ops.add(bias, scale), bias)

    kernel, graph = make_kernel((4, 4), inputs={"x": (4,)}, expression=expression)
    x = torch.tensor([-4.0, -1.0, 2.0, 5.0])
    result = torch.full((4, 4), float("nan"))
    execute(kernel, graph, {"x": x, "result": result})
    assert [tile for tile, _ in kernel.loaded.values()] == [
        "in_ptr0_flat_ub",
        "in_ptr0_flat_1_ub",
    ]
    assert kernel.call_args == ["x", "result"]
    torch.testing.assert_close(result, x + x[:, None] + x, rtol=0, atol=0)


def test_group_scales_and_bias_from_native_repeat_interleave_loopbody():
    def fn(x, scale, bias):
        return x * scale.repeat_interleave(32, dim=-1) + bias

    x = torch.arange(1, 13 * 64 + 1, dtype=torch.float32).view(1, 13, 64)
    scale = torch.arange(1, 27, dtype=torch.float32).view(1, 13, 2)
    bias = torch.arange(64, dtype=torch.float32)
    with native_graph(fn, (x, scale, bias), realize=False) as (graph, scheduler):
        (node,) = scheduler.nodes
        kernel = TileLangKernel(node, max_blocks=4)
        actual = torch.full_like(x, float("nan"))
        buffers = dict(zip(graph.graph_inputs, (x, scale, bias), strict=True))
        buffers[graph.get_output_names()[0]] = actual
        execute(kernel, graph, buffers)

    assert {item.access.kind for item in kernel.plan().inputs} == {
        "dense",
        "group_scale",
        "bias",
    }
    torch.testing.assert_close(actual, fn(x, scale, bias), rtol=0, atol=0)


def test_block_scales_broadcast_in_both_weight_dimensions():
    def fn(x, scale):
        return x * scale.repeat_interleave(32, dim=0).repeat_interleave(32, dim=1)

    x = torch.arange(1, 64 * 64 + 1, dtype=torch.float32).view(64, 64)
    scale = torch.tensor([[0.125, 0.25], [-0.5, 2.0]])
    with native_graph(fn, (x, scale), realize=False) as (graph, scheduler):
        (node,) = scheduler.nodes
        kernel = TileLangKernel(node, max_blocks=4)
        actual = torch.full_like(x, float("nan"))
        buffers = dict(zip(graph.graph_inputs, (x, scale), strict=True))
        buffers[graph.get_output_names()[0]] = actual
        execute(kernel, graph, buffers)

    assert any(item.access.kind == "block_scale" for item in kernel.plan().inputs)
    torch.testing.assert_close(actual, fn(x, scale), rtol=0, atol=0)


def test_repeated_input_is_one_parameter_and_two_adds_keep_dataflow():
    def expression(load, index):
        x, y = load["right"](index), load["left"](index)
        return virtualized.ops.add(virtualized.ops.add(x, y), x)

    kernel, graph = make_kernel((129,), expression=expression)
    left, right = torch.randn(129), torch.randn(129)
    result = torch.empty(129)
    execute(kernel, graph, {"left": left, "right": right, "result": result})
    torch.testing.assert_close(result, (right + left) + right)
    assert kernel.call_args == ["right", "left", "result"]


def test_empty_loop_emits_no_kernel():
    with config.patch(constant_and_index_propagation=False):
        kernel, graph = make_kernel((0,))
    with V.set_graph_handler(graph):
        assert kernel.codegen() is None


def test_training_is_outside_current_scope():
    kernel, graph = make_kernel(inference=False)
    with (
        V.set_graph_handler(graph),
        pytest.raises(NotImplementedError, match="inference"),
    ):
        kernel.codegen()


def test_unknown_op_is_rejected_by_actual_replay():
    kernel, graph = make_kernel(
        expression=lambda load, index: virtualized.ops.sin(load["left"](index))
    )
    with (
        V.set_graph_handler(graph),
        pytest.raises(NotImplementedError, match="ops.sin"),
    ):
        kernel.codegen()


def test_constant_output_uses_handler_broadcast_without_input_parameters():
    kernel, graph = make_kernel(
        (65,),
        expression=lambda loads, index: virtualized.ops.constant(3.0, torch.float32),
    )
    result = torch.full((65,), float("nan"))
    execute(kernel, graph, {"result": result})
    assert kernel.call_args == ["result"]
    torch.testing.assert_close(result, torch.full_like(result, 3.0), rtol=0, atol=0)


@pytest.mark.parametrize("tail", [1, 63, 64, 65, 128, 1023])
def test_mixed_dense_tail_needs_no_initialization(tail):
    size = 2**20 + tail
    x = torch.empty(size, dtype=torch.bfloat16)
    y = torch.empty(size, dtype=torch.float32)
    with native_graph(lambda x, y: x.float() + y, (x, y), realize=False) as (
        _,
        scheduler,
    ):
        (node,) = scheduler.nodes
        kernel = TileLangKernel(node, max_blocks=56)
        source = kernel.codegen()
        plan = kernel.plan()

    assert (plan.tile_size, plan.rounds) == (1024, 19)
    assert "T.fill(" not in source
    assert "if valid <" not in source
    assert "T.simd.vdup(" not in source
    assert source.count("with T.SimdVF():") == 1
    assert source.count("T.simd.update_mask(") == 1
    assert "T.copy(out_ptr0_ub[:valid]" in source


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
@pytest.mark.parametrize("length", (7, 127, 128, 129))
def test_low_precision_dense_from_native_loopbody(dtype, length):
    x = torch.arange(length).to(dtype)
    y = torch.full_like(x, 0.25)
    with native_graph(torch.add, (x, y), realize=False) as (graph, scheduler):
        (node,) = scheduler.nodes
        kernel = TileLangKernel(node, max_blocks=4)
        result = torch.full_like(x, float("nan"))
        buffers = dict(zip(graph.graph_inputs, (x, y), strict=True))
        buffers[graph.get_output_names()[0]] = result
        execute(kernel, graph, buffers)
    torch.testing.assert_close(result, x + y, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_explicit_low_precision_round_trip_with_row_bias(dtype):
    def fn(x, bias):
        wide = x.float()
        rounded = (wide + bias.float()).to(dtype)
        return ((rounded.float() - wide) + bias.float() * 0.25).relu().to(dtype)

    x = torch.ones((2, 3, 129), dtype=dtype)
    eps = torch.finfo(dtype).eps
    bias = (torch.arange(129) % 2 + 1).to(dtype) * (eps / 8)
    with native_graph(fn, (x, bias), realize=False) as (graph, scheduler):
        (node,) = scheduler.nodes
        kernel = TileLangKernel(node, max_blocks=4)
        result = torch.full_like(x, float("nan"))
        buffers = dict(zip(graph.graph_inputs, (x, bias), strict=True))
        buffers[graph.get_output_names()[0]] = result
        execute(kernel, graph, buffers)
    assert kernel.has_bias
    torch.testing.assert_close(result, fn(x, bias), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_native_precision_emulation_rounds_inlined_arithmetic(dtype):
    def fn(x, y):
        return ((x + y) * 3).relu()

    x = torch.ones((129,), dtype=dtype)
    y = torch.full_like(x, torch.finfo(dtype).eps / 2)
    expected = fn(x, y)
    assert torch.all(expected != fn(x.float(), y.float()).to(dtype))
    with (
        config.patch(emulate_precision_casts=True),
        native_graph(fn, (x, y), realize=False) as (graph, scheduler),
    ):
        (node,) = scheduler.nodes
        kernel = TileLangKernel(node, max_blocks=4)
        buffers = dict(zip(graph.graph_inputs, (x, y), strict=True))
        actual = torch.empty_like(expected)
        buffers[graph.get_output_names()[0]] = actual
        execute(kernel, graph, buffers)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
@pytest.mark.parametrize("escapes", (False, True))
def test_fused_low_precision_intermediate_rounds_with_or_without_writeback(
    dtype, escapes
):
    def fn(x, bias):
        added = x + bias
        result = added.float() - x.float()
        return (added, result) if escapes else (result,)

    x = torch.ones((3, 129), dtype=dtype)
    bias = torch.full((129,), torch.finfo(dtype).eps / 2, dtype=dtype)
    with native_graph(fn, (x, bias), fuse=True) as (graph, scheduler):
        (fused,) = scheduler.nodes
        assert len(fused.get_nodes()) > 1
        removed = private_buffers(fused)
        output_names = graph.get_output_names()
        intermediate = fused.get_nodes()[0].get_outputs()[0].get_name()
        assert (intermediate in removed) is not escapes
        kernel = TileLangKernel(fused, max_blocks=4, eliminated_buffers=removed)
        expected = fn(x, bias)
        actual = [torch.full_like(value, float("nan")) for value in expected]
        buffers = dict(zip(graph.graph_inputs, (x, bias), strict=True))
        buffers.update(zip(output_names, actual, strict=True))
        execute(kernel, graph, buffers)
    assert (intermediate in kernel.call_args) is escapes
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def write_row_slice(x, replacement):
    x[..., -replacement.shape[-1] :].copy_(replacement)
    return x


def test_slice_write_uses_base_storage_and_preserves_other_columns():
    x = torch.arange(26 * 64, dtype=torch.float32).reshape(1, 13, 2, 64)
    replacement = -torch.arange(26 * 16, dtype=torch.float32).reshape(1, 13, 2, 16)
    with native_graph(write_row_slice, (x, replacement), realize=False) as (
        graph,
        scheduler,
    ):
        (node,) = scheduler.nodes
        kernel = TileLangKernel(node, max_blocks=4)
        actual = x.clone()
        buffers = dict(zip(graph.graph_inputs, (actual, replacement), strict=True))
        execute(kernel, graph, buffers)
        assert set(kernel.call_args) == set(buffers)
    torch.testing.assert_close(
        actual, write_row_slice(x.clone(), replacement), rtol=0, atol=0
    )


def test_slice_write_rejects_overlapping_rows():
    def graph(x, replacement):
        x.as_strided((2, 16), (8, 1)).copy_(replacement)
        return x

    with native_graph(graph, (torch.zeros(32), torch.ones(2, 16)), realize=False) as (
        _,
        scheduler,
    ):
        (node,) = scheduler.nodes
        kernel = TileLangKernel(node, max_blocks=4)
        with pytest.raises(NotImplementedError, match="disjoint rows"):
            kernel.codegen()


@pytest.mark.npu
@pytest.mark.parametrize("width", [7, 16])
def test_compiled_slice_write_preserves_storage_and_neighbors(
    width, tmp_path, monkeypatch
):
    from torch._inductor.utils import run_and_get_code

    import tilelang_compile_npu as tlcn

    tlcn.install()
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    x = (torch.arange(26 * 64, dtype=torch.float32) / 16).reshape(1, 13, 2, 64)
    replacement = (-torch.arange(26 * width, dtype=torch.float32) / 16).reshape(
        1, 13, 2, width
    )
    expected = write_row_slice(x.bfloat16(), replacement)
    sources = []
    with config.patch(force_disable_caches=True), torch.inference_mode():
        for target in ("ascend", "pto"):
            compiled = torch.compile(
                write_row_slice,
                fullgraph=True,
                dynamic=False,
                options={
                    "npu_backend": "tilelang",
                    "tilelang_options": {"target": target},
                },
            )
            dst = x.bfloat16().npu()
            actual, (wrapper,) = run_and_get_code(compiled, dst, replacement.npu())
            assert actual.data_ptr() == dst.data_ptr()
            torch.testing.assert_close(dst.cpu(), expected, rtol=0, atol=0)
            source = [
                ast.literal_eval(node.value.args[0])
                for node in ast.parse(wrapper).body
                if isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Call)
                and ast.unparse(node.value.func) == "_tlcn_compile_kernel"
            ]
            (kernel,) = source
            (tmp_path / f"{target}_kernel.py").write_text(kernel)
            sources.append(kernel)
    assert sources[0] == sources[1]


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("tiles,tile_size", [(3, 704), (17, 1024)])
def test_generated_pipeline_preserves_output_guard(target, tiles, tile_size, tmp_path):
    import tilelang
    import torch
    from torch._inductor.codecache import PyCodeCache
    from torch._inductor.virtualized import V

    # Exercise both a rebalanced pipeline and a final DMA of one element.
    size = (tiles - 1) * TileLangKernel.max_tile_size + 1
    emitter, graph = make_kernel((size,), max_blocks=1)
    with V.set_graph_handler(graph):
        source = emitter.codegen()
    assert emitter.plan().tile_size == tile_size
    assert f"T.Pipelined({tiles}, num_stages=2)" in source
    kernel = tilelang.compile(
        PyCodeCache.load(source).main,
        target=target,
        out_idx=None,
        execution_backend="tvm_ffi",
    )
    left, right = (torch.randn(size, device="npu") for _ in range(2))
    storage = torch.full((size + 64,), -12345.0, device="npu")
    kernel(left, right, storage[:size])
    torch.testing.assert_close(storage[:size].cpu(), (left + right).cpu())
    assert torch.all(storage[size:] == -12345.0)
    (tmp_path / "kernel.py").write_text(source)
    (tmp_path / "device_source.txt").write_text(kernel.get_kernel_source())
