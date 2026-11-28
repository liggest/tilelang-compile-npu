"""Dataflow and device checks for source emitted from real pointwise LoopBodies."""

import ast
import math
import os
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import sympy
import torch
from torch._inductor import config, ir, virtualized
from torch._inductor.graph import GraphLowering
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.virtualized import V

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
    def __init__(self, shape):
        self.data = torch.empty(shape)

    def __getitem__(self, key):
        return self.data[key:] if isinstance(key, int) else self.data[key]


class CpuTileLang:
    """CPU dataflow check; actual device masks/copies are tested on NPU."""

    def __init__(self):
        self.block = self.grid = 0
        self.simd = SimpleNamespace(
            update_mask=lambda valid, bits: torch.arange(64) < valid,
            vld=lambda pointer: pointer[:64].clone(),
            vdup=lambda value, dtype, mask: torch.where(
                mask, torch.full((64,), value), 0.0
            ),
            vdupv=lambda value, mask: torch.where(mask, value[0].expand(64), 0.0),
            vadd=lambda a, b, mask: torch.where(mask, a + b, 0.0),
            vsub=lambda a, b, mask: torch.where(mask, a - b, 0.0),
            vmul=lambda a, b, mask: torch.where(mask, a * b, 0.0),
            vrelu=lambda value, mask: torch.where(
                mask, torch.where(value == 0, 0.0, torch.relu(value)), 0.0
            ),
            vsts=self.store,
        )

    @staticmethod
    def store(pointer, value, mask):
        pointer[:64][mask] = value[mask]

    @staticmethod
    def Tensor(shape, dtype):
        return shape, dtype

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
    view = staticmethod(lambda tensor, shape: tensor.reshape(shape))
    alloc_shared = staticmethod(lambda shape, dtype: SharedTile(shape))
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
    assert runtime.grid == min(math.ceil(size / kernel.tile_size), kernel.max_blocks)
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
        expression=lambda load, index: virtualized.ops.exp(load["left"](index))
    )
    with (
        V.set_graph_handler(graph),
        pytest.raises(NotImplementedError, match="ops.exp"),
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


@pytest.mark.npu
@pytest.mark.skipif(os.getenv("TLCN_RUN_NPU") != "1", reason="requires NPU opt-in")
@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_generated_pipeline_preserves_output_guard(target, tmp_path):
    import tilelang
    import torch
    from torch._inductor.codecache import PyCodeCache
    from torch._inductor.virtualized import V

    # Generate the real codegen template with two full DMA tiles and a tail.
    size = 2 * TileLangKernel.max_tile_size + 1
    emitter, graph = make_kernel((size,), max_blocks=1)
    with V.set_graph_handler(graph):
        source = emitter.codegen()
    assert emitter.tile_size == TileLangKernel.max_tile_size
    assert "T.Pipelined(3, num_stages=2)" in source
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
