"""CPU checks of real Inductor LoopBody replay and generated SIMD semantics."""

import ast
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import sympy
import torch
from torch._inductor import config, ir, virtualized
from torch._inductor.graph import GraphLowering
from torch._inductor.loop_body import LoopBody
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.virtualized import V

from tilelang_compile_npu.codegen.kernel import TileLangKernel


def layout(size, *, dtype=torch.float32, stride=None, offset=0):
    return ir.FixedLayout(torch.device("cpu"), dtype, size, stride, offset)


def make_kernel(
    size=64,
    *,
    expression=None,
    inputs=None,
    output_layout=None,
    inference=True,
    loop_shape=None,
):
    """Build the same store LoopBody used by SchedulerNode, without scheduling."""
    graph = GraphLowering(
        torch.fx.symbolic_trace(lambda left, right: left + right),
        is_inference=inference,
    )
    shape = [sympy.sympify(size)] if loop_shape is None else loop_shape
    if inputs is None:
        inputs = {"left": layout(shape), "right": layout(shape)}
    graph.graph_inputs = {
        name: ir.InputBuffer(name=name, layout=buffer_layout)
        for name, buffer_layout in inputs.items()
    }
    with V.set_graph_handler(graph):
        loaders = {name: buf.make_loader() for name, buf in graph.graph_inputs.items()}
        if expression is None:

            def expression(load, index):
                return virtualized.ops.add(load["left"](index), load["right"](index))

        pointwise = ir.Pointwise(
            device=torch.device("cpu"),
            dtype=torch.float32,
            ranges=shape,
            inner_fn=lambda index: expression(loaders, index),
        )
        output = ir.ComputedBuffer(
            name="result",
            layout=output_layout if output_layout is not None else layout(shape),
            data=pointwise,
        )
        graph.name_to_buffer["result"] = output
        sizes, body, _ = output.get_default_sizes_body()
        # Codegen only needs these SchedulerNode fields. Its scheduler setup
        # concerns allocation/dependencies and would run unrelated backend code.
        node = SchedulerNode.__new__(SchedulerNode)
        node.node = output
        node._sizes = sizes
        node._body = body
        assert isinstance(body, LoopBody)
    return TileLangKernel(node), graph


def generate(kernel, graph):
    with V.set_graph_handler(graph):
        return kernel.codegen()


class SharedTile:
    def __init__(self, shape):
        self.data = torch.empty(shape, dtype=torch.float32)

    def __getitem__(self, offset):
        return self.data[offset:]


class CpuTileLang:
    """Execute the emitted copies and vector operations on CPU tensor slices.

    This checks dataflow and GM/UB indices; it does not emulate device masks
    or validate the TileLang compiler. Each invocation executes one grid block.
    """

    def __init__(self):
        self.block = 0
        self.grid = 0
        self.simd = SimpleNamespace(
            pset=lambda bits: bits,
            vld=lambda pointer: pointer.clone(),
            vadd=lambda left, right, mask: left + right,
            vsts=lambda pointer, value, mask: pointer.copy_(value),
        )

    @staticmethod
    def Tensor(shape, dtype):
        return shape, dtype

    @staticmethod
    def prim_func(fn):
        return fn

    def Kernel(self, grid):
        self.grid = grid
        return nullcontext(self.block)

    @staticmethod
    def alloc_shared(shape, dtype):
        return SharedTile(shape)

    @staticmethod
    def SimdVF():
        return nullcontext()

    @staticmethod
    def copy(source, destination):
        if isinstance(source, SharedTile):
            source = source.data
        if isinstance(destination, SharedTile):
            destination = destination.data
        destination.copy_(source)


def execute_source(source, call_args, buffers):
    tree = ast.parse(source)
    # Bind the CPU implementation of T in place of the generated import.
    assert isinstance(tree.body[0], ast.Import)
    assert tree.body[0].names[0].name == "tilelang.ascend.language"
    tree.body.pop(0)
    runtime = CpuTileLang()
    namespace = {"T": runtime}
    exec(compile(tree, "<generated TileLang CPU check>", "exec"), namespace)
    main = namespace["main"]
    arguments = [buffers[name] for name in call_args]
    main(*arguments)
    for block in range(1, runtime.grid):
        runtime.block = block
        main(*arguments)
    return runtime, main


@pytest.mark.parametrize("size", [64, 1024, 4096])
def test_real_loopbody_generates_and_executes_all_tiles(size):
    kernel, graph = make_kernel(size)
    source = generate(kernel, graph)
    left = torch.arange(size, dtype=torch.float32) * 0.5
    right = torch.arange(size, dtype=torch.float32).flip(0) * -0.25
    result = torch.full((size,), float("nan"))
    runtime, main = execute_source(
        source, kernel.call_args, {"left": left, "right": right, "result": result}
    )
    torch.testing.assert_close(result, left + right, rtol=0, atol=0)
    assert runtime.grid == size // 64
    assert main.__annotations__ == {
        "in_ptr0": ((size,), "float32"),
        "in_ptr1": ((size,), "float32"),
        "out_ptr0": ((size,), "float32"),
    }
    assert kernel.call_args == ["left", "right", "result"]


def test_replay_uses_operation_order_and_actual_loaded_buffers():
    kernel, graph = make_kernel(
        inputs={name: layout([64]) for name in ("unused", "z_input", "a_input")},
        expression=lambda load, index: virtualized.ops.add(
            load["a_input"](index), load["z_input"](index)
        ),
    )
    source = generate(kernel, graph)
    assert kernel.call_args == ["a_input", "z_input", "result"]
    result = torch.full((64,), float("nan"))
    execute_source(
        source,
        kernel.call_args,
        {
            "a_input": torch.arange(64, dtype=torch.float32),
            "z_input": torch.full((64,), 3.0),
            "result": result,
        },
    )
    torch.testing.assert_close(result, torch.arange(64, dtype=torch.float32) + 3)


def test_repeated_load_reuses_kernel_argument_and_preserves_computation():
    kernel, graph = make_kernel(
        expression=lambda load, index: virtualized.ops.add(
            load["right"](index), load["right"](index)
        )
    )
    source = generate(kernel, graph)
    assert kernel.call_args == ["right", "result"]
    right = torch.arange(64, dtype=torch.float32)
    result = torch.full((64,), float("nan"))
    execute_source(source, kernel.call_args, {"right": right, "result": result})
    torch.testing.assert_close(result, right * 2)


def test_two_adds_in_one_loopbody_preserve_expression_dataflow():
    def expression(load, index):
        left = load["left"](index)
        right = load["right"](index)
        return virtualized.ops.add(virtualized.ops.add(left, right), left)

    size = 1024
    kernel, graph = make_kernel(size, expression=expression)
    source = generate(kernel, graph)
    assert source.count("T.simd.vadd(") == 2
    assert kernel.call_args == ["left", "right", "result"]
    left = torch.arange(size, dtype=torch.float32) * 0.5 - 128
    right = torch.arange(size, dtype=torch.float32).flip(0) * -0.25
    result = torch.full((size,), float("nan"))
    execute_source(
        source, kernel.call_args, {"left": left, "right": right, "result": result}
    )
    torch.testing.assert_close(result, (left + right) + left, rtol=0, atol=0)


@pytest.mark.parametrize("operation", ["sub", "mul", "maximum"])
def test_unsupported_arithmetic_is_rejected_during_replay(operation):
    kernel, graph = make_kernel(
        expression=lambda load, index: getattr(virtualized.ops, operation)(
            load["left"](index), load["right"](index)
        )
    )
    with pytest.raises(NotImplementedError, match=f"ops.{operation}"):
        generate(kernel, graph)


def test_scalar_constant_is_rejected_during_replay():
    kernel, graph = make_kernel(
        expression=lambda load, index: virtualized.ops.add(
            load["left"](index), virtualized.ops.constant(2.0, torch.float32)
        )
    )
    with pytest.raises(NotImplementedError, match="ops.constant"):
        generate(kernel, graph)


@pytest.mark.parametrize("name", ["left", "result"])
@pytest.mark.parametrize(
    "bad_layout, message",
    [
        (layout([64], dtype=torch.float16), "fp32"),
        (layout([64], stride=[2]), "contiguous"),
        (layout([64], offset=1), "zero offset"),
        (layout([1]), "length 64"),
    ],
)
def test_unsupported_input_and_output_layouts(name, bad_layout, message):
    inputs = {"left": layout([64]), "right": layout([64])}
    output_layout = None
    if name == "result":
        output_layout = bad_layout
    else:
        inputs[name] = bad_layout
    # Use explicit memory indices so mismatched ranks also reach codegen.
    kernel, graph = make_kernel(
        inputs=inputs,
        output_layout=output_layout,
        expression=lambda load, index: virtualized.ops.add(
            virtualized.ops.load("left", index[0]), load["right"](index)
        ),
    )
    with pytest.raises(NotImplementedError, match=message):
        generate(kernel, graph)


@pytest.mark.parametrize(
    "index_fn", [lambda index: index + 1, lambda index: 63 - index, lambda index: 0]
)
def test_non_contiguous_or_broadcast_indices_are_rejected(index_fn):
    kernel, graph = make_kernel(
        expression=lambda load, index: virtualized.ops.add(
            virtualized.ops.load("left", index_fn(index[0])), load["right"](index)
        )
    )
    with pytest.raises(NotImplementedError, match="direct contiguous indexing"):
        generate(kernel, graph)


@pytest.mark.parametrize("size", [65, 1000, 4097])
def test_tail_tiles_are_explicitly_unsupported(size):
    kernel, graph = make_kernel(size)
    with pytest.raises(NotImplementedError, match="tail tiles"):
        generate(kernel, graph)


def test_dynamic_loop_extent_is_explicitly_unsupported():
    kernel, graph = make_kernel(sympy.Symbol("n", integer=True, positive=True))
    with pytest.raises(NotImplementedError, match="static loop extent"):
        generate(kernel, graph)


def test_training_graph_is_explicitly_unsupported():
    kernel, graph = make_kernel(inference=False)
    with pytest.raises(NotImplementedError, match="inference"):
        generate(kernel, graph)


def test_two_dimensional_contiguous_buffers_are_explicitly_unsupported():
    kernel, graph = make_kernel(loop_shape=[sympy.Integer(8), sympy.Integer(8)])
    with pytest.raises(NotImplementedError, match="one-dimensional"):
        generate(kernel, graph)


def test_empty_loop_is_explicitly_unsupported():
    # IndexPropagation cannot trace an empty ValueRange; disable it only while
    # constructing this otherwise unreachable scheduler fixture.
    with config.patch(constant_and_index_propagation=False):
        kernel, graph = make_kernel(0)
    with pytest.raises(NotImplementedError, match="positive length"):
        generate(kernel, graph)
