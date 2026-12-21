"""CPU checks using native Inductor buffers, Pointwise, and LoopBody indices."""

from itertools import permutations
from math import prod

import pytest
import sympy
import torch
from torch._inductor import ir
from torch._inductor.graph import GraphLowering
from torch._inductor.loop_body import LoopBody
from torch._inductor.ops_handler import DefaultHandler
from torch._inductor.virtualized import V, ops
from torch.utils._sympy.functions import FloorDiv, ModularIndexing

from tilelang_compile_npu.codegen.indexing import (
    ROW,
    SIMD_DTYPES,
    Access,
    RowSlice,
    loop_indices,
    plan_access,
    static_shape,
)

LINEAR_INDEX = sympy.Symbol("linear_index", integer=True, nonnegative=True)


def buffer(name, shape, *, stride=None, offset=0, dtype=torch.float32):
    return ir.InputBuffer(
        name=name,
        layout=ir.FixedLayout(torch.device("cpu"), dtype, shape, stride, offset),
    )


@pytest.fixture
def graph():
    return GraphLowering(
        torch.fx.symbolic_trace(lambda left, right: left + right),
        is_inference=True,
    )


def make_body(graph, shape, inputs, expression, *, simplify=False):
    """Construct the native store LoopBody, optionally applying loop transforms."""
    shape = list(map(sympy.sympify, shape))
    graph.graph_inputs = {
        name: buffer(name, list(map(sympy.sympify, sizes)))
        for name, sizes in inputs.items()
    }
    with V.set_graph_handler(graph):
        loaders = {name: buf.make_loader() for name, buf in graph.graph_inputs.items()}
        pointwise = ir.Pointwise(
            device=torch.device("cpu"),
            dtype=torch.float32,
            ranges=shape,
            inner_fn=lambda index: expression(loaders, index),
        )
        output = ir.ComputedBuffer(
            name="result",
            layout=ir.FixedLayout(torch.device("cpu"), torch.float32, shape),
            data=pointwise,
        )
        graph.name_to_buffer["result"] = output
        if simplify:
            sizes, body = output.simplify_and_reorder()
        else:
            sizes, body, _ = output.get_default_sizes_body()
    assert isinstance(body, LoopBody)
    assert not sizes[1]
    return sizes[0], body


class AccessRecorder(DefaultHandler):
    def __init__(self, graph, output_shape):
        self.graph = graph
        self.output_shape = output_shape
        self.accesses = []

    def _default(self, name, args, kwargs):
        assert name == "add"
        return "sum"

    def load(self, name, index):
        self.accesses.append(
            (
                name,
                plan_access(self.graph, name, index, LINEAR_INDEX, self.output_shape),
            )
        )
        return name

    def store(self, name, index, value, mode=None):
        assert mode is None
        self.accesses.append(
            (
                name,
                plan_access(self.graph, name, index, LINEAR_INDEX, self.output_shape),
            )
        )


@pytest.mark.parametrize("shape", [(), (1,), (65,), (2, 65), (2, 3, 65), (2, 1, 65)])
def test_static_shape_preserves_rank(shape):
    result = static_shape(buffer("input", shape))
    assert result == shape
    assert all(type(s) is int for s in result)


@pytest.mark.parametrize("shape", [(0,), (0, 3), (2, 0, 3), (2, 3, 0)])
def test_static_shape_accepts_torch_empty_strides(shape):
    tensor = torch.empty(shape)
    assert tensor.is_contiguous()
    assert static_shape(buffer("empty", shape, stride=tensor.stride())) == shape


@pytest.mark.parametrize("singleton_stride", [0, 999])
def test_static_shape_uses_torch_singleton_stride_semantics(singleton_stride):
    tensor = torch.empty_strided((2, 1, 65), (65, singleton_stride, 1))
    assert tensor.is_contiguous()
    assert static_shape(buffer("input", tensor.shape, stride=tensor.stride())) == (
        2,
        1,
        65,
    )


@pytest.mark.parametrize(
    "shape, kwargs, message",
    [
        ((2, 65), {"dtype": torch.float64}, "unsupported dtype"),
        ((2, 65), {"stride": (1, 2)}, "contiguous"),
        ((65,), {"stride": (2,)}, "contiguous"),
        ((2, 65), {"stride": (0, 1)}, "static contiguous strides"),
        ((65,), {"stride": (-1,)}, "static contiguous strides"),
        ((65,), {"offset": 1}, "zero offset"),
        ((), {"offset": 1}, "zero offset"),
        ((sympy.Symbol("n", integer=True, positive=True),), {}, "static"),
        ((65,), {"stride": (sympy.Symbol("s", integer=True),)}, "static"),
        ((65,), {"offset": sympy.Symbol("offset", integer=True)}, "zero offset"),
    ],
)
def test_static_shape_rejects_unsupported_layouts(shape, kwargs, message):
    with pytest.raises(NotImplementedError, match=message):
        static_shape(buffer("bad", shape, **kwargs))


@pytest.mark.parametrize(
    "shape", [(65,), (2, 65), (2, 3, 65), (2, 3, 129), (2, 1, 65), (1,)]
)
def test_loop_indices_match_torch_unravel(shape):
    indices = loop_indices(shape, LINEAR_INDEX)
    assert len(indices) == len(shape)
    assert all(isinstance(index, sympy.Expr) for index in indices)
    samples = torch.tensor(sorted({0, prod(shape) // 2, prod(shape) - 1}))
    expected = torch.unravel_index(samples, shape)
    for axis, expr in enumerate(indices):
        assert [int(expr.subs(LINEAR_INDEX, int(i))) for i in samples] == expected[
            axis
        ].tolist()


@pytest.mark.parametrize("shape", [(), (0,), (2, 0, 65), (2, 3, 0)])
def test_loop_indices_scalar_and_empty_domains_do_not_divide_by_zero(shape):
    assert loop_indices(shape, LINEAR_INDEX) == [sympy.S.Zero] * len(shape)


@pytest.mark.parametrize("sizes", [(sympy.Symbol("n", integer=True),), (-1,)])
def test_loop_indices_reject_dynamic_or_negative_ranges(sizes):
    with pytest.raises(NotImplementedError, match="static nonnegative"):
        loop_indices(sizes, LINEAR_INDEX)


@pytest.mark.parametrize("shape", [(), (1,), (65,), (2, 65), (2, 3, 65), (2, 1, 65)])
@pytest.mark.parametrize("simplify", [False, True])
def test_dense_and_scalar_access_after_real_loopbody_replay(graph, shape, simplify):
    sizes, body = make_body(
        graph,
        shape,
        {"bias": shape},
        lambda load, index: load["bias"](index),
        simplify=simplify,
    )
    recorder = AccessRecorder(graph, shape)
    with V.set_graph_handler(graph), V.set_ops_handler(recorder):
        body(loop_indices(sizes, LINEAR_INDEX), [])
    kind = "scalar" if prod(shape) == 1 else "dense"
    assert recorder.accesses == [
        ("bias", Access(kind, shape, prod(shape), torch.float32)),
        ("result", Access(kind, shape, prod(shape), torch.float32)),
    ]


@pytest.mark.parametrize("shape", [(2, 3, 65), (2, 3, 129)])
@pytest.mark.parametrize("order", list(permutations(("bias", "input_99", "tensor_17"))))
@pytest.mark.parametrize("simplify", [False, True])
def test_real_loopbody_bias_scalar_and_operand_order(graph, shape, order, simplify):
    # Deliberately call the dense tensor "bias"; names have no semantic role.
    inputs = {"bias": shape, "input_99": (shape[-1],), "tensor_17": ()}

    def expression(load, index):
        args = {"bias": index, "input_99": index[-1:], "tensor_17": []}
        values = [load[name](args[name]) for name in order]
        return ops.add(ops.add(values[0], values[1]), values[2])

    sizes, body = make_body(graph, shape, inputs, expression, simplify=simplify)
    recorder = AccessRecorder(graph, shape)
    with V.set_graph_handler(graph), V.set_ops_handler(recorder):
        body(loop_indices(sizes, LINEAR_INDEX), [])
    expected = {
        "bias": Access("dense", shape, prod(shape), torch.float32),
        "input_99": Access("bias", (shape[-1],), shape[-1], torch.float32),
        "tensor_17": Access("scalar", (), 1, torch.float32),
    }
    assert recorder.accesses == [(name, expected[name]) for name in order] + [
        ("result", Access("dense", shape, prod(shape), torch.float32))
    ]


@pytest.mark.parametrize("width", [65, 129])
def test_plan_access_joins_native_floor_div_and_modular_indexing(graph, width):
    graph.graph_inputs = {"input": buffer("input", (2, width))}
    index = width * FloorDiv(LINEAR_INDEX, width) + ModularIndexing(
        LINEAR_INDEX, 1, width
    )
    assert plan_access(graph, "input", index, LINEAR_INDEX, (2, width)) == Access(
        "dense", (2, width), 2 * width, torch.float32
    )


@pytest.mark.parametrize("width", [65, 129])
@pytest.mark.parametrize("modulo", [sympy.Mod, lambda i, d: ModularIndexing(i, 1, d)])
def test_plan_access_accepts_sympy_and_native_bias_modulo(graph, width, modulo):
    graph.graph_inputs = {"input": buffer("input", (width,))}
    assert plan_access(
        graph, "input", modulo(LINEAR_INDEX, width), LINEAR_INDEX, (2, 3, width)
    ) == Access("bias", (width,), width, torch.float32)


@pytest.mark.parametrize(
    "length,period,shift", [(391, 65, 0), (390, 64, 0), (390, 65, 1)]
)
def test_flat_bias_requires_complete_unshifted_periods(graph, length, period, shift):
    graph.graph_inputs = {"input": buffer("input", (65,))}
    index = ModularIndexing(LINEAR_INDEX + shift, 1, period)
    with pytest.raises(NotImplementedError, match="unsupported index"):
        plan_access(
            graph, "input", index, LINEAR_INDEX, (length,), allow_flat_bias=True
        )


@pytest.mark.parametrize("shape", [(), (1,), (1, 1)])
def test_plan_access_accepts_single_element_tensors(graph, shape):
    graph.graph_inputs = {"input": buffer("input", shape)}
    assert plan_access(
        graph, "input", sympy.S.Zero, LINEAR_INDEX, (2, 3, 65)
    ) == Access("scalar", shape, 1, torch.float32)


def test_bool_access_requires_explicit_simd_support(graph):
    mask = buffer("mask", (65,), dtype=torch.bool)
    graph.graph_inputs = {"mask": mask}
    args = (graph, "mask", LINEAR_INDEX, LINEAR_INDEX, (65,))
    assert plan_access(*args, dtypes=SIMD_DTYPES).dtype == torch.bool
    with pytest.raises(NotImplementedError, match="unsupported dtype"):
        plan_access(*args)
    with pytest.raises(NotImplementedError, match="unsupported dtype"):
        static_shape(buffer("fp32", (65,)), dtypes=())


def test_plan_access_uses_ranges_for_scalar_index(graph):
    graph.graph_inputs = {"input": buffer("input", ())}
    assert plan_access(
        graph, "input", FloorDiv(LINEAR_INDEX, 390), LINEAR_INDEX, (2, 3, 65)
    ) == Access("scalar", (), 1, torch.float32)


def test_dense_access_may_have_a_different_tensor_rank(graph):
    graph.graph_inputs = {"input": buffer("input", (390,))}
    assert plan_access(
        graph, "input", LINEAR_INDEX, LINEAR_INDEX, (2, 3, 65)
    ) == Access("dense", (390,), 390, torch.float32)


def test_rope_pairs_stay_inside_the_source_slice(graph):
    shape = (13, 128)
    graph.graph_inputs = {"input": buffer("input", shape)}
    index = 64 * FloorDiv(LINEAR_INDEX, 16) + ModularIndexing(LINEAR_INDEX, 1, 16) + 48
    access = plan_access(graph, "input", index, LINEAR_INDEX, (1, 13, 2, 8, 2))
    assert access.row_slice.stride == 1
    assert [
        int(access.row_slice.start.subs(ROW, row)) for row in range(13 * 2 * 8)
    ] == [64 * (row // 8) + 2 * (row % 8) + 48 for row in range(13 * 2 * 8)]


@pytest.mark.parametrize("tokens", [1, 13])
def test_split_tail_reads_only_the_selected_columns(graph, tokens):
    graph.graph_inputs = {"input": buffer("input", (tokens, 24))}
    output = (1, tokens, 4, 4)
    _, token, row, column = loop_indices(output, LINEAR_INDEX)
    access = plan_access(
        graph, "input", 24 * token + 4 * row + column + 8, LINEAR_INDEX, output
    )
    assert access.row_slice.stride == 1
    assert [int(access.row_slice.start.subs(ROW, r)) for r in range(tokens * 4)] == [
        token * 24 + row * 4 + 8 for token in range(tokens) for row in range(4)
    ]


@pytest.mark.parametrize(
    ("shape", "index", "origin", "stride"),
    [
        ((390,), sympy.S.Zero, sympy.S.Zero, 0),
        ((390,), ModularIndexing(LINEAR_INDEX, 1, 65), sympy.S.Zero, 1),
        ((1, 65), ModularIndexing(LINEAR_INDEX, 1, 65), sympy.S.Zero, 1),
        ((2, 1), FloorDiv(LINEAR_INDEX, 195), FloorDiv(ROW, 3), 0),
    ],
)
def test_regular_read_broadcasts(graph, shape, index, origin, stride):
    graph.graph_inputs = {"input": buffer("input", shape)}
    access = plan_access(graph, "input", index, LINEAR_INDEX, (2, 3, 65))
    assert access.row_slice == RowSlice(origin, stride)


@pytest.mark.parametrize(
    "shape, index",
    [
        ((390,), LINEAR_INDEX + 1),
        ((390,), 389 - LINEAR_INDEX),
        ((389,), LINEAR_INDEX),
        ((65,), LINEAR_INDEX),
        ((65,), ModularIndexing(LINEAR_INDEX + 1, 1, 65)),
        ((65,), ModularIndexing(LINEAR_INDEX, 1, 64)),
        ((65,), FloorDiv(LINEAR_INDEX, 6)),
        ((), sympy.S.One),
        ((), LINEAR_INDEX),
        ((390,), sympy.Symbol("unknown", integer=True)),
        ((390,), sympy.Function("unknown")(LINEAR_INDEX)),
    ],
)
def test_plan_access_rejects_unknown_indices_and_arbitrary_broadcast(
    graph, shape, index
):
    graph.graph_inputs = {"input": buffer("input", shape)}
    with pytest.raises(NotImplementedError, match="unsupported index"):
        plan_access(graph, "input", index, LINEAR_INDEX, (2, 3, 65))


@pytest.mark.parametrize("kwargs", [{"stride": (2,)}, {"offset": 1}])
def test_plan_access_checks_layout_before_classifying(graph, kwargs):
    graph.graph_inputs = {"input": buffer("input", (65,), **kwargs)}
    with pytest.raises(NotImplementedError, match="contiguous|zero offset"):
        plan_access(graph, "input", LINEAR_INDEX, LINEAR_INDEX, (65,))
