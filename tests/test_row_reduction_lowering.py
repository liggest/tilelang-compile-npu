"""Negative cases must retain an ATen fallback before candidate scheduling."""

from types import SimpleNamespace

import pytest
import torch
from torch._inductor import decomposition, ir, lowering
from torch._inductor.virtualized import V

from tilelang_compile_npu.lowering.group_norm import _group_norm
from tilelang_compile_npu.lowering.row_reduction import (
    _extrema_order,
    _product_order,
    lower_row_reduction,
    suffix_width,
)
from tilelang_compile_npu.triton_decomposition_compat import (
    register_tilelang_decompositions,
)

aten = torch.ops.aten


def inputs(value):
    graph = torch.fx.Graph()
    arg = graph.placeholder("x")
    arg.meta["val"] = value
    node = graph.call_function(aten.any.default, (arg,))
    layout = ir.FixedLayout(torch.device("npu"), value.dtype, list(value.shape))
    x = ir.TensorBox.create(ir.InputBuffer(name="x", layout=layout))
    return SimpleNamespace(current_node=node, is_inference=True), x


@pytest.mark.parametrize(
    "dim,expected",
    [
        (None, 24),
        (-1, 4),
        ([1, 2], 12),
        ([-2, -1], 12),
        ([1, 1], None),
        ([0, 2], None),
        ([2, 1], 12),
        ([-1, 1], 12),
        ([1, -2], None),
        ([-4, 2], None),
        ([2, 3], None),
    ],
)
def test_suffix_checks_the_axis_set_not_its_order(dim, expected):
    graph, x = inputs(torch.empty(2, 3, 4))
    with V.set_graph_handler(graph):
        assert suffix_width(x, dim) == expected
        graph.is_inference = False
        assert suffix_width(x, dim) is None


def test_row_lowerings_preserve_native_promotion_layout_and_empty_semantics(
    monkeypatch,
):
    def fallback(op, add_to_fallback_set):
        assert not add_to_fallback_set
        return lambda *args, **kwargs: op

    monkeypatch.setattr(lowering, "fallback_handler", fallback)
    for op, value, options in (
        (aten.any.dim, torch.empty(2, 0), {}),
        (aten.any.dim, torch.empty(3, 7, dtype=torch.uint8), {}),
        (aten.any.dim, torch.empty(65536, 65536, device="meta"), {}),
        (aten.prod.dim_int, torch.empty(32, 7), {}),
        (aten.prod.dim_int, torch.empty(3, 7), {"dtype": torch.float64}),
        (aten.prod.dim_int, torch.empty(3, 7, dtype=torch.int32), {}),
        (aten.argmax.default, torch.empty(3, 7).T, {}),
        (aten.max.dim, torch.empty(3, 7)[1:], {}),
        (aten.min.dim, torch.empty(3, 7, dtype=torch.float16), {}),
        (aten.max.dim, torch.empty(3, 65537), {}),
    ):
        graph, x = inputs(value)
        with V.set_graph_handler(graph):
            assert lower_row_reduction(op)(x, -1, **options) is op


def test_native_group_norm_boundary_rejects_unsupported_inputs():
    shape = (2, 4, 8, 8)
    for value, g in (
        (torch.empty(shape, dtype=torch.bfloat16), 2),
        (torch.empty(shape, memory_format=torch.channels_last), 2),
        (torch.empty(shape), 3),
        (torch.empty(2, 4, 32, 64), 1),
    ):
        graph, x = inputs(value)
        with V.set_graph_handler(graph):
            assert (
                _group_norm(x, None, None, 2, 4, value[0, 0].numel(), g, 1e-5) is None
            )


def test_native_group_norm_boundary_is_scoped_to_tilelang(monkeypatch):
    import torch_npu._inductor  # noqa: F401

    op = aten.native_group_norm.default

    def original(x):
        return "upstream"

    monkeypatch.setattr(torch._refs, "native_group_norm", original)
    monkeypatch.setattr(decomposition, "decompositions", {op: original})
    register_tilelang_decompositions()
    rule = decomposition.decompositions[op]
    npu = SimpleNamespace(device=torch.device("npu"))
    cpu = SimpleNamespace(device=torch.device("cpu"))
    for backend in ("tilelang", "triton", "tilelang"):
        monkeypatch.setenv("TORCHINDUCTOR_NPU_BACKEND", backend)
        assert rule(cpu) == "upstream"
        assert rule(npu) == (NotImplemented if backend == "tilelang" else "upstream")


@pytest.mark.parametrize(
    "rows,width,supported",
    [
        (55, 3583, True),
        (55, 3584, False),
        (56, 3584, True),
        (5, 4097, False),
        (96, 4097, True),
        (96, 16385, False),
    ],
)
def test_paired_extrema_preserve_split_r_zero_order(
    monkeypatch, rows, width, supported
):
    monkeypatch.setattr(
        torch.npu,
        "get_device_properties",
        lambda _: SimpleNamespace(vector_core_num=56),
    )
    _, x = inputs(torch.empty(rows, width))
    assert _extrema_order(x, width) is supported


@pytest.mark.parametrize("eps", [0.0, -1e-5, 1e-50, 1e-40, 1e-38, float("nan")])
def test_group_norm_retains_native_epsilon_checks(eps):
    graph, x = inputs(torch.ones(2, 8, 35))
    with V.set_graph_handler(graph):
        assert _group_norm(x, None, None, 2, 8, 35, 4, eps) is None


@pytest.mark.parametrize(
    "rows,width,eligible",
    [
        (31, 7, True),
        (32, 7, False),
        (128, 1024, False),
        (224, 1024, True),
        (96, 8192, False),
        (96, 8193, True),
        (224, 12288, True),
        (96, 16384, False),
    ],
)
def test_product_uses_partition_instead_of_a_width_cutoff(
    monkeypatch, rows, width, eligible
):
    monkeypatch.setattr(
        torch.npu,
        "get_device_properties",
        lambda _: SimpleNamespace(name="Ascend950PR", vector_core_num=56),
    )
    monkeypatch.setattr(
        "tilelang_compile_npu.lowering.row_reduction.vector_ub_capacity",
        lambda _: 253952,
    )
    _, x = inputs(torch.empty(rows, width))
    assert _product_order(x, width) is eligible
