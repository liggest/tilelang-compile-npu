"""Exercise layout selection without launching an NPU kernel."""

import operator

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from tilelang_compile_npu.attention import AttentionLayoutPass


@pytest.mark.parametrize(
    "case", ["plain", "shared_input", "extra_output", "dropout", "strided", "no_copy"]
)
def test_attention_layout(case):
    import torch_npu  # noqa: F401

    op = torch.ops.npu.npu_fusion_attention.default
    graph = torch.fx.Graph()

    def swap(x):
        return graph.call_function(torch.ops.aten.permute.default, (x, [0, 2, 1, 3]))

    with FakeTensorMode():
        inputs = [graph.placeholder(name) for name in ("q", "k", "v")]
        for node, heads in zip(inputs, (8, 4, 4), strict=True):
            data = torch.empty(2, 48, heads, 64, device="npu:0")
            if case == "strided" and node is inputs[0]:
                data = data.transpose(0, 1).contiguous().transpose(0, 1)
            node.meta["val"] = data
        views = [swap(node) for node in inputs]
        for node, view in zip(inputs, views, strict=True):
            view.meta["val"] = node.meta["val"].transpose(1, 2)
        keep = 0.9 if case == "dropout" else 1.0
        args = (*views, 8, "BNSD", None, None, None, 0.125, keep)
        attention = graph.call_function(op, args)
        attention.meta["eager_input_vals"] = (
            torch.fx.map_arg(args, lambda n: n.meta["val"]),
            {},
        )
        score = graph.call_function(operator.getitem, (attention, 0))
        score.meta["val"] = views[0].meta["val"].contiguous()
        attention.meta["val"] = (score.meta["val"], None)
        output = swap(score)
        if case != "no_copy":
            output = graph.call_function(
                torch.ops.aten.clone.default,
                (output,),
                {"memory_format": torch.contiguous_format},
            )
            output.meta["val"] = inputs[0].meta["val"].contiguous()
        extra = {"shared_input": views[0], "extra_output": score}.get(case)
        graph.output((output, extra))
        gm = torch.fx.GraphModule({}, graph)
        before = str(graph)
        AttentionLayoutPass()(gm)
        graph.lint()
        if case not in ("plain", "shared_input"):
            assert str(graph) == before
            return
        assert attention.args == (*inputs, 8, "BSND", *args[5:])
        fake_args, _ = attention.meta["eager_input_vals"]
        assert fake_args[4] == "BSND"
        assert all(value.is_contiguous() for value in fake_args[:3])
        assert attention.meta["val"][0] is score.meta["val"]
        assert score.meta["val"].shape == (2, 48, 8, 64)
        assert next(n for n in graph.nodes if n.op == "output").args == (
            (score, extra),
        )
        assert (views[0] in graph.nodes) == (case == "shared_input")
