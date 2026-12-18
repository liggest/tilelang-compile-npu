"""Native SDPA needs to join the side stream before capture ends on 950PR."""

from types import SimpleNamespace

import pytest
import torch
from torch._inductor import config, lowering
from torch._inductor.virtualized import V

import tilelang_compile_npu as tlcn
from tilelang_compile_npu.lowering.attention import register_attention_lowering


def test_graph_attention_sync_is_scoped_to_inference_without_dropout(monkeypatch):
    op = torch.ops.npu.npu_fusion_attention.default
    monkeypatch.setattr(lowering, "lowerings", {})
    monkeypatch.setattr(
        lowering,
        "fallback_handler",
        lambda *a, **kw: lambda *args, **kwargs: (args, kwargs),
    )
    register_attention_lowering()
    apply = lowering.lowerings[op]
    graph = SimpleNamespace(is_inference=True)
    with V.set_graph_handler(graph), config.patch("triton.cudagraphs", False):
        assert apply(sync=False) == ((), {"sync": False})
        with config.patch("triton.cudagraphs", True):
            assert apply() == ((), {"sync": True})
            assert apply(sync=False) == ((), {"sync": True})
            assert apply(keep_prob=0.5) == ((), {"keep_prob": 0.5})
            # Native callers may pass both keep_prob and sync positionally.
            args = [arg.default_value for arg in op._schema.arguments]
            expected = args.copy()
            expected[[a.name for a in op._schema.arguments].index("sync")] = True
            assert apply(*args) == (tuple(expected), {})
            graph.is_inference = False
            assert apply() == ((), {})


@pytest.mark.npu
def test_sdpa_replays_on_new_inputs(monkeypatch):
    tlcn.install()
    calls = 0
    replay = torch.npu.NPUGraph.replay

    def count_replay(graph):
        nonlocal calls
        calls += 1
        return replay(graph)

    def attention(q, k, v):
        result = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        return result * 0.5 + q

    compiled = torch.compile(
        attention,
        fullgraph=True,
        dynamic=False,
        options={
            "npu_backend": "tilelang",
            "tilelang_npugraph_ex": True,
            "fx_graph_cache": False,
        },
    )
    with torch.inference_mode():
        for i in range(5):
            if i == 2:
                monkeypatch.setattr(torch.npu.NPUGraph, "replay", count_replay)
            inputs = [torch.randn(1, 12, 50, 64, device="npu") for _ in range(3)]
            torch.testing.assert_close(compiled(*inputs), attention(*inputs))
    assert calls == 3
