from types import SimpleNamespace


def test_both_workers_bypass_persisted_graphs(tmp_path, monkeypatch):
    import torch
    from torch._inductor import config

    from benchmarks import measure
    from benchmarks.op_analysis import capture

    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda _: None)
    monkeypatch.setattr(torch.npu, "set_device", lambda _: None)
    monkeypatch.setattr(torch.npu, "get_device_name", lambda: "Test")
    observed = []

    def record_config(*args):
        observed.append((config.fx_graph_cache, config.fx_graph_remote_cache))
        return {"status": "ok"}

    monkeypatch.setattr(measure, "measure_case", record_config)
    monkeypatch.setattr(capture, "capture_case", record_config)
    args = SimpleNamespace(
        device=0, worker="pto", output_dir=tmp_path, profile_calls=1, trace=False
    )
    cases = {"suite/case": object()}
    with config.patch(fx_graph_cache=True, fx_graph_remote_cache=True):
        measure.measure_backend(args, cases, lambda report: None)
        capture.capture_backend(args, cases)
        assert config.fx_graph_cache and config.fx_graph_remote_cache
    assert observed == [(False, False), (False, False)]


def test_wrapper_provenance_excludes_materialized_inputs_and_recovers_gather():
    import torch
    from torch.fx.traceback import NodeSource

    from benchmarks.op_analysis.provenance import call_metadata, graph_nodes
    from tilelang_compile_npu.lowering.indexing import GatherConcatBuffer

    original = torch.fx.Graph()
    x = original.placeholder("x")
    upstream = original.call_function(torch.relu, (x,))
    linear = original.call_function(torch.nn.functional.linear, (upstream, x))
    index = original.call_function(torch.ops.aten.index.Tensor, (x, [x]))
    cat = original.call_function(torch.cat, ([linear, index],))
    original.output(cat)
    nodes = list(graph_nodes(SimpleNamespace(graph=original)))
    lowered = torch.fx.Graph()
    inp = lowered.placeholder("inp")
    mm = lowered.call_function(torch.mm, (inp, inp))
    mm.meta["from_node"] = [NodeSource(linear)]
    gather = lowered.call_function(torch.ops.aten.index.Tensor, (inp, [inp]))
    gather.meta["from_node"] = [NodeSource(index)]
    concat = lowered.call_function(torch.ops.aten.cat.default, ([mm, gather],))
    concat.meta["from_node"] = [NodeSource(cat)]
    template = SimpleNamespace(get_origin_node=lambda: mm, origins=[mm, upstream])
    info = call_metadata([SimpleNamespace(node=template)], nodes)
    assert info["sources"] == [linear.name]
    fused = object.__new__(GatherConcatBuffer)
    fused.origin_node = concat
    info = call_metadata([SimpleNamespace(node=fused)], nodes)
    assert info["sources"] == [index.name, cat.name]
    assert not info["unknown_origins"]
    gather.meta.clear()
    info = call_metadata([SimpleNamespace(node=fused)], nodes)
    assert info["unknown_origins"] == [gather.name]
