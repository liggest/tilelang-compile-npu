"""CPU tests of the ACLGraph comparison group and its timing protocol."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import tilelang_compile_npu as tlcn
from benchmarks import measure, run


def test_aclgraph_compile_options_keep_distinct_backends(monkeypatch):
    monkeypatch.setattr(torch, "compile", lambda model, **kwargs: kwargs)
    monkeypatch.setattr(tlcn, "install", lambda: None)
    common = {"fullgraph": True, "dynamic": False}
    with torch.inference_mode():
        assert measure.compile_model(None, "eager", aclgraph=True) == {
            "backend": "eager",
            **common,
        }
        assert measure.compile_model(None, "npugraph_ex", aclgraph=True) == {
            "backend": "npugraph_ex",
            "options": {
                "post_grad_custom_post_pass": measure._sync_inference_attention
            },
            **common,
        }
    assert measure.npugraph_ex_options() == {}
    for name in ("ascend", "pto", "triton"):
        options = measure.inductor_options(name)
        assert "tilelang_npugraph_ex" not in options
        assert "triton.cudagraphs" not in options
        kwargs = measure.compile_model(None, name, aclgraph=True)
        key = "triton.cudagraphs" if name == "triton" else "tilelang_npugraph_ex"
        assert kwargs["backend"] == "inductor"
        assert kwargs["options"] == {**options, key: True}


def test_npugraph_ex_syncs_only_native_attention_without_dropout():
    op = torch.ops.npu.npu_fusion_attention.default
    graph = torch.fx.Graph()
    q = graph.placeholder("q")
    args = (q, q, q, 12, "BNSD")
    default = graph.call_function(op, args)
    keyword = graph.call_function(op, args, {"sync": False, "scale": 0.125})
    dropout = graph.call_function(op, args, {"keep_prob": 0.8})
    dynamic = graph.call_function(op, args, {"keep_prob": graph.placeholder("prob")})
    other = graph.call_function(torch.relu, (q,))

    schema = op._schema.arguments
    positional = (*args, *(a.default_value for a in schema[len(args) :]))
    native = graph.call_function(op, positional)
    graph.output((default, keyword, dropout, dynamic, other, native))
    gm = torch.fx.GraphModule({}, graph)
    with torch.inference_mode():
        apply = measure.npugraph_ex_options()["post_grad_custom_post_pass"]
    apply(gm, (), None)
    graph.lint()
    assert default.kwargs == {"sync": True}
    assert keyword.kwargs == {"sync": True, "scale": 0.125}
    assert dropout.kwargs == {"keep_prob": 0.8}
    assert "sync" not in dynamic.kwargs
    assert other.args == (q,) and not other.kwargs
    expected = list(positional)
    expected[[a.name for a in schema].index("sync")] = True
    assert native.args == tuple(expected) and not native.kwargs


class FakeGraph:
    def replay(self):
        pass


@pytest.mark.parametrize(
    ("behavior", "error", "reason"),
    [
        ("skip", RuntimeError, "No NPUGraph replay"),
        ("recapture", RuntimeError, "Different NPUGraph"),
        ("stale", AssertionError, "Output leaf"),
    ],
)
def test_replay_check_rejects_fallback_recapture_and_stale_outputs(
    monkeypatch, behavior, error, reason
):
    monkeypatch.setattr(torch.npu, "NPUGraph", FakeGraph)
    monkeypatch.setattr(torch.npu, "synchronize", lambda: None)
    graph = FakeGraph()
    original = FakeGraph.replay

    def compiled(x):
        if behavior == "recapture":
            FakeGraph().replay()
        elif behavior != "skip":
            graph.replay()
        return x if behavior != "stale" else torch.zeros_like(x)

    with pytest.raises(error, match=reason):
        measure.check_replay(
            compiled,
            lambda x: x,
            (torch.zeros(2),),
            (torch.ones(2),),
            {},
            require_replay=True,
        )
    assert FakeGraph.replay is original


def test_graph_samples_split_host_and_synchronization(monkeypatch):
    ticks = iter((0, 1000, 4000, 4100, 7100, 13100))
    monkeypatch.setattr(measure, "perf_counter_ns", lambda: next(ticks))
    monkeypatch.setattr(torch.npu, "synchronize", lambda: None)
    result = measure.measure_graph_samples(lambda: None, (), 2)
    assert result["host_us"] == {"median": 2, "samples": [1, 3]}
    assert result["end_to_end_us"] == {"median": 6.5, "samples": [4, 9]}


def test_replay_profile_checks_each_synchronized_forward(tmp_path):
    trace = tmp_path / "trace_view.json"
    csv = tmp_path / "kernel_details.csv"

    def event(name, ts, **args):
        return {"ph": "X", "name": name, "ts": ts, "args": args}

    events = [
        event("benchmark.boundary", ts, **{"Task Id": i})
        for i, ts in enumerate((0, 100, 200))
    ]
    for start in (0, 100):
        # The CPU and device tracks need not be synchronized.
        events.append(event("benchmark.forward", start + 500))
        events.append(event("Runtime@LaunchKernelV2", start + 501))
        for i in (1, 2):
            events.append(event("MODEL_EXECUTE", start + 10 * i, **{"Model Id": i}))
        for offset, model in ((5, 4294967295), (11, 1), (21, 2)):
            events.append(
                event(
                    "kernel",
                    start + offset,
                    **{"Task Type": "AI_VECTOR_CORE", "Model Id": model},
                )
            )
    trace.write_text(json.dumps(events))
    rows = "Name,Accelerator Core,Start Time(us),Duration(us)\n" + "".join(
        f"{name},AI_VECTOR_CORE,{start + offset},1\n"
        for start in (0, 100)
        for offset, name in [(5, "copy"), (11, "first"), (21, "second")]
    )
    csv.write_text(rows)

    def validate():
        return measure.validate_trace(trace, 2, 6, replays=2, csv_path=csv)

    assert validate() == 2
    csv.write_text(rows.replace("121,1", "22,1"))
    with pytest.raises(measure.IncompleteProfileError, match="device events"):
        validate()
    csv.write_text(rows)
    events[-1]["args"]["Model Id"] = 4294967295
    trace.write_text(json.dumps(events))
    with pytest.raises(measure.IncompleteProfileError, match="Missing device kernels"):
        validate()
    events.pop(-4)
    trace.write_text(json.dumps(events))
    with pytest.raises(measure.IncompleteProfileError, match="MODEL_EXECUTE"):
        validate()


def test_profile_retry_recaptures_and_excludes_warmup(monkeypatch, tmp_path):
    attempts = []

    def capture(compiled, inputs, calls, directory, metrics, *, replay, capture_warmup):
        attempts.append((compiled, capture_warmup))
        assert replay
        if not capture_warmup:
            raise measure.IncompleteProfileError("graph tasks missing")
        path = Path(directory) / "session/ASCEND_PROFILER_OUTPUT"
        path.mkdir(parents=True)
        events = [
            ("Runtime@LaunchKernel", 2, {}),
            ("benchmark.boundary", 10, {"Task Id": 1}),
            ("benchmark.forward", 11, {}),
            ("MODEL_EXECUTE", 12, {"Model Id": 1}),
            ("add", 13, {"Task Type": "AI_VECTOR_CORE", "Model Id": 1}),
            ("benchmark.boundary", 20, {"Task Id": 2}),
        ]
        (path / "trace_view.json").write_text(
            json.dumps(
                [dict(ph="X", name=name, ts=ts, args=args) for name, ts, args in events]
            )
        )
        (path / "kernel_details.csv").write_text(
            "Name,Accelerator Core,Start Time(us),Duration(us)\n"
            "warmup,AI_VECTOR_CORE,3,100\n"
            "add,AI_VECTOR_CORE,13,2\n"
        )

    monkeypatch.setattr(measure, "capture_profile", capture)
    monkeypatch.setattr(torch._dynamo, "reset", lambda: None)
    artifacts = tmp_path / "artifacts"
    result = measure.profile_kernels("old", (), 1, artifacts, True, 1, lambda: "fresh")
    assert attempts == [("old", False), ("fresh", True)]
    assert result["recaptured"] and result["sum_per_call_us"] == 2
    assert result["runtime_launches"] == 0
    assert "warmup" not in (artifacts / "kernel_details.csv").read_text()


@pytest.mark.parametrize("flag", ["--aclgraph", "--npugraph_ex"])
def test_aclgraph_runner_profiles_replay_without_overwriting(
    monkeypatch, tmp_path, flag
):
    monkeypatch.setenv("TLCN_NPUGRAPH_EX", "1")
    monkeypatch.setenv("TORCHINDUCTOR_NPU_BACKEND", "tilelang")
    monkeypatch.setattr(run.shutil, "which", lambda _: "/bin/msprof")
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda _: None)
    monkeypatch.setattr(torch.npu, "set_device", lambda _: None)
    monkeypatch.setattr(torch.npu, "get_device_name", lambda: "Test")
    monkeypatch.setattr(torch.npu, "synchronize", lambda: None)
    monkeypatch.setattr(torch.npu, "NPUGraph", FakeGraph)
    monkeypatch.setattr(measure, "prepare_triton", lambda: False)
    monkeypatch.setattr(measure, "package_versions", lambda _: {})
    monkeypatch.setattr(tlcn, "install", lambda: None)

    def profile(compiled, inputs, calls, artifacts, trace, replays, rebuild):
        assert bool(rebuild) == bool(replays)
        assert trace and calls == 5
        assert replays == (0 if artifacts.name == "eager" else 2)
        return {"sum_per_call_us": 2.0 if replays else 4.0}

    monkeypatch.setattr(measure, "profile_kernels", profile)
    script = tmp_path / "case.py"
    script.write_text(
        "import torch\n"
        "from benchmarks.cases import Case, Suite\n"
        "def inputs(*,generator,device):\n"
        "    return (torch.rand(8, generator=generator),)\n"
        "SUITE = Suite('sample', {'relu': Case(torch.relu, inputs)})\n"
    )

    def compile_model(model, backend, compile_options, *, aclgraph):
        assert aclgraph
        graphs = [] if backend == "eager" else [FakeGraph(), FakeGraph()]

        def compiled(x):
            for graph in graphs:
                graph.replay()
            return model(x)

        return compiled

    def worker(command, *, env, **kwargs):
        assert "TLCN_NPUGRAPH_EX" not in env
        assert "TORCHINDUCTOR_NPU_BACKEND" not in env
        assert "--aclgraph" in command
        return SimpleNamespace(
            returncode=run.main(command[command.index("--worker") :])
        )

    monkeypatch.setattr(measure, "compile_model", compile_model)
    monkeypatch.setattr(run.subprocess, "run", worker)
    argv = [
        flag,
        "--suite",
        str(script),
        "--output-dir",
        str(tmp_path),
        "--samples",
        "2",
        "--profile-calls",
        "5",
        "--trace",
        "--warmup-ms",
        "1",
    ]
    assert run.main(argv) == 0
    assert os.environ["TLCN_NPUGRAPH_EX"] == "1"
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["aclgraph"] is True
    assert list(report["runs"]) == ["eager", "npugraph_ex", "triton", "ascend", "pto"]
    for name, worker_report in report["runs"].items():
        result = worker_report["cases"]["sample/relu"]
        assert result["status"] == "ok"
        assert len(result["host_us"]["samples"]) == 2
        assert len(result["end_to_end_us"]["samples"]) == 2
        assert result["replays_per_call"] == (0 if name == "eager" else 2)
        assert result["kernel_csv"].endswith(f"{name}/kernel_details.csv")
        assert result["trace"].endswith(f"{name}/trace_view.json")
    markdown = (tmp_path / "report.md").read_text()
    assert report["profile_calls"] == 5
    assert "Kernel sum" in markdown and "2.000 | 2.00×" in markdown
    assert "Host median" in markdown
    assert "Replays/call" in markdown
    assert "torch.compile / npugraph_ex" in markdown
    assert "`sync=True`" in markdown
    assert "Inductor / Triton-Ascend + ACLGraph" in markdown
    assert "Inductor / TileLang / PTO + ACLGraph" in markdown
    with pytest.raises(SystemExit, match="2"):
        run.main(argv)
