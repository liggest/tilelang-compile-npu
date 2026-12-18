"""CPU tests of the ACLGraph comparison group and its timing protocol."""

import json
import os
from types import SimpleNamespace

import pytest
import torch

import tilelang_compile_npu as tlcn
from benchmarks import measure, run


def test_aclgraph_compile_options_keep_distinct_backends(monkeypatch):
    monkeypatch.setattr(torch, "compile", lambda model, **kwargs: kwargs)
    monkeypatch.setattr(tlcn, "install", lambda: None)
    for name in ("eager", "npugraph_ex"):
        assert measure.compile_model(None, name, aclgraph=True) == {
            "backend": name,
            "fullgraph": True,
            "dynamic": False,
        }
    for name in ("ascend", "pto", "triton"):
        options = measure.inductor_options(name)
        assert "tilelang_npugraph_ex" not in options
        assert "triton.cudagraphs" not in options
        kwargs = measure.compile_model(None, name, aclgraph=True)
        key = "triton.cudagraphs" if name == "triton" else "tilelang_npugraph_ex"
        assert kwargs["backend"] == "inductor"
        assert kwargs["options"] == {**options, key: True}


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


@pytest.mark.parametrize(
    "flag", [["--trace"], ["--op-analysis"], ["--profile-calls", "5"]]
)
def test_graph_mode_rejects_kernel_profiler_flags(flag, capsys):
    with pytest.raises(SystemExit, match="2"):
        run.main(["--aclgraph", *flag])
    assert "--aclgraph does not support" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--aclgraph", "--npugraph_ex"])
def test_aclgraph_runner_checks_replay_without_profiling_or_overwriting(
    monkeypatch, tmp_path, flag
):
    monkeypatch.setenv("TLCN_NPUGRAPH_EX", "1")
    monkeypatch.setenv("TORCHINDUCTOR_NPU_BACKEND", "tilelang")
    monkeypatch.setattr(run.shutil, "which", lambda _: None)
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda _: None)
    monkeypatch.setattr(torch.npu, "set_device", lambda _: None)
    monkeypatch.setattr(torch.npu, "get_device_name", lambda: "Test")
    monkeypatch.setattr(torch.npu, "synchronize", lambda: None)
    monkeypatch.setattr(torch.npu, "NPUGraph", FakeGraph)
    monkeypatch.setattr(measure, "prepare_triton", lambda: False)
    monkeypatch.setattr(measure, "package_versions", lambda _: {})
    monkeypatch.setattr(tlcn, "install", lambda: None)
    monkeypatch.setattr(measure, "profile_kernels", lambda *_: pytest.fail("profile"))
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
        assert "kernel_csv" not in result
    markdown = (tmp_path / "report.md").read_text()
    assert "Kernel sum" not in markdown
    assert "Host median" in markdown
    assert "Replays/call" in markdown
    assert "torch.compile / npugraph_ex" in markdown
    assert "Inductor / Triton-Ascend + ACLGraph" in markdown
    assert "Inductor / TileLang / PTO + ACLGraph" in markdown
    with pytest.raises(SystemExit, match="2"):
        run.main(argv)
