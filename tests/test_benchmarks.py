"""CPU checks for the benchmark contract; no NPU is used."""

import importlib.util
import json
import sys
from contextlib import contextmanager
from copy import deepcopy
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch._inductor import config
from torch._inductor.debug import DebugContext
from torch._inductor.graph import GraphLowering
from torch._inductor.scheduler import Scheduler
from torch._inductor.virtualized import V
from torch.fx.experimental.proxy_tensor import make_fx

ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "archive" / "stage1"
SPEC = importlib.util.spec_from_file_location("benchmark_compare", ROOT / "compare.py")
compare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compare)
MANIFEST = json.loads((ROOT / "cases.json").read_text())
PROTOCOL = json.loads((ROOT / "protocol.json").read_text())


def wrapper_source(kind="tilelang"):
    frontend = "def main(a, b):\n    T.copy(a, b)\n"
    definition = (
        f"kernel = _tlcn_compile_kernel({frontend!r})"
        if kind == "tilelang"
        else f"kernel = async_compile.triton('main', {frontend!r}, device_str='npu')"
    )
    launch = "kernel(a, out)" if kind == "tilelang" else "kernel.run(a, out, stream=0)"
    return (
        f"{definition}\n"
        "class Runner:\n"
        "    def call(self, args):\n"
        "        a = copy_if_misaligned(args[0])\n"
        "        out = empty_strided((64,), (1,))\n"
        f"        {launch}\n"
        "        out.copy_(a)\n"
        "        extern_kernels.mm(a, a, out=out)\n"
        "        return (out,)\n"
        "def benchmark_compiled_module(args):\n"
        "    kernel.run(args)\n"
    )


def kernel_module():
    return SimpleNamespace(
        kernel=SimpleNamespace(get_kernel_source=lambda: "device kernel")
    )


def test_original_sixteen_cases_and_gate_are_preserved():
    expected = [
        {
            "name": f"{model}_n{length}",
            "model": model,
            "input_shapes": [[length]] * (1 if model == "relu" else 2),
        }
        for model in ("add", "sub", "mul", "relu", "chain")
        for length in (1024, 1025, 1048576)
    ]
    expected.append(
        {
            "name": "bias_chain_2x3x65",
            "model": "chain",
            "input_shapes": [[2, 3, 65], [65]],
        }
    )
    assert MANIFEST["cases"][:16] == expected
    assert len(MANIFEST["cases"]) == 19
    assert PROTOCOL["gate"]["metric"] == "warm_host_ms"
    assert PROTOCOL["gate"]["statistic"] == "median"
    assert PROTOCOL["gate"]["max_tl_over_triton"] == 1.0
    assert "rerun_if_cv_above" not in PROTOCOL["gate"]
    assert PROTOCOL["warmup_calls"] == 10
    assert PROTOCOL["warmup_ms"] == 200
    assert PROTOCOL["samples_per_metric"] == 30


@pytest.mark.parametrize("case", MANIFEST["cases"][16:], ids=lambda case: case["name"])
def test_new_models_really_form_distinct_scheduler_nodes(case, tmp_path):
    inputs = [torch.randn(shape) for shape in case["input_shapes"]]
    model = compare.make_model(torch, case["model"], 0.5)
    output = model(*inputs)
    intermediate = inputs[0] + inputs[1]
    expected = torch.relu(intermediate * inputs[2])
    torch.testing.assert_close(
        output,
        (intermediate, expected) if case["model"] == "fusion_outputs" else expected,
    )
    gm = make_fx(model)(*inputs)
    compare.realize_pointwise(gm.graph)
    graph = GraphLowering(gm, inputs, is_inference=True)
    before, after = [], []

    def capture(nodes, records):
        records.append(compare.scheduler_snapshot(nodes))
        return nodes

    with (
        V.set_graph_handler(graph),
        DebugContext(),
        config.patch(
            inplace_buffers=False,
            _pre_fusion_custom_pass=lambda nodes: capture(nodes, before),
            _post_fusion_custom_pass=lambda nodes: capture(nodes, after),
        ),
    ):
        graph.run(*inputs)
        graph.init_wrapper_code()
        Scheduler(graph.operations)
    result = compare.save_artifacts(
        tmp_path, [(wrapper_source(), kernel_module())], before, after, case
    )
    evidence = json.loads(Path(result["path"]).read_text())
    assert evidence["fusion_verified"], evidence
    assert result["status"] == "ok"


@pytest.mark.parametrize("kind", ["tilelang", "triton"])
def test_sources_and_static_calls_are_auditable_and_ignore_benchmark_helpers(
    kind, tmp_path
):
    source = wrapper_source(kind)
    result = compare.save_artifacts(
        tmp_path, [(source, kernel_module())], [[{}]], [[{}]], {}
    )
    evidence = json.loads(Path(result["path"]).read_text())
    assert result["status"] == "ok"
    wrapper = evidence["wrappers"][0]
    assert (tmp_path / wrapper["source"]).read_text() == source
    assert wrapper["static_counts"] == {
        "kernel": 1,
        "copy": 1,
        "conditional_alignment_copy": 1,
        "extern": 1,
    }
    kernel = wrapper["kernels"]["kernel"]
    assert (tmp_path / kernel["frontend"]).read_text().endswith("T.copy(a, b)\n")
    assert kernel["frontend_copy_call_sites"] == [{"line": 2, "source": "T.copy(a, b)"}]
    if kind == "tilelang":
        assert (tmp_path / kernel["device_source"]).read_text() == "device kernel"
    for call in wrapper["call_sites"]:
        assert call["source"] in source.splitlines()[call["line"] - 1]


def test_single_body_and_missing_observation_cannot_claim_fusion(tmp_path):
    one_body = {"name": "buf0", "loop_body_id": 1}
    before = [[{"children": [one_body], "fused": False}]]
    after = [[{"children": [one_body] * 3, "fused": True}]]
    result = compare.save_artifacts(
        tmp_path,
        [(wrapper_source(), kernel_module())],
        before,
        after,
        MANIFEST["cases"][16],
    )
    assert result["status"] == "error"
    assert not json.loads(Path(result["path"]).read_text())["fusion_verified"]
    assert (
        compare.save_artifacts(tmp_path / "missing", [], [], [], {})["status"]
        == "error"
    )


@pytest.mark.parametrize("warmup_call_ms", [1, 10, 30])
def test_measurement_keeps_hooks_and_artifact_writes_outside_warm_loops(
    monkeypatch, tmp_path, warmup_call_ms
):
    # Real CPU tensors, with host-only stand-ins for compilation and NPU timing.
    # No native compiler, Event or device operation is invoked.
    clock = count(step=1000)
    execution_ns, execution_calls, synchronizations = 0, 0, 0
    monkeypatch.setattr(compare, "perf_counter_ns", lambda: next(clock) + execution_ns)

    def synchronize():
        nonlocal synchronizations
        synchronizations += 1

    wall_timings = []
    wall_call = compare.wall_call

    def synchronized_wall_call(*args):
        before = synchronizations
        output, elapsed = wall_call(*args)
        assert synchronizations == before + 1
        wall_timings.append(elapsed)
        return output, elapsed

    monkeypatch.setattr(compare, "wall_call", synchronized_wall_call)

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing

        def record(self):
            pass

        def synchronize(self):
            pass

        def elapsed_time(self, end):
            return 0.125

    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(synchronize=synchronize, Event=Event)
    )
    observed = []
    collections = []

    def collect():
        assert observed == ["saved"]
        assert execution_calls == 0
        collections.append(True)
        return 7

    monkeypatch.setattr(compare.gc, "collect", collect)

    def original_backend(self, fn, inputs):
        assert config.force_disable_caches
        assert config._pre_fusion_custom_pass is not None
        config._pre_fusion_custom_pass([])
        config._post_fusion_custom_pass([])
        GraphLowering._compile_to_module_lines(
            None, SimpleNamespace(value=wrapper_source())
        )
        return fn

    monkeypatch.setattr(
        torch._TorchCompileInductorWrapper, "__call__", original_backend
    )
    monkeypatch.setattr(
        GraphLowering, "_compile_to_module_lines", lambda self, code: kernel_module()
    )
    save = compare.save_artifacts

    def saved(*args):
        observed.append("saved")
        assert torch._TorchCompileInductorWrapper.__call__ is original_backend
        return save(*args)

    monkeypatch.setattr(compare, "save_artifacts", saved)
    requested = {
        "backend": "inductor",
        "dynamic": False,
        "fullgraph": True,
        "options": {},
    }

    def fake_compile(fn, **kwargs):
        assert kwargs == requested
        ready = False

        def compiled(*inputs):
            nonlocal ready, execution_ns, execution_calls
            if not ready:
                torch._TorchCompileInductorWrapper.__call__(None, fn, inputs)
                ready = True
            else:
                assert observed == ["saved"]
                assert config._pre_fusion_custom_pass is None
                assert config._post_fusion_custom_pass is None
                execution_calls += 1
                execution_ns += warmup_call_ms * 1_000_000 + execution_calls * 1000
            return fn(*inputs)

        return compiled

    monkeypatch.setattr(torch, "compile", fake_compile)
    result, _, _ = compare.measure(
        torch,
        MANIFEST["cases"][0],
        MANIFEST,
        PROTOCOL,
        requested,
        "cpu",
        tmp_path,
        submit_only=True,
    )
    assert collections == [True]
    assert result["prewarm_gc"]["collected"] == 7
    assert result["prewarm_gc"]["elapsed_ms"] == 0.001
    assert result["prewarm_gc"]["enabled_during_sampling"] == compare.gc.isenabled()
    assert result["torch_compile_setup_ms"]["median"] == 0.001
    assert result["backend_compile_ms"] == {"segments": [0.001], "total": 0.001}
    assert result["first_call_ms"]["median"] == 0.003
    warmup = result["warmup"]
    warmup_timings = wall_timings[1 : 1 + warmup["calls"]]
    assert warmup["calls"] >= 10
    assert warmup["elapsed_ms"] >= max(200, sum(warmup_timings))
    if warmup["calls"] > 10:
        assert warmup["elapsed_ms"] - warmup_timings[-1] < 200
    else:
        assert warmup_call_ms == 30
    assert len(wall_timings) == 1 + warmup["calls"] + PROTOCOL["samples_per_metric"]
    # Every iteration synchronizes, and none of its distinct warmup times leak
    # into the measured samples.
    assert result["warm_host_ms"]["samples"] == wall_timings[1 + warmup["calls"] :]
    assert result["warm_host_ms"]["samples"][0] > warmup_timings[-1]
    assert result["device_event_ms"]["median"] == 0.125
    assert len(result["submit_only_ms"]["samples"]) == PROTOCOL["samples_per_metric"]
    assert len(result["warm_host_ms"]["samples"]) == PROTOCOL["samples_per_metric"]


@pytest.mark.parametrize(
    ("level", "metrics", "native_metrics"),
    [
        (1, "pipe", "PipeUtilization"),
        (2, "none", "AiCoreNone"),
        (1, "memory", "Memory"),
        (1, "memory-ub", "MemoryUB"),
    ],
)
def test_profile_forwards_level_and_pmu_without_device_use(
    monkeypatch, tmp_path, level, metrics, native_metrics
):
    import torch_npu.profiler as native

    options, steps, calls = {}, [], []

    @contextmanager
    def profile(**kwargs):
        options.update(kwargs)
        yield SimpleNamespace(step=lambda: steps.append("step"))

    monkeypatch.setattr(native, "profile", profile)
    monkeypatch.setattr(native, "tensorboard_trace_handler", lambda path: path)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(synchronize=lambda: None))
    result = compare.profile_case(
        torch, lambda: calls.append("call"), [], tmp_path, level=level, metrics=metrics
    )
    experimental = options["experimental_config"]
    assert experimental._profiler_level == getattr(
        native.ProfilerLevel, f"Level{level}"
    )
    assert experimental._aic_metrics == getattr(native.AiCMetrics, native_metrics)
    assert experimental._data_simplification is False
    assert steps == ["step"] * 3 and calls == ["call"] * 3
    assert result == {
        "directory": str(tmp_path),
        "calls": 3,
        "level": level,
        "metrics": metrics,
    }


@pytest.mark.parametrize(
    "extra", [[], ["--profile", "--profile-level", "2", "--profile-metrics", "none"]]
)
@pytest.mark.parametrize(
    "settings",
    [None, {"warmup_calls": 1, "warmup_ms": 0, "samples_per_metric": 2}],
)
def test_cli_preserves_old_usage_and_exposes_independent_profile_options(
    monkeypatch, tmp_path, extra, settings
):
    import sys

    protocol = {**PROTOCOL, **(settings or {})}
    monkeypatch.setattr(compare, "__file__", str(tmp_path / "compare.py"))
    compare.write_json(tmp_path / "cases.json", MANIFEST)
    compare.write_json(tmp_path / "protocol.json", protocol)

    def benchmark(args, manifest, protocol):
        assert manifest == MANIFEST
        assert protocol == {**PROTOCOL, **(settings or {})}
        assert args.profile is bool(extra)
        assert args.profile_level == (2 if extra else 1)
        assert args.profile_metrics == ("none" if extra else "pipe")
        assert args.artifacts_dir == tmp_path / "ascend.artifacts"
        return True

    monkeypatch.setattr(compare, "benchmark", benchmark)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare.py",
            "--backend",
            "ascend",
            "--output",
            str(tmp_path / "ascend.json"),
            *extra,
        ],
    )
    with pytest.raises(SystemExit) as outcome:
        compare.main()
    assert outcome.value.code == 0


@pytest.mark.parametrize("backend", ["triton", "ascend", "pto"])
def test_benchmark_initializes_single_thread_cpu_before_measurement(
    monkeypatch, tmp_path, backend
):
    import tilelang_compile_npu as tlcn

    threads = {"intra": 8, "inter": 8}
    monkeypatch.setattr(
        torch, "set_num_threads", lambda count: threads.update(intra=count)
    )
    monkeypatch.setattr(
        torch, "set_num_interop_threads", lambda count: threads.update(inter=count)
    )
    monkeypatch.setattr(torch, "get_num_threads", lambda: threads["intra"])
    monkeypatch.setattr(torch, "get_num_interop_threads", lambda: threads["inter"])
    monkeypatch.setattr(compare.os, "sched_getaffinity", lambda pid: {7, 3})
    monkeypatch.setattr(compare.importlib.metadata, "version", lambda package: "test")
    monkeypatch.delitem(sys.modules, "tilelang", raising=False)
    monkeypatch.setattr(tlcn, "install", lambda: None)

    def initialized(*args):
        assert threads == {"intra": 1, "inter": 1}

    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(set_device=initialized, get_device_name=lambda: "mock"),
    )

    from torch_npu.utils import _dynamo as npu_dynamo

    backend_setups = []

    @contextmanager
    def initialize_backend(selected):
        initialized()
        backend_setups.append(selected)
        yield

    monkeypatch.setattr(npu_dynamo, "_NpuBackendScope", initialize_backend)

    def measure(*args, **kwargs):
        initialized()
        expected = "default" if backend == "triton" else "tilelang"
        assert backend_setups == [expected]
        assert "tilelang" not in sys.modules
        if backend != "triton":
            monkeypatch.setitem(
                sys.modules, "tilelang", SimpleNamespace(__version__="runtime-test")
            )
        return {"status": "ok"}, None, []

    monkeypatch.setattr(compare, "measure", measure)
    args = SimpleNamespace(
        backend=backend,
        device=0,
        case=[MANIFEST["cases"][0]["name"]],
        output=tmp_path / f"{backend}.json",
        artifacts_dir=tmp_path / "artifacts",
        profile=False,
        submit_only=False,
    )
    assert compare.benchmark(args, MANIFEST, PROTOCOL)
    report = json.loads(args.output.read_text())
    if backend != "triton":
        assert report["versions"]["tilelang"] == "runtime-test"
        assert report["versions"]["tilelang_distribution"] == "test"
    assert report["cpu"] == {
        "torch_num_threads": 1,
        "torch_num_interop_threads": 1,
        "affinity": [3, 7],
    }


def reports_for_summary(tmp_path):
    reports = []
    for backend in ("triton", "ascend", "pto"):
        reports.append(
            {
                "backend": backend,
                "manifest": deepcopy(MANIFEST),
                "protocol": deepcopy(PROTOCOL),
                "versions": {"torch": "test", "torch_npu": "test"},
                "device": {"index": 0, "name": "not a real device"},
                "scope": "full_manifest",
                "results": {
                    case["name"]: {
                        "status": "ok",
                        "warm_host_ms": compare.stats([1.0] * 20),
                        "device_event_ms": compare.stats([0.5] * 20),
                        "evidence": {"status": "ok"},
                    }
                    for case in MANIFEST["cases"]
                },
            }
        )
    paths = [tmp_path / f"{report['backend']}.json" for report in reports]
    return reports, paths


@pytest.mark.parametrize(
    "change",
    [
        "none",
        "slow",
        "noisy",
        "previous_cv_rule",
        "missing",
        "subset",
        "exploration",
        "no_evidence",
        "historical",
        "legacy_warmup",
        "legacy_100_samples",
        "empty",
    ],
)
def test_summary_never_accepts_a_subset_or_weakens_the_gate(change, tmp_path):
    reports, paths = reports_for_summary(tmp_path)
    first = MANIFEST["cases"][0]["name"]
    if change == "slow":
        reports[1]["results"][first]["warm_host_ms"] = compare.stats([1.0001] * 20)
    elif change == "noisy":
        reports[1]["results"][first]["warm_host_ms"] = compare.stats([0.5, 1.5] * 10)
    elif change == "previous_cv_rule":
        for report in reports:
            report["protocol"]["gate"]["rerun_if_cv_above"] = 0.1
            report["protocol"]["gate"]["rule"] = "Old, unrequested CV condition"
            report["protocol"]["warmup"] = "Old prose; same counts and duration"
    elif change == "missing":
        del reports[1]["results"][first]
    elif change in {"subset", "empty"}:
        cases = [MANIFEST["cases"][0]] if change == "subset" else []
        for report in reports:
            report["manifest"]["cases"] = cases
            report["results"] = {
                case["name"]: report["results"][case["name"]] for case in cases
            }
    elif change == "exploration":
        for report in reports:
            report["scope"] = "exploration"
    elif change == "no_evidence":
        del reports[1]["results"][first]["evidence"]
    elif change == "historical":
        for report in reports:
            report["protocol"]["name"] = "old protocol"
    elif change == "legacy_warmup":
        for report in reports:
            del report["protocol"]["warmup_ms"]
    elif change == "legacy_100_samples":
        for report in reports:
            report["protocol"].update(
                name="pointwise-fusion-measurement-v3-time-warmup",
                samples_per_metric=100,
                warmup_calls=50,
                warmup_ms=200,
                warmup="Previous asynchronous call loop and final synchronization",
            )
            for result in report["results"].values():
                result["warm_host_ms"] = compare.stats([1.0] * 100)
                result["device_event_ms"] = compare.stats([0.5] * 100)
    for path, report in zip(paths, reports, strict=True):
        compare.write_json(path, report)
    summary = compare.summarize(paths)
    assert summary["passed"] is (
        change
        in {
            "none",
            "noisy",
            "previous_cv_rule",
            "historical",
            "legacy_warmup",
            "legacy_100_samples",
        }
    )
    assert summary["gate"] == PROTOCOL["gate"]
    assert summary["recorded_gate"] == reports[0]["protocol"]["gate"]
    if change == "noisy":
        assert summary["rows"][0]["status"] == "PASS"
        assert summary["rows"][0]["host_cv"][1] > 0.1
    for path, original in zip(paths, reports, strict=True):
        assert json.loads(path.read_text()) == original


def test_summary_rejects_mixed_warmup_protocols(tmp_path):
    reports, paths = reports_for_summary(tmp_path)
    del reports[1]["protocol"]["warmup_ms"]
    for path, report in zip(paths, reports, strict=True):
        compare.write_json(path, report)
    with pytest.raises(ValueError, match="protocol"):
        compare.summarize(paths)
