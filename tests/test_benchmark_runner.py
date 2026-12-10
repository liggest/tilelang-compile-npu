import json
from types import SimpleNamespace

import pytest
import torch

from benchmarks import measure
from benchmarks.cases import (
    Case,
    Suite,
    discover_suites,
    load_cases,
    normal_inputs,
    select_suites,
)
from benchmarks.measure import IncompleteProfileError, kernel_summary, validate_trace
from benchmarks.run import main


def test_kernel_sum_counts_each_task_and_normalizes_by_forward_calls(tmp_path):
    path = tmp_path / "kernel_details.csv"
    path.write_text(
        "Name,Accelerator Core,Duration(us)\n"
        "fused,MIX_AIC,2.0\nfused,MIX_AIV,1.0\n"
        "fused,MIX_AIC,4.0\nfused,MIX_AIV,3.0\n"
        "cast,AI_VECTOR_CORE,1.0\ncast,AI_VECTOR_CORE,3.0\n"
        "copy,SDMA,64.0\n"
    )

    summary = kernel_summary(path, calls=2)

    assert summary["task_count"] == 6
    assert summary["total_us"] == 14.0
    assert summary["sum_per_call_us"] == 7.0
    assert summary["excluded_tasks_by_core"] == {"SDMA": 1}
    assert sum(kernel["tasks"] for kernel in summary["kernels"]) == 6


def test_kernel_sum_rejects_incomplete_collection(tmp_path):
    path = tmp_path / "kernel_details.csv"
    path.write_text("Name,Accelerator Core,Duration(us)\nadd,AI_CORE,2.0\n")

    with pytest.raises(IncompleteProfileError, match="1 tasks across 2 forwards"):
        kernel_summary(path, calls=2)


def test_trace_detects_missing_kernel_tasks_even_if_count_is_divisible(tmp_path):
    path = tmp_path / "trace_view.json"
    events = [{"ph": "X", "name": "benchmark.forward"}] * 2 + [
        {"ph": "X", "name": "Runtime@LaunchKernelV2"}
    ] * 6
    path.write_text(json.dumps(events))

    assert validate_trace(path, calls=2, tasks=6) == 6
    with pytest.raises(IncompleteProfileError, match="4 device kernel tasks for 6"):
        validate_trace(path, calls=2, tasks=4)


@pytest.mark.parametrize("nested", [False, True], ids=("flat", "nested"))
def test_measurement_reports_tensor_metadata_in_input_structure(
    nested, monkeypatch, tmp_path
):
    dense = torch.ones((2, 3))
    indices = torch.arange(2)
    inputs = (dense, ([indices], {"axis": 1}), None) if nested else (dense, indices)
    case = Case(lambda values, *_: values, lambda **_: inputs)
    args = SimpleNamespace(
        seed=0,
        device=0,
        worker="eager",
        warmup_ms=0,
        samples=1,
        profile_calls=1,
        trace=False,
    )
    monkeypatch.setattr(measure, "MIN_WARMUP_CALLS", 1)
    monkeypatch.setattr(measure, "compile_model", lambda model, _backend: model)
    monkeypatch.setattr(measure, "synchronized_call", lambda fn, args: fn(*args))
    monkeypatch.setattr(measure, "profile_kernels", lambda *_: {})

    result = measure.measure_case(case, args, tmp_path)

    dense_metadata = {"shape": [2, 3], "dtype": "torch.float32"}
    index_metadata = {"shape": [2], "dtype": "torch.int64"}
    expected = (
        [dense_metadata, [[index_metadata], {"axis": 1}], None]
        if nested
        else [dense_metadata, index_metadata]
    )
    assert json.loads(json.dumps(result["inputs"])) == expected


def test_example_model_has_independent_benchmark_inputs_and_reproducible_seeds():
    cases = load_cases(select_suites(("examples",), discover_suites()))

    def build(name, seed):
        return cases[f"examples/{name}"].build(
            generator=torch.Generator(device="cpu").manual_seed(seed), device="cpu"
        )

    small_model, (first, _) = build("add", 81)
    large_model, (large, _) = build("add-1m", 81)
    _, (repeat, _) = build("add", 81)
    _, (different, _) = build("add", 82)

    assert small_model is large_model
    assert first.shape == (1024,)
    assert large.shape == (1048576,)
    assert torch.equal(first, repeat)
    assert not torch.equal(first, different)


def test_case_accepts_a_custom_module_and_input_factory():
    case = Case(torch.nn.ReLU(), normal_inputs((2, 5)))
    model, inputs = case.build(generator=torch.Generator().manual_seed(7), device="cpu")

    assert case.model_name.endswith(":ReLU")
    assert not model.training
    assert model(*inputs).shape == (2, 5)


def test_discovery_finds_marked_scripts_without_importing_candidates(tmp_path):
    directory = tmp_path / "workloads"
    directory.mkdir()
    script = directory / "other_name.py"
    script.write_text(
        'SUITE = Suite(name="marker-name", cases=make_cases())\n'
        'raise AssertionError("imported")\n'
    )
    (directory / "cases.py").write_text(
        'SUITE = "some unrelated setting"\nraise AssertionError("unmarked helper")\n'
    )

    assert discover_suites(tmp_path) == {"marker-name": script}

    duplicate = directory / "second.py"
    duplicate.write_text('SUITE: Suite = Suite("marker-name", make_cases())\n')
    with pytest.raises(ValueError, match="Duplicate suite 'marker-name'"):
        discover_suites(tmp_path)


def test_suite_validates_names_and_case_mapping():
    case = Case("examples.minimal_add:add", normal_inputs((4,), (4,)))
    assert Suite("sample", {"add": case}).cases == {"add": case}
    with pytest.raises(ValueError, match="Invalid suite name"):
        Suite("all", {"add": case})
    with pytest.raises(ValueError, match="Invalid case name"):
        Suite("sample", {"../add": case})
    with pytest.raises(ValueError, match="must be a Case"):
        Suite("sample", {"add": None})


def test_custom_script_path_resolves_from_the_callers_directory(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "helpers.py").write_text("def add(a, b):\n    return a + b\n")
    script = tmp_path / "remote cases.py"
    script.write_text(
        "from benchmarks.cases import Case, Suite, normal_inputs\n"
        "from .helpers import add\n"
        'SUITE = Suite("external", {"add": Case(add, normal_inputs((4,), (4,)))})\n'
    )

    assert main(["--list", "--suite", script.name, "--suite", "residual"]) == 0
    output = capsys.readouterr().out
    assert "external/add" in output
    assert "residual/residual_4096x1024" in output

    unmarked = tmp_path / "helper.py"
    unmarked.write_text("raise AssertionError('must not execute')\n")
    with pytest.raises(SystemExit, match="2"):
        main(["--list", "--suite", unmarked.name])
    assert "missing SUITE = Suite(...)" in capsys.readouterr().err


def test_run_output_and_suite_selection_use_caller_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("benchmarks.run.shutil.which", lambda _command: "/bin/msprof")
    calls = []

    def capture_run(args, cases):
        calls.append((args.output_dir, args.seed, cases))
        return 0

    monkeypatch.setattr("benchmarks.run.run_benchmarks", capture_run)
    assert main(["--suite", "residual"]) == 0
    default_path, seed, cases = calls.pop()
    assert default_path.parent == tmp_path and default_path.name.startswith("run_")
    assert seed == 42
    assert cases == ["residual/residual_4096x1024"]

    destination = tmp_path / "custom"
    destination.mkdir()
    assert (
        main(
            [
                "--suite",
                "examples",
                "--suite",
                "pointwise",
                "--case",
                "examples/add",
                "--case",
                "pointwise/add_n1024",
                "--seed",
                "77",
                "--output-dir",
                "custom",
            ]
        )
        == 0
    )
    assert calls == [(destination, 77, ["examples/add", "pointwise/add_n1024"])]
    assert list(destination.iterdir()) == []
