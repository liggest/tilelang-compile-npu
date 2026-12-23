import ast
import importlib.metadata
import json
from pathlib import Path
from types import SimpleNamespace

import cann_cann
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
from benchmarks.run import main, render_report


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

    def model(values, dtype, *extra):
        if extra:
            return {"values": values.to(dtype), "metadata": (None, dtype, "output")}
        return values

    inputs = (
        (dense, torch.float32, ([indices], {"axis": 1}), torch.device("cpu"), None)
        if nested
        else (dense, torch.float32, indices)
    )
    case = Case(model, lambda **_: inputs)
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
    monkeypatch.setattr(measure, "compile_model", lambda model, *_, **kw: model)
    monkeypatch.setattr(measure, "synchronized_call", lambda fn, args: fn(*args))
    monkeypatch.setattr(measure, "profile_kernels", lambda *_: {})

    result = measure.measure_case(case, args, tmp_path, lambda _: None)

    dense_metadata = {"shape": [2, 3], "dtype": "torch.float32"}
    index_metadata = {"shape": [2], "dtype": "torch.int64"}
    expected = (
        [dense_metadata, "torch.float32", [[index_metadata], {"axis": 1}], "cpu", None]
        if nested
        else [dense_metadata, "torch.float32", index_metadata]
    )
    assert json.loads(json.dumps(result["inputs"])) == expected


def test_output_validation_rejects_structure_value_and_tensor_mismatches():
    expected = {"output": (torch.ones(2), None, torch.float32)}
    with pytest.raises(AssertionError, match="Output structures differ"):
        measure.assert_outputs_close({"output": list(expected["output"])}, expected)
    with pytest.raises(AssertionError, match="Output leaf 1 differs"):
        measure.assert_outputs_close(
            {"output": (torch.ones(2), False, torch.float32)}, expected
        )
    with pytest.raises(AssertionError, match="Output leaf 0"):
        measure.assert_outputs_close(
            {"output": (torch.zeros(2), None, torch.float32)}, expected
        )


def test_output_validation_pairs_dict_values_by_key():
    measure.assert_outputs_close(
        {"metadata": None, "values": torch.ones(2)},
        {"values": torch.ones(2), "metadata": None},
    )


def test_triton_package_is_optional_only_for_other_backends(monkeypatch):
    def version(package):
        if package == "triton-ascend":
            raise importlib.metadata.PackageNotFoundError(package)
        return "1.0"

    monkeypatch.setattr(importlib.metadata, "version", version)
    for backend in ("eager", "ascend", "pto"):
        versions = measure.package_versions(backend)
        assert versions["triton-ascend"] == "not installed"
        assert versions["tilelang"] == "1.0"
    with pytest.raises(importlib.metadata.PackageNotFoundError, match="triton-ascend"):
        measure.package_versions("triton")


@pytest.mark.parametrize("installed", [True, False])
def test_benchmark_cann_version_and_path_fallback(monkeypatch, tmp_path, installed):
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda _: None)
    monkeypatch.setattr(torch.npu, "set_device", lambda _: None)
    monkeypatch.setattr(torch.npu, "get_device_name", lambda: "Test")
    monkeypatch.setattr(cann_cann, "ascend_home", lambda: tmp_path / "cann-latest")

    def version():
        if not installed:
            raise cann_cann.CANNInstallInfoNotFoundError()
        return "9.2.0"

    monkeypatch.setattr(cann_cann, "cann_version", version)
    runs = {}
    args = SimpleNamespace(worker="eager", device=0)
    monkeypatch.setattr(measure, "measure_case", lambda *_: {"status": "partial"})
    args.output_dir = tmp_path
    case = Case("examples.minimal_add:add", normal_inputs((4,), (4,)))
    measure.measure_backend(args, {"add": case}, lambda run: runs.update(eager=run))
    assert runs["eager"]["cann"] == str(tmp_path / "cann-latest")
    summary = render_report(
        dict(
            runs=runs,
            cases=[],
            suites=[],
            seed=0,
            device_index=0,
            warmup_ms=1,
            samples=1,
            profile_calls=1,
        )
    )
    if installed:
        assert "CANN 9.2.0" in summary
        assert "cann-latest" not in summary
    else:
        assert "cann-latest" in summary


@pytest.mark.parametrize("interrupted", [False, True], ids=("retry", "worker-crash"))
def test_report_preserves_measurements_when_profiler_fails(
    interrupted, monkeypatch, tmp_path
):
    class WorkerCrash(BaseException):
        pass

    script = tmp_path / "custom.py"
    script.write_text(
        "import torch\n"
        "from benchmarks.cases import Case, Suite\n"
        "def model(x, dtype):\n"
        "    return x.to(dtype) + 1, None\n"
        "def inputs(**kwargs):\n"
        "    return torch.ones(4), torch.float32\n"
        'SUITE = Suite("custom", {"first": Case(model, inputs), '
        '"next": Case(model, inputs)})\n'
    )
    output_dir = tmp_path / "results"
    monkeypatch.setattr("benchmarks.run.BACKENDS", {"eager": "Eager", "pto": "PTO"})
    monkeypatch.setattr("benchmarks.run.shutil.which", lambda _: "/bin/msprof")
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda _: None)
    monkeypatch.setattr(torch.npu, "set_device", lambda _: None)
    monkeypatch.setattr(torch.npu, "get_device_name", lambda: "Test")
    monkeypatch.setattr(measure, "MIN_WARMUP_CALLS", 1)
    monkeypatch.setattr(measure, "compile_model", lambda model, *_, **kw: model)
    monkeypatch.setattr(measure, "synchronized_call", lambda fn, args: fn(*args))
    failures = []

    def profile_once(_model, _inputs, _calls, artifacts, _keep_trace, replays):
        assert replays == 0
        case = artifacts.parent.name
        backend = artifacts.name
        worker = output_dir / "workers" / f"{backend}.json"
        checkpoint = json.loads(worker.read_text())["cases"][f"custom/{case}"]
        assert checkpoint["status"] == "partial"
        assert checkpoint["kernel"] is None
        assert len(checkpoint["end_to_end_us"]["samples"]) == 2
        assert checkpoint["inputs"][1] == "torch.float32"
        if case == "first" and backend == "eager":
            failures.append(case)
            if interrupted:
                raise WorkerCrash
            raise IncompleteProfileError("injected profiler failure")
        return {"sum_per_call_us": 3.0}

    def run_worker(command, **kwargs):
        try:
            return SimpleNamespace(
                returncode=main(command[command.index("--worker") :])
            )
        except WorkerCrash:
            return SimpleNamespace(returncode=-9)

    monkeypatch.setattr(measure, "profile_once", profile_once)
    monkeypatch.setattr("benchmarks.run.subprocess.run", run_worker)

    assert (
        main(
            [
                "--suite",
                str(script),
                "--output-dir",
                str(output_dir),
                "--warmup-ms",
                "1",
                "--samples",
                "2",
            ]
        )
        == 1
    )

    report = json.loads((output_dir / "report.json").read_text())
    eager = report["runs"]["eager"]
    failed = eager["cases"]["custom/first"]
    assert failed["status"] == "partial"
    assert failed["kernel"] is None
    assert len(failed["end_to_end_us"]["samples"]) == 2
    if interrupted:
        assert len(failures) == 1
        assert eager["worker_error"] == "Worker exited with code -9"
        assert eager["cases"]["custom/next"]["status"] == "error"
    else:
        assert len(failures) == measure.MAX_PROFILE_ATTEMPTS
        assert "injected profiler failure" in failed["profile_error"]
        assert eager["cases"]["custom/next"]["status"] == "ok"
    assert report["runs"]["pto"]["cases"]["custom/first"]["status"] == "ok"

    markdown = (output_dir / "report.md").read_text()
    assert (
        f"| custom/first | Eager | {failed['end_to_end_us']['median']:.3f} | 1.00× | — | — |"
        in markdown
    )
    assert "| 3.000 | — |" in markdown


@pytest.mark.parametrize(
    "op", ["affine", "silu", "quick-gelu", "masked-sqrt", "flatten", "flatten-only"]
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_pointwise_example_input_types(op, dtype):
    from examples.pointwise import make_case

    _, args = make_case(op, 65, dtype)
    if op == "masked-sqrt":
        assert args[1].dtype == torch.bool
        args = args[:1]
    assert all(t.dtype == dtype for t in args)


def test_examples_suite_covers_all_example_models():
    cases = load_cases(select_suites(("examples",), discover_suites()))
    examples = Path(__file__).resolve().parents[1] / "examples"
    # Public functions other than the CLI and input builders are example models.
    models = {
        f"examples.{path.stem}:{node.name}"
        for path in examples.glob("*.py")
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef)
        and not node.name.startswith("_")
        and node.name not in {"main", "make_case", "make_inputs"}
    }
    assert models <= {case.model_name for case in cases.values()}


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


def test_custom_op_case_uses_the_aclgraph_example():
    from examples.aclgraph import sine_relu

    cases = load_cases(select_suites(("examples",), discover_suites()))
    model, (x, bias) = cases["examples/custom-op"].build(
        generator=torch.Generator().manual_seed(42), device="cpu"
    )
    assert model is sine_relu
    assert x.shape == bias.shape == (4096,)
    torch.testing.assert_close(
        model(x, bias), torch.relu((x * 0.5 + bias).sin() + bias)
    )


def test_classification_trains_reproducibly_inside_inference_mode():
    state = torch.random.get_rng_state()
    cases = load_cases(select_suites(("classification",), discover_suites()))
    case = cases["classification/mlp-b256"]
    from benchmarks.classification.cases import sample_data

    def build():
        return case.build(generator=torch.Generator().manual_seed(42), device="cpu")

    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.inference_mode():
            model, (batch,) = build()
            repeat, (other,) = build()
            logits = model(batch)
            torch.testing.assert_close(logits, repeat(other), rtol=0, atol=0)
        _, (expected, labels) = sample_data(torch.Generator().manual_seed(42))
        (fresh,) = case.make_inputs(
            generator=torch.Generator().manual_seed(43), device="cpu"
        )
    finally:
        torch.set_num_threads(threads)

    assert torch.equal(state, torch.random.get_rng_state())
    assert not model.training
    assert sum(p.numel() for p in model.parameters()) == 17616
    assert batch.shape == (256, 64) and batch.dtype == torch.float32
    assert logits.shape == (256, 16)
    assert torch.equal(batch, expected) and torch.equal(batch, other)
    assert (logits.argmax(1) == labels).float().mean() > 0.95
    assert not torch.equal(batch, fresh)


def test_dlrm_cases_share_reproducible_inputs_and_preserve_cpu_rng():
    state = torch.random.get_rng_state()
    cases = load_cases(select_suites(("dlrm",), discover_suites()))
    assert set(cases) == {"dlrm/dot-b256", "dlrm/cat-b256"}

    def build(name):
        return cases[f"dlrm/{name}-b256"].build(
            generator=torch.Generator().manual_seed(42), device="cpu"
        )

    dot, inputs = build("dot")
    cat, other = build("cat")
    assert torch.equal(state, torch.random.get_rng_state())
    torch.testing.assert_close(inputs, other)
    dense, offsets, indices = inputs
    assert dense.shape == (256, 13)
    assert len(offsets) == len(indices) == 4
    for table, starts, ids in zip(dot.emb_l, offsets, indices, strict=True):
        torch.testing.assert_close(starts, torch.arange(0, 1280, 5))
        assert ids.shape == (1280,)
        assert 0 <= ids.min() and ids.max() < table.num_embeddings

    with torch.inference_mode():
        for model, width in ((dot, 26), (cat, 80)):
            assert model.top_l[0].in_features == width
            result = model(*inputs)
            assert result.shape == (256, 1)
            assert ((0 <= result) & (result <= 1)).all()


@pytest.mark.parametrize("mode", ["sum", "mean"])
@pytest.mark.parametrize(
    ("label", "dtype", "width"),
    [
        ("fp32", torch.float32, 13),
        ("fp16", torch.float16, 13),
        ("bf16", torch.bfloat16, 65),
    ],
)
def test_embedding_bag_cases_cover_empty_bags_and_repeated_indices(
    mode, label, dtype, width
):
    cases = load_cases(select_suites(("examples",), discover_suites()))
    model, inputs = cases[f"examples/embedding-bag-{mode}-{label}"].build(
        generator=torch.Generator().manual_seed(42), device="cpu"
    )
    weight, indices, offsets = inputs
    assert weight.dtype == dtype and weight.shape == (17, width)
    assert indices[0] == indices[1]
    assert offsets[1] == offsets[2]
    result = model(*inputs)
    expected = weight[indices[:3]].float().sum(dim=0)
    if mode == "mean":
        expected /= 3
    torch.testing.assert_close(result[0], expected.to(dtype))
    torch.testing.assert_close(result[1], torch.zeros_like(result[1]))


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


def test_transformer_suite_has_reproducible_inputs_and_preserves_rng():
    rng = torch.random.get_rng_state()
    cases = load_cases(select_suites(("transformer",), discover_suites()))
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert set(cases) == {
        "transformer/clip-vit-b32",
        "transformer/qwen3-0_6b-prefill",
        "transformer/qwen3-0_6b-prefill-bf16",
    }
    for name, case in cases.items():
        model, inputs = case.build(
            generator=torch.Generator().manual_seed(42), device="cpu"
        )
        assert not model.training
        _, repeat = case.build(
            generator=torch.Generator().manual_seed(42), device="cpu"
        )
        torch.testing.assert_close(inputs, repeat, atol=0, rtol=0)
        if name.endswith("clip-vit-b32"):
            assert [t.shape for t in inputs] == [(1, 50, 768)]
        else:
            assert [t.shape for t in inputs] == [
                (1, 128, 1024),
                (1, 128, 1, 128),
                (1, 128, 1, 128),
                (128, 128),
            ]
            assert inputs[-1].dtype == torch.bool
            low = name.endswith("-bf16")
            dtype = torch.bfloat16 if low else torch.float32
            assert all(t.dtype == dtype for t in inputs[:-1])
            assert all(p.dtype == dtype for p in model.parameters())
            assert case.tolerance == ((0, 0) if low else (1e-5, 1e-5))
            assert case.compile_options.get("emulate_precision_casts", False) == low
