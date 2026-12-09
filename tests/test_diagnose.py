"""CPU checks for actual-launch capture, buffer ownership and scoped patches."""

import gc
import importlib.util
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def diagnose(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "benchmarks" / "archive" / "stage1"
    monkeypatch.syspath_prepend(str(root))
    spec = importlib.util.spec_from_file_location(
        "benchmark_diagnose", root / "diagnose.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("triton", [False, True])
def test_capture_replays_actual_args_and_owns_outputs(diagnose, triton):
    calls, output_refs = [], []
    stream = object()

    def run(*args, **kwargs):
        calls.append((args, kwargs))

    kernel = SimpleNamespace(run=run) if triton else run
    module = SimpleNamespace(kernel=kernel)

    def wrapper(args):
        (a,) = args
        args.clear()  # Generated wrappers consume a fresh argument list.
        output = torch.empty_like(a)
        output_refs.append(weakref.ref(output))
        # Raw pointers deliberately don't retain the output tensor's ownership.
        dispatch = module.kernel.run if triton else module.kernel
        dispatch(a, output.data_ptr(), 17, **({"stream": stream} if triton else {}))
        return (output,)

    module.call = wrapper
    definition = (
        "async_compile.triton('main', '')" if triton else "_tlcn_compile_kernel('')"
    )
    inputs = [torch.ones(3)]
    name, is_triton, captured_run, launch = diagnose.capture_launch(
        f"kernel = {definition}\n", module, inputs
    )
    assert name == "kernel" and is_triton == triton and captured_run is run
    assert module.kernel is kernel
    assert len(inputs) == 1  # The wrapper must not consume the shared inputs.
    gc.collect()
    assert output_refs[0]() is not None
    assert launch()[0] is output_refs[0]()
    assert calls[1][0][0] is inputs[0]
    assert calls[1][0][1:] == calls[0][0][1:]
    assert calls[1][1] == ({"stream": stream} if triton else {})
    del launch
    gc.collect()
    assert output_refs[0]() is None


def test_kernel_patch_restored_when_wrapper_raises(diagnose):
    kernel = object()

    def fail(args):
        raise RuntimeError("wrapper failed")

    module = SimpleNamespace(kernel=kernel, call=fail)
    with pytest.raises(RuntimeError, match="wrapper failed"):
        diagnose.capture_launch("kernel = _tlcn_compile_kernel('')", module, [])
    assert module.kernel is kernel


def test_artifact_capture_restored_when_measure_raises(diagnose, tmp_path):
    original = diagnose.compare.save_artifacts

    def fail(*args, **kwargs):
        assert diagnose.compare.save_artifacts is not original
        raise RuntimeError("compilation failed")

    with pytest.raises(RuntimeError, match="compilation failed"):
        diagnose.diagnose(None, {}, {}, {}, {}, "npu:0", tmp_path, measure=fail)
    assert diagnose.compare.save_artifacts is original


def test_measure_patch_scoped_to_exploratory_run(diagnose, monkeypatch, tmp_path):
    original = diagnose.compare.measure

    def fail(args, manifest, protocol):
        assert diagnose.compare.measure is not original
        assert args.case == ["add_n1024", "add_n1048576", "fusion_outputs_n1025"]
        raise RuntimeError("benchmark failed")

    monkeypatch.setattr(diagnose.compare, "benchmark", fail)
    with pytest.raises(RuntimeError, match="benchmark failed"):
        diagnose.main(["--backend", "pto", "--output", str(tmp_path / "result.json")])
    assert diagnose.compare.measure is original
