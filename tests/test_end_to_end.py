"""Device acceptance: each case selects its backend in a fresh interpreter."""

import ast
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path
from unittest import mock

import pytest

pytestmark = [
    pytest.mark.npu,
    pytest.mark.skipif(
        os.getenv("TLCN_RUN_NPU") != "1",
        reason="Set TLCN_RUN_NPU=1 for explicit device acceptance",
    ),
]


def _run_subprocess(tmp_path, target, case, numel, *, cache_dir=None):
    env = os.environ.copy()
    # A fresh directory per case forces wrapper generation and kernel compilation.
    env["TORCHINDUCTOR_CACHE_DIR"] = str(
        cache_dir if cache_dir is not None else tmp_path / "inductor"
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            target,
            case,
            str(numel),
            str(tmp_path),
        ],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stdout


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("numel", [64, 1024, 4096])
def test_compiled_add(target, numel, tmp_path):
    _run_subprocess(tmp_path, target, "add", numel)
    wrappers = sorted(tmp_path.glob("wrapper_*.py"))
    assert wrappers, "run_and_get_code did not capture a wrapper"
    for path in wrappers:
        code = path.read_text()
        assert "_tlcn_compile_kernel" in code
        assert any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id.startswith("tilelang_")
            for node in ast.walk(ast.parse(code))
        ), code
        for forbidden in (
            "tilelang_compile_npu.runtime",
            "tilelang_compile_npu.kernels.registry",
            "tilelang_compile_npu.registry",
            "async_compile.triton",
            "triton.compile(",
        ):
            assert forbidden not in code, code


def test_targets_are_options_in_one_process(tmp_path):
    # One backend, one cache directory, two independent compile configurations.
    _run_subprocess(tmp_path, "ascend", "options", 1024)
    assert json.loads((tmp_path / "lowering_restore.json").read_text()) == {
        "mm_lowering_restored": True
    }


def test_graph_cache_reload_in_fresh_processes(tmp_path):
    cache_dir = tmp_path / "shared-inductor"
    results = []
    for label, target in (
        ("a1", "ascend"),
        ("a2", "ascend"),
        ("p", "pto"),
        ("a3", "ascend"),
    ):
        folder = tmp_path / label
        folder.mkdir()
        _run_subprocess(folder, target, "add", 1024, cache_dir=cache_dir)
        results.append(json.loads((folder / "evidence.json").read_text()))
    # The second process reuses A; B must select PTO; the final process reuses A.
    assert results[1]["fxgraph_cache_hit"] >= 1, results
    assert results[3]["fxgraph_cache_hit"] >= 1, results
    assert [item["target"] for item in results] == ["ascend", "ascend", "pto", "ascend"]


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    "case,numel", [("div", 1024), ("noncontiguous", 1024), ("dtype", 65)]
)
def test_unsupported_computation(target, case, numel, tmp_path):
    _run_subprocess(tmp_path, target, case, numel)


def _run_case(target, case, numel, output_dir):
    import torch
    from torch._inductor.utils import run_and_get_code

    import tilelang_compile_npu as tlcn
    from tilelang_compile_npu import compiler

    tlcn.install()
    fn = (lambda a, b: a / b) if case == "div" else (lambda a, b: a + b)
    compiled = torch.compile(
        fn,
        backend="inductor",
        options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
        dynamic=False,
        fullgraph=True,
    )
    with torch.inference_mode():
        dtype = torch.float16 if case == "dtype" else torch.float32
        a = torch.randn(numel, device="npu", dtype=dtype)
        b = torch.randn_like(a)
        if case == "noncontiguous":
            a = torch.randn(numel * 2, device="npu", dtype=torch.float32)[::2]

        if case != "add":
            # Dynamo/Inductor may wrap the generator's NotImplementedError.
            with pytest.raises(Exception) as caught:
                compiled(a, b)
                torch.npu.synchronize()
            error = caught.value
            while not isinstance(error, NotImplementedError):
                error = error.__cause__ or error.__context__
                assert error is not None, str(caught.value)
            assert any(
                "tilelang_compile_npu/codegen/" in frame.filename
                for frame in traceback.extract_tb(error.__traceback__)
            ), str(caught.value)
            return

        actual_compile = compiler.compile_kernel
        submitted = []

        def compile_and_observe(*args, **kwargs):
            kernel = actual_compile(*args, **kwargs)

            def call(*tensors):
                submitted.append(tensors)
                return kernel(*tensors)

            return call

        with mock.patch.object(
            compiler, "compile_kernel", side_effect=compile_and_observe
        ) as compile_kernel:
            output, codes = run_and_get_code(compiled, a, b)
            for index, code in enumerate(codes):
                (output_dir / f"wrapper_{index}.py").write_text(code)
            torch.testing.assert_close(
                output.cpu(), (a + b).cpu(), rtol=1e-5, atol=1e-6
            )
            assert {id(t) for t in submitted[-1][:-1]} == {id(a), id(b)}
            assert submitted[-1][-1] is output
            assert compile_kernel.call_count == 1
            args, kwargs = compile_kernel.call_args
            actual_target = kwargs["target"] if "target" in kwargs else args[1]
            assert actual_target == target

            # New values with the same layout must reuse the compiled kernel.
            a, b = torch.randn_like(a), torch.randn_like(b)
            repeated = compiled(a, b)
            torch.testing.assert_close(
                repeated.cpu(), (a + b).cpu(), rtol=1e-5, atol=1e-6
            )
            assert {id(t) for t in submitted[-1][:-1]} == {id(a), id(b)}
            assert submitted[-1][-1] is repeated
            assert compile_kernel.call_count == 1

            from torch._dynamo.utils import counters

            (output_dir / "evidence.json").write_text(
                json.dumps(
                    {
                        "target": actual_target,
                        "compile_calls": compile_kernel.call_count,
                        "inputs_are_original_objects": True,
                        "output_is_wrapper_buffer": True,
                        "fxgraph_cache_hit": counters["inductor"]["fxgraph_cache_hit"],
                        "fxgraph_cache_miss": counters["inductor"][
                            "fxgraph_cache_miss"
                        ],
                    },
                    indent=2,
                )
                + "\n"
            )


def _check_native_lowering_restore(output_dir):
    import torch
    from torch._inductor import lowering
    from torch_npu._inductor.lowering_patch import (
        capture_lowering_baseline,
        restore_lowering_baseline,
    )

    mm = torch.ops.aten.mm.default
    original = capture_lowering_baseline().lowerings_copy[mm]
    assert lowering.lowerings[mm] is not original
    restore_lowering_baseline()
    assert lowering.lowerings[mm] is original
    (output_dir / "lowering_restore.json").write_text(
        json.dumps({"mm_lowering_restored": True})
    )


if __name__ == "__main__":
    if sys.argv[2] == "options":
        for target in ("ascend", "pto"):
            folder = Path(sys.argv[4]) / target
            folder.mkdir()
            _run_case(target, "add", int(sys.argv[3]), folder)
        _check_native_lowering_restore(Path(sys.argv[4]))
    else:
        _run_case(sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]))
