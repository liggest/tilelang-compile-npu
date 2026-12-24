"""Device acceptance in isolated interpreters."""

import ast
import json
import os
import subprocess
import sys
import traceback
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from unittest import mock

import pytest

pytestmark = pytest.mark.npu


def _run_subprocess(tmp_path, target, case, numel, *, cache_dir=None):
    env = os.environ.copy()
    # A fresh directory per case forces wrapper generation and kernel compilation.
    env["TORCHINDUCTOR_CACHE_DIR"] = str(
        cache_dir if cache_dir is not None else tmp_path / "inductor"
    )
    command = [sys.executable]
    if case == "switch":
        scripts = Path(__file__).resolve().parents[1] / "scripts"
        command = ["bash", str(scripts / "with_triton_compiler.sh"), *command]
        env["TORCHINDUCTOR_FORCE_DISABLE_CACHES"] = "1"
    proc = subprocess.run(
        [
            *command,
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
            and node.func.id.startswith("tl_add_")
            and node.func.id.endswith("_kernel")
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


def test_switch_between_triton_and_tilelang(tmp_path):
    try:
        version("triton-ascend")
    except PackageNotFoundError:
        pytest.skip("requires the Triton-Ascend comparison environment")
    _run_subprocess(tmp_path, "ascend", "switch", 1024)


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


def test_source_dump_with_environment_and_options(tmp_path, monkeypatch):
    env_dump = tmp_path / "env-dump"
    cache = tmp_path / "inductor"
    monkeypatch.setenv("TLCN_DUMP_DIR", str(env_dump))
    for label, case, target in (
        ("first", "add", "pto"),
        ("cached", "add", "pto"),
        ("options", "dump", "ascend"),
    ):
        output = tmp_path / label
        output.mkdir()
        _run_subprocess(output, target, case, 1024, cache_dir=cache)

    cached = json.loads((tmp_path / "cached" / "evidence.json").read_text())
    assert cached["fxgraph_cache_hit"] >= 1
    env_graphs = sorted(env_dump.glob("graph-*"))
    assert len(env_graphs) == 2
    (option_graph,) = (tmp_path / "options" / "dump").glob("graph-*")
    names = []
    for graph, extension in [
        *((graph, ".ptodsl.py") for graph in env_graphs),
        (option_graph, ".asc"),
    ]:
        wrapper = (graph / "wrapper.py").read_text()
        (frontend,) = graph.glob("tl_add_*_kernel.py")
        name = frontend.stem
        names.append(name)
        assert "def call(" in wrapper
        assert f"    {name}(" in wrapper
        assert "# TileLang FX origins: add\n" in wrapper
        assert "@T.prim_func" in frontend.read_text()
        assert f"{name}(" in (graph / f"{name}_device{extension}").read_text()
    assert names[0] == names[1] != names[2]


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    "case,numel", [("sin", 1024), ("noncontiguous", 1024), ("dtype", 65)]
)
def test_unsupported_computation(target, case, numel, tmp_path):
    _run_subprocess(tmp_path, target, case, numel)


def _run_case(target, case, numel, output_dir, *, dump_options=False):
    import torch
    from torch._inductor.utils import run_and_get_code

    import tilelang_compile_npu as tlcn
    from tilelang_compile_npu import compiler

    tlcn.install()

    def fn(a, b):
        return a.sin() + b if case == "sin" else a + b

    options = {"npu_backend": "tilelang", "tilelang_options": {"target": target}}
    if dump_options:
        options["tilelang_dump_dir"] = str(output_dir / "dump")
    compiled = torch.compile(
        fn,
        backend="inductor",
        options=options,
        dynamic=False,
        fullgraph=True,
    )
    with torch.inference_mode():
        if case == "dtype":
            a = torch.randint(-8, 8, (numel,), device="npu", dtype=torch.int16)
            b = torch.randint_like(a, -8, 8)
        else:
            a = torch.randn(numel, device="npu", dtype=torch.float32)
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

            call.get_kernel_source = kernel.get_kernel_source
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


def _check_backend_switch(numel):
    from types import FunctionType

    import torch
    from torch._inductor.graph import GraphLowering

    import tilelang_compile_npu as tlcn

    def model(x, y):
        return torch.nn.functional.gelu(x + y), torch.expm1(y)

    triton_outputs = {}

    def run(compiled, size, target):
        x = torch.linspace(-4, 4, size, device="npu")
        y = torch.linspace(-1e-8, 1e-8, size, device="npu")
        sources = []
        with mock.patch.object(GraphLowering, "save_output_code", sources.append):
            result = compiled(x, y)
        if target is None:
            baseline = triton_outputs.setdefault(size, result)
            torch.testing.assert_close(result, baseline, atol=0, rtol=0)
        else:
            ref_gelu, ref_expm1 = model(x, y)
            torch.testing.assert_close(result[0], ref_gelu, atol=1e-6, rtol=1e-5)
            # Triton's exp(x) - 1 rounds to zero here. TileLang must preserve x.
            torch.testing.assert_close(result[1], ref_expm1, atol=0, rtol=1e-6)
        return sources

    def check_backend(sources, target):
        (source,) = sources
        if target is None:
            assert "async_compile.triton(" in source
        else:
            assert "_tlcn_compile_kernel" in source
            assert "torch.ops.aten.gelu.default(" not in source
            assert f"'target': '{target}'" in source

    tlcn.install()
    compiled_functions = []
    with torch.inference_mode():
        for index, target in enumerate((None, "ascend", None, "pto", None)):
            # Use a fresh code object to require codegen for each transition.
            code = model.__code__.replace(co_name=f"switch_{index}")
            fn = FunctionType(code, model.__globals__, closure=model.__closure__)
            options = {
                "npu_backend": "default" if target is None else "tilelang",
            }
            if target is not None:
                options["tilelang_options"] = {"target": target}
            compiled = torch.compile(
                fn, backend="inductor", options=options, dynamic=False, fullgraph=True
            )
            check_backend(run(compiled, numel, target), target)
            compiled_functions.append((compiled, target))

        for compiled, target in compiled_functions:
            assert run(compiled, numel, target) == []
            check_backend(run(compiled, numel + 64, target), target)


if __name__ == "__main__":
    if sys.argv[2] == "options":
        for target in ("ascend", "pto"):
            folder = Path(sys.argv[4]) / target
            folder.mkdir()
            _run_case(target, "add", int(sys.argv[3]), folder)
        _check_native_lowering_restore(Path(sys.argv[4]))
    elif sys.argv[2] == "switch":
        _check_backend_switch(int(sys.argv[3]))
    elif sys.argv[2] == "dump":
        _run_case(
            sys.argv[1], "add", int(sys.argv[3]), Path(sys.argv[4]), dump_options=True
        )
    else:
        _run_case(sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]))
