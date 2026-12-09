"""Explore wall latency at three call layers and real profiler device tasks.

Run one backend per process, serially on an idle device. For example:
python benchmarks/archive/stage1/diagnose.py --backend pto --output tmp/diagnose-pto.json
The default three cases are diagnostic only; this never passes the full gate.
"""

import argparse
import ast
import csv
import gc
import json
import timeit
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import compare


def wall_timer(fn, torch):
    from torch.utils.benchmark import Timer

    torch.npu.synchronize()
    gc_enabled = gc.isenabled()
    measurement = Timer(
        stmt="output = fn(); synchronize()",
        globals={"fn": fn, "synchronize": torch.npu.synchronize},
        timer=timeit.default_timer,
        num_threads=1,
    ).blocked_autorange(min_run_time=0.05)
    return {
        "median_us": measurement.median * 1e6,
        "raw_times": measurement.raw_times,
        "raw_times_unit": "s",
        "number_per_run": measurement.number_per_run,
        "per_call_block_means_us": [value * 1e6 for value in measurement.times],
        "measured_calls": measurement.number_per_run * len(measurement.raw_times),
        "timer": "torch.utils.benchmark.Timer; explicit per-call NPU synchronize",
        "min_run_time_s": 0.05,
        "gc_enabled_before": gc_enabled,
        "gc": "timeit disables cyclic GC within each timed block, restoring its prior state",
    }


def capture_launch(source, module, inputs):
    definitions = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func)
        in ("_tlcn_compile_kernel", "async_compile.triton")
    ]
    if len(definitions) != 1:
        raise RuntimeError("Diagnosis requires one actual emitted kernel")
    definition = definitions[0]
    name = definition.targets[0].id
    is_triton = ast.unparse(definition.value.func) == "async_compile.triton"
    kernel = getattr(module, name)
    run = kernel.run if is_triton else kernel
    calls = []

    def capture(*args, **kwargs):
        calls.append((args, kwargs))
        return run(*args, **kwargs)

    replacement = SimpleNamespace(run=capture) if is_triton else capture
    with mock.patch.object(module, name, replacement):
        outputs = module.call(list(inputs))
    if len(calls) != 1:
        raise RuntimeError("Expected one actual kernel launch in generated wrapper")
    args, kwargs = calls[0]

    def launch():
        run(*args, **kwargs)
        return outputs  # Own the wrapper's output buffers throughout every launch.

    return name, is_triton, run, launch


def profile_layers(torch, compiled, inputs, module, name, run, is_triton, directory):
    import torch_npu
    from torch.profiler import record_function

    def dispatch(*args, **kwargs):
        with record_function("diagnose.kernel_dispatch"):
            return run(*args, **kwargs)

    replacement = SimpleNamespace(run=dispatch) if is_triton else dispatch
    torch.npu.synchronize()
    with (
        mock.patch.object(module, name, replacement),
        torch_npu.profiler.profile(
            activities=[
                torch_npu.profiler.ProfilerActivity.CPU,
                torch_npu.profiler.ProfilerActivity.NPU,
            ],
            experimental_config=torch_npu.profiler._ExperimentalConfig(
                profiler_level=torch_npu.profiler.ProfilerLevel.Level2,
                aic_metrics=torch_npu.profiler.AiCMetrics.AiCoreNone,
                data_simplification=False,
            ),
            schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(directory)),
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
        ) as profiler,
    ):
        for _ in range(8):
            with record_function("diagnose.compiled_call"):
                _output = compiled(*inputs)
            torch.npu.synchronize()
        profiler.step()
    tables = {}
    for filename in ("kernel_details.csv", "operator_details.csv", "api_statistic.csv"):
        paths = list(directory.glob(f"*/ASCEND_PROFILER_OUTPUT/{filename}"))
        if len(paths) != 1:
            raise RuntimeError(f"Expected one {filename}, got {paths}")
        with paths[0].open() as handle:
            tables[filename] = list(csv.DictReader(handle))
    tasks = tables["kernel_details.csv"]
    if len(tasks) != 8:
        raise RuntimeError(
            f"Expected eight device tasks, got {len(tasks)}; inspect trace"
        )
    return {
        "directory": str(directory),
        "kernel_task_us": compare.stats([float(row["Duration(us)"]) for row in tasks]),
        "device_tasks": tasks,
        "host_operator_details": tables["operator_details.csv"],
        "runtime_api_statistics": tables["api_statistic.csv"],
        "level": 2,
        "aic_metrics": "AiCoreNone",
        "warning": "CPU markers are profiled diagnostics; never subtract independent wall medians to attribute overhead",
    }


def diagnose(
    torch,
    case,
    manifest,
    protocol,
    kwargs,
    device,
    artifacts_dir,
    *,
    measure,
    **options,
):
    modules = []
    save_artifacts = compare.save_artifacts

    def capture_modules(directory, emitted, before, after, case):
        modules.extend(emitted)
        return save_artifacts(directory, emitted, before, after, case)

    with mock.patch.object(compare, "save_artifacts", capture_modules):
        result, compiled, inputs = measure(
            torch, case, manifest, protocol, kwargs, device, artifacts_dir, **options
        )
    if len(modules) != 1:
        raise RuntimeError("Diagnosis requires one actual generated module")
    source, module = modules[0]
    name, is_triton, run, launch = capture_launch(source, module, inputs)
    functions = {
        "compiled_call_sync": partial(compiled, *inputs),
        "generated_wrapper_sync": lambda: module.call(list(inputs)),
        "preallocated_kernel_launch_sync": launch,
    }
    result["layer_timing"] = {
        label: wall_timer(fn, torch) for label, fn in functions.items()
    }
    result["layer_profile"] = profile_layers(
        torch,
        compiled,
        inputs,
        module,
        name,
        run,
        is_triton,
        artifacts_dir / "layer-profile",
    )
    result["captured_kernel"] = {
        "wrapper_source": str(artifacts_dir / "wrapper_0.py"),
        "name": name,
        "kind": "triton" if is_triton else "tilelang",
    }
    values = [timing["median_us"] for timing in result["layer_timing"].values()]
    values.append(result["layer_profile"]["kernel_task_us"]["median"])
    print(f"| {case['name']} | " + " | ".join(f"{v:.3f}" for v in values) + " |")
    return result, compiled, inputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("triton", "ascend", "pto"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--case", action="append", help="Exact case name; repeatable")
    parser.set_defaults(profile=False, submit_only=False)
    args = parser.parse_args(argv)
    args.case = args.case or ["add_n1024", "add_n1048576", "fusion_outputs_n1025"]
    args.artifacts_dir = args.output.with_suffix(".artifacts")
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "cases.json").read_text())
    protocol = json.loads((root / "protocol.json").read_text())
    unknown = set(args.case) - {case["name"] for case in manifest["cases"]}
    if unknown:
        parser.error(f"Unknown cases: {sorted(unknown)}")
    print(
        "Exploration only. Wall columns use Timer + sync; device column uses profiler."
    )
    print(
        "| case | overall+sync us | wrapper+sync us | preallocated dispatch+sync us | device task us |"
    )
    print("| --- | ---: | ---: | ---: | ---: |")
    with mock.patch.object(
        compare, "measure", partial(diagnose, measure=compare.measure)
    ):
        return compare.benchmark(args, manifest, protocol)


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
