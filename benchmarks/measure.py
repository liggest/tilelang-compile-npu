"""Measure one torch.compile backend in its own process."""

import csv
import importlib.metadata
import json
import math
import shutil
import tempfile
import traceback
from collections import Counter, defaultdict
from contextlib import suppress
from decimal import Decimal
from functools import partial
from inspect import signature
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import cann_cann
import torch
import torch_npu
from torch._inductor import config
from torch.utils._pytree import tree_flatten

from benchmarks.kernels import KERNEL_CORES as KERNEL_CORES
from benchmarks.kernels import kernel_rows, ns, replay_windows, validate_replays

# Inductor's persisted graph can outlive changes to this repo's lowerings
# and wrappers. Build both profiles from the current implementation while
# allowing the underlying kernel compilers to reuse their own caches.
BENCHMARK_CONFIG = {
    "triton.cudagraphs": False,
    "fx_graph_cache": False,
    "fx_graph_remote_cache": False,
}
MIN_WARMUP_CALLS = 20
PROFILE_WARMUP_CALLS = 3
MAX_PROFILE_ATTEMPTS = 3


class IncompleteProfileError(RuntimeError):
    """The export did not capture all the expected device work."""


def benchmark_config(aclgraph):
    settings = BENCHMARK_CONFIG.copy()
    if aclgraph:
        # Graph workers enable replay via their own explicit compile options.
        del settings["triton.cudagraphs"]
    return settings


def prepare_triton():
    from torch._inductor import lowering
    from torch_npu.utils._dynamo import _NpuBackendScope

    # Load the native backend before inspecting the replacement installed by torch_npu.
    with _NpuBackendScope("default"):
        make_reduction = lowering.make_reduction
    if "strict_sum" in signature(make_reduction).parameters:
        return False

    # PyTorch 2.14 passes strict_sum=False for NPU sum. torch_npu 2.14's
    # replacement predates the keyword and already implements that behavior.
    def compatible_reduction(
        reduction_type, override_return_dtype=None, *, strict_sum=False
    ):
        if strict_sum:
            raise NotImplementedError("The native TorchNPU lowering has no strict sum")
        return make_reduction(reduction_type, override_return_dtype)

    lowering.make_reduction = compatible_reduction
    return True


def _sync_inference_attention(gm, example_inputs, config):
    from tilelang_compile_npu.attention import attention_capture_args

    op = torch.ops.npu.npu_fusion_attention.default
    for node in gm.graph.find_nodes(op="call_function", target=op):
        node.args, node.kwargs = attention_capture_args(node.args, node.kwargs)
    return gm


def npugraph_ex_options():
    # AOTAutograd temporarily disables inference mode inside the FX pass.
    if not torch.is_inference_mode_enabled():
        return {}
    return {"post_grad_custom_post_pass": _sync_inference_attention}


def inductor_options(backend, compile_options=None, *, aclgraph=False):
    options = {"npu_backend": "default"}
    if backend != "triton":
        import tilelang_compile_npu as tlcn

        tlcn.install()
        options = {
            "npu_backend": "tilelang",
            "tilelang_options": {"target": backend, "execution_backend": "tvm_ffi"},
        }
    if aclgraph:
        options[
            "triton.cudagraphs" if backend == "triton" else "tilelang_npugraph_ex"
        ] = True
    # Keep the worker's backend and target authoritative.
    return {**(compile_options or {}), **options}


def compile_model(model, backend, compile_options=None, *, aclgraph=False):
    if backend == "eager":
        return torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
    if backend == "npugraph_ex":
        options = npugraph_ex_options()
    else:
        options = inductor_options(backend, compile_options, aclgraph=aclgraph)
        backend = "inductor"
    return torch.compile(
        model, backend=backend, fullgraph=True, dynamic=False, options=options
    )


def synchronized_call(compiled, inputs):
    output = compiled(*inputs)
    torch.npu.synchronize()
    return output


def kernel_summary(csv_path, calls):
    timings = defaultdict(list)
    excluded = Counter()
    for row, core, duration in kernel_rows(csv_path, excluded):
        timings[row["Name"], core].append(duration)

    task_count = sum(map(len, timings.values()))
    if task_count < calls or task_count % calls:
        raise IncompleteProfileError(
            f"Expected a fixed number of kernel tasks per call, got {task_count} "
            f"tasks across {calls} forwards"
        )
    kernels = [
        {
            "name": name,
            "core": core,
            "tasks": len(durations),
            "total_us": math.fsum(durations),
        }
        for (name, core), durations in sorted(timings.items())
    ]
    total_us = math.fsum(kernel["total_us"] for kernel in kernels)
    return {
        "profile_calls": calls,
        "task_count": task_count,
        "total_us": total_us,
        "sum_per_call_us": total_us / calls,
        "kernels": kernels,
        "excluded_tasks_by_core": dict(excluded),
    }


def read_trace(path):
    if not path.is_file():
        raise IncompleteProfileError("Missing profiler trace_view.json")
    events = json.loads(path.read_text(), parse_float=Decimal)
    return events["traceEvents"] if isinstance(events, dict) else events


def validate_trace(path, calls, tasks, *, replays=0, csv_path=None):
    events = read_trace(path)
    spans = [e for e in events if e.get("ph") == "X"]
    forwards = [e for e in spans if e["name"] == "benchmark.forward"]
    if len(forwards) != calls:
        raise IncompleteProfileError(
            f"Captured {len(forwards)} of {calls} forward markers"
        )
    # A retry trace may also contain launches from compilation and capture.
    first = min(ns(e["ts"]) for e in forwards) if replays else None
    launches = sum(
        e["name"].startswith("Runtime@LaunchKernel")
        and (first is None or ns(e["ts"]) >= first)
        for e in spans
    )
    if replays:
        # Replayed kernels do not issue individual Runtime@LaunchKernel calls.
        try:
            kernels = [
                (ns(row["Start Time(us)"]), row["Name"], core)
                for row, core, _ in kernel_rows(csv_path)
            ]
            validate_replays(events, kernels, replay_windows(events, calls), replays)
        except (KeyError, ValueError, ArithmeticError) as error:
            raise IncompleteProfileError(str(error)) from error
    elif launches and launches != tasks:
        raise IncompleteProfileError(
            f"Captured {tasks} device kernel tasks for {launches} runtime kernel launches"
        )
    return launches


def capture_profile(
    compiled, inputs, calls, profile_dir, metrics, *, replay=False, capture_warmup=False
):
    profiler_api = torch_npu.profiler

    def warmup():
        for _ in range(PROFILE_WARMUP_CALLS):
            synchronized_call(compiled, inputs)

    def boundary():
        if replay:
            # Device markers are outside the model and the latency measurements.
            torch.npu.mstx.mark("benchmark.boundary", stream=torch.npu.current_stream())
            torch.npu.synchronize()

    if not capture_warmup:
        warmup()
    with profiler_api.profile(
        activities=[
            profiler_api.ProfilerActivity.CPU,
            profiler_api.ProfilerActivity.NPU,
        ],
        schedule=profiler_api.schedule(wait=0, warmup=0, active=1, repeat=1),
        experimental_config=profiler_api._ExperimentalConfig(
            profiler_level=profiler_api.ProfilerLevel.Level2,
            aic_metrics=metrics,
            mstx=replay,
        ),
        on_trace_ready=profiler_api.tensorboard_trace_handler(profile_dir),
    ) as profiler:
        if capture_warmup:
            with torch.profiler.record_function("benchmark.capture"):
                warmup()
        boundary()
        for _ in range(calls):
            with torch.profiler.record_function("benchmark.forward"):
                output = synchronized_call(compiled, inputs)
            del output
            boundary()
        profiler.step()


def steady_state_csv(csv_path, trace_path, calls):
    """Drop compilation and recording work from a fresh graph profile."""
    events = read_trace(trace_path)
    output = csv_path.with_name("steady.csv")
    try:
        first = replay_windows(events, calls)[0][0]
        with csv_path.open(newline="") as src, output.open("w", newline="") as dst:
            reader = csv.DictReader(src)
            writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
            writer.writeheader()
            writer.writerows(
                row for row in reader if ns(row["Start Time(us)"]) >= first
            )
    except (KeyError, ValueError, ArithmeticError) as error:
        raise IncompleteProfileError(str(error)) from error
    return output


def profile_once(
    compiled, inputs, calls, artifacts, keep_trace, replays=0, *, recapture=False
):
    with tempfile.TemporaryDirectory(prefix="benchprof_") as profile_dir:
        capture_profile(
            compiled,
            inputs,
            calls,
            profile_dir,
            torch_npu.profiler.AiCMetrics.AiCoreNone,
            replay=bool(replays),
            capture_warmup=recapture,
        )
        csv_paths = list(
            Path(profile_dir).glob("*/ASCEND_PROFILER_OUTPUT/kernel_details.csv")
        )
        if len(csv_paths) != 1:
            raise IncompleteProfileError(
                f"Expected one profiler kernel_details.csv, got {csv_paths}"
            )
        csv_path = csv_paths[0]
        trace_path = csv_path.with_name("trace_view.json")
        if recapture:
            csv_path = steady_state_csv(csv_path, trace_path, calls)
        summary = kernel_summary(csv_path, calls)
        summary["runtime_launches"] = validate_trace(
            trace_path, calls, summary["task_count"], replays=replays, csv_path=csv_path
        )
        artifacts.mkdir(parents=True)
        shutil.copyfile(csv_path, artifacts / "kernel_details.csv")
        if keep_trace:
            shutil.copyfile(trace_path, artifacts / "trace_view.json")
        return summary


def profile_kernels(
    compiled, inputs, calls, artifacts, keep_trace, replays=0, rebuild=None
):
    errors = []
    for _ in range(MAX_PROFILE_ATTEMPTS):
        try:
            if errors and rebuild is not None:
                # CANN can omit all kernels of an already recorded graph in
                # every export. Profile its recording as well on a fresh compile.
                with torch.compiler.set_stance("default"):
                    torch._dynamo.reset()
                    compiled = rebuild()
                    summary = profile_once(
                        compiled,
                        inputs,
                        calls,
                        artifacts,
                        keep_trace,
                        replays,
                        recapture=True,
                    )
                    summary["recaptured"] = True
            else:
                summary = profile_once(
                    compiled, inputs, calls, artifacts, keep_trace, replays
                )
        except IncompleteProfileError as error:
            errors.append(str(error))
            print(
                f"Incomplete profile {len(errors)}/{MAX_PROFILE_ATTEMPTS}: {error}",
                flush=True,
            )
        else:
            summary["incomplete_captures"] = errors
            return summary
    raise IncompleteProfileError(f"After {len(errors)} captures: {errors[-1]}")


def assert_outputs_close(actual, expected, **tolerance):
    expected_leaves, structure = tree_flatten(expected)
    try:
        actual_leaves = structure.flatten_up_to(actual)
    except ValueError as error:
        raise AssertionError(f"Output structures differ: {error}") from error

    for index, (value, reference) in enumerate(
        zip(actual_leaves, expected_leaves, strict=True)
    ):
        if isinstance(value, torch.Tensor) and isinstance(reference, torch.Tensor):
            torch.testing.assert_close(
                value.cpu(),
                reference.cpu(),
                msg=lambda message, index=index: f"Output leaf {index}: {message}",
                **tolerance,
            )
        elif type(value) is not type(reference) or value != reference:
            raise AssertionError(
                f"Output leaf {index} differs: got {value!r}, expected {reference!r}"
            )


def input_metadata(value):
    if isinstance(value, torch.Tensor):
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(
        value, (torch.dtype, torch.device, torch.layout, torch.memory_format)
    ):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [input_metadata(item) for item in value]
    if isinstance(value, dict):
        if all(
            key is None or isinstance(key, (bool, int, float, str)) for key in value
        ):
            return {key: input_metadata(item) for key, item in value.items()}
        return {
            "entries": [
                [input_metadata(key), input_metadata(item)]
                for key, item in value.items()
            ]
        }
    return {"type": f"{type(value).__module__}.{type(value).__qualname__}"}


def check_replay(compiled, model, inputs, fresh_inputs, tolerance, *, require_replay):
    """Check two untimed forwards, including their graph identities and values."""
    replay = torch.npu.NPUGraph.replay
    graphs = []

    def record(graph):
        graphs.append(graph)
        return replay(graph)

    for index, batch in enumerate((fresh_inputs, inputs)):
        reference = synchronized_call(model, batch)
        graphs.clear()
        with patch.object(torch.npu.NPUGraph, "replay", record):
            output = synchronized_call(compiled, batch)
        assert_outputs_close(output, reference, **tolerance)
        del output, reference
        if require_replay and not graphs:
            raise RuntimeError(
                "No NPUGraph replay after warmup. Check TORCH_LOGS=cudagraphs"
            )
        if index == 0:
            first = graphs.copy()
        elif graphs != first:
            raise RuntimeError(
                "Different NPUGraph instances replayed on successive calls"
            )
    return len(graphs)


def measure_graph_samples(compiled, inputs, count):
    host, e2e = [], []
    for _ in range(count):
        start = perf_counter_ns()
        output = compiled(*inputs)
        returned = perf_counter_ns()
        torch.npu.synchronize()
        finished = perf_counter_ns()
        del output
        host.append((returned - start) / 1_000)
        e2e.append((finished - start) / 1_000)
    return {
        "host_us": {"median": median(host), "samples": host},
        "end_to_end_us": {"median": median(e2e), "samples": e2e},
    }


def measure_case(case, args, artifacts, checkpoint):
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    model, inputs = case.build(generator=generator, device=f"npu:{args.device}")
    torch._dynamo.reset()
    reference = synchronized_call(model, inputs)
    aclgraph = getattr(args, "aclgraph", False)
    build_compiled = partial(
        compile_model, model, args.worker, case.compile_options, aclgraph=aclgraph
    )
    compiled = build_compiled()
    output = synchronized_call(compiled, inputs)
    tolerance = (
        dict(zip(("rtol", "atol"), case.tolerance, strict=True))
        if case.tolerance
        else {}
    )
    assert_outputs_close(output, reference, **tolerance)
    metadata = input_metadata(inputs)
    del reference, output

    with torch.compiler.set_stance("fail_on_recompile"):
        warmup_start = perf_counter_ns()
        warmup_calls = 0
        while (
            warmup_calls < MIN_WARMUP_CALLS
            or perf_counter_ns() - warmup_start < args.warmup_ms * 1_000_000
        ):
            output = synchronized_call(compiled, inputs)
            warmup_calls += 1

        del output
        result = {
            "status": "partial",
            "inputs": metadata,
            "warmup_calls": warmup_calls,
            "kernel": None,
        }
        replays = 0
        if aclgraph:
            fresh_inputs = case.make_inputs(
                generator=generator, device=f"npu:{args.device}"
            )
            replays = check_replay(
                compiled,
                model,
                inputs,
                fresh_inputs,
                tolerance,
                require_replay=args.worker != "eager",
            )
            result["replays_per_call"] = replays
            result.update(measure_graph_samples(compiled, inputs, args.samples))
        else:
            samples = []
            for _ in range(args.samples):
                started = perf_counter_ns()
                output = synchronized_call(compiled, inputs)
                samples.append((perf_counter_ns() - started) / 1_000)
                del output
            result["end_to_end_us"] = {"median": median(samples), "samples": samples}
        checkpoint(result)
        kernel = profile_kernels(
            compiled,
            inputs,
            args.profile_calls,
            artifacts,
            args.trace,
            replays,
            build_compiled if replays else None,
        )
    return {**result, "status": "ok", "kernel": kernel}


def package_versions(backend):
    versions = {}
    for package in (
        "torch",
        "torch-npu",
        "triton-ascend",
        "tilelang",
        "ptoas",
        "cann-cann",
    ):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            if package != "triton-ascend" or backend == "triton":
                raise
            versions[package] = "not installed"
    return versions


def measure_backend(args, cases, save_report):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.npu.set_device(args.device)
    aclgraph = getattr(args, "aclgraph", False)
    inductor_config = benchmark_config(aclgraph)
    report = {
        "device": torch.npu.get_device_name(),
        "versions": package_versions(args.worker),
        "cann": None,
        "msprof": shutil.which("msprof"),
        "inductor_config": inductor_config,
        "min_warmup_calls": MIN_WARMUP_CALLS,
        "cases": {},
    }
    if aclgraph and args.worker not in ("eager", "npugraph_ex"):
        report["compile_options"] = inductor_options(args.worker, aclgraph=True)
    report["profile_warmup_calls"] = PROFILE_WARMUP_CALLS
    with suppress(cann_cann.CannCannError, OSError):
        report["cann"] = str(cann_cann.ascend_home())
        report["cann_version"] = cann_cann.cann_version()
    if args.worker == "triton":
        report["triton_strict_sum_compatibility"] = prepare_triton()

    def save_case(name, result):
        report["cases"][name] = result
        save_report(report)

    with torch.inference_mode(), config.patch(inductor_config):
        if args.worker == "npugraph_ex":
            report["compile_options"] = {
                key: fn.__name__ for key, fn in npugraph_ex_options().items()
            }
        for name, case in cases.items():
            print(f"{args.worker} / {name}", flush=True)
            artifacts = args.output_dir / "artifacts" / name / args.worker
            try:
                result = measure_case(case, args, artifacts, partial(save_case, name))
                if result["status"] == "ok":
                    result["kernel_csv"] = str(
                        (artifacts / "kernel_details.csv").relative_to(args.output_dir)
                    )
                    if args.trace:
                        result["trace"] = str(
                            (artifacts / "trace_view.json").relative_to(args.output_dir)
                        )
            except Exception as error:
                traceback.print_exc()
                message = f"{type(error).__name__}: {error}"
                checkpoint = report["cases"].get(name)
                if checkpoint is None:
                    result = {"status": "error", "error": message}
                else:
                    result = {**checkpoint, "profile_error": message}
            if args.worker not in ("eager", "npugraph_ex") and case.compile_options:
                result["compile_options"] = case.compile_options
            save_case(name, result)
