"""Frozen fp32 benchmarks: one backend per process; caller runs serially.

Use --summarize triton.json ascend.json pto.json for the per-case ratio table.
--case is exploratory and cannot pass the full gate. Generated source and node
evidence go to <output stem>.artifacts/ unless --artifacts-dir is supplied.
Cache directories and the native Triton compiler launcher belong to the caller.
"""

import argparse
import ast
import gc
import importlib.metadata
import json
import os
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns
from unittest import mock


def stats(samples):
    mean = statistics.mean(samples)
    return {
        "samples": samples,
        "median": statistics.median(samples),
        "mean": mean,
        "cv": statistics.stdev(samples) / mean if len(samples) > 1 and mean else 0.0,
    }


def make_model(torch, name, scale):
    if name in {"fusion", "fusion_outputs"}:

        def fusion(a, bias, multiplier):
            intermediate = a + bias
            output = torch.relu(intermediate * multiplier)
            return (intermediate, output) if name == "fusion_outputs" else output

        return fusion
    return {
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
        "mul": lambda a, b: a * b,
        "relu": lambda a: torch.relu(a),
        "chain": lambda a, b: torch.relu((a + b) * scale),
    }[name]


def realize_pointwise(graph):
    """Separate LoopBodies before scheduling, equally for all three backends."""
    import torch

    for node in graph.nodes:
        if node.op == "call_function" and node.target in {
            torch.ops.aten.add.Tensor,
            torch.ops.aten.mul.Tensor,
            torch.ops.aten.relu.default,
        }:
            node.meta["inductor_realize_to_strides"] = True


def scheduler_snapshot(nodes):
    from torch._inductor.scheduler import FusedSchedulerNode, SchedulerNode

    records = []
    for node in nodes:
        children = []
        for part in node.get_nodes():
            detail = {
                "name": part.get_name(),
                "type": type(part).__name__,
                "outputs": sorted(part.get_buffer_names()),
                "extern": part.is_extern(),
            }
            if isinstance(part, SchedulerNode):
                detail.update(
                    loop_body_id=id(part._body),
                    body=part._body.debug_str(),
                    ranges=str(part.get_ranges()),
                    dependencies=str(part.read_writes),
                )
            children.append(detail)
        records.append(
            {
                "name": node.get_name(),
                "type": type(node).__name__,
                "fused": isinstance(node, FusedSchedulerNode),
                "children": children,
            }
        )
    return records


def save_artifacts(directory, modules, before, after, case):
    """Save real emitted source and static call sites, never runtime copy counts."""
    directory.mkdir(parents=True, exist_ok=True)
    evidence = {"wrappers": [], "before_fusion": before, "after_fusion": after}
    errors = []
    for index, (source, module) in enumerate(modules):
        wrapper_path = directory / f"wrapper_{index}.py"
        wrapper_path.write_text(source)
        tree = ast.parse(source)
        kernels, calls = {}, []
        for node in tree.body:
            if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
                continue
            function = ast.unparse(node.value.func)
            if function not in {"_tlcn_compile_kernel", "async_compile.triton"}:
                continue
            name = node.targets[0].id
            tilelang = function == "_tlcn_compile_kernel"
            frontend = ast.literal_eval(node.value.args[0 if tilelang else 1])
            path = directory / f"wrapper_{index}_{name}.py"
            path.write_text(frontend)
            kernels[name] = {
                "frontend": path.name,
                "definition_line": node.lineno,
                "kind": "tilelang" if tilelang else "triton",
                "frontend_copy_call_sites": [
                    {
                        "line": call.lineno,
                        "source": ast.get_source_segment(frontend, call),
                    }
                    for call in ast.walk(ast.parse(frontend))
                    if isinstance(call, ast.Call) and ast.unparse(call.func) == "T.copy"
                ],
            }
            if tilelang and module is not None:
                try:
                    path = directory / f"wrapper_{index}_{name}_device.txt"
                    path.write_text(getattr(module, name).get_kernel_source())
                    kernels[name]["device_source"] = path.name
                except Exception as error:
                    errors.append(f"{name} device source: {error}")
        for function in ast.walk(tree):
            if not isinstance(function, ast.FunctionDef) or function.name != "call":
                continue
            for call in ast.walk(function):
                if not isinstance(call, ast.Call):
                    continue
                name = ast.unparse(call.func)
                if name in kernels or name.removesuffix(".run") in kernels:
                    kind = "kernel"
                elif name == "copy_if_misaligned":
                    kind = "conditional_alignment_copy"
                elif name.endswith(".copy_") or name.startswith("aten.copy_"):
                    kind = "copy"
                elif name.startswith(("extern_kernels.", "aten.", "torch.ops.")):
                    kind = "extern"
                else:
                    kind = "other"
                calls.append(
                    {
                        "kind": kind,
                        "line": call.lineno,
                        "source": ast.get_source_segment(source, call),
                    }
                )
        evidence["wrappers"].append(
            {
                "source": wrapper_path.name,
                "kernels": kernels,
                "call_sites": sorted(calls, key=lambda call: call["line"]),
                "static_counts": {
                    kind: sum(call["kind"] == kind for call in calls)
                    for kind in (
                        "kernel",
                        "copy",
                        "conditional_alignment_copy",
                        "extern",
                    )
                },
            }
        )
        if not kernels or not any(call["kind"] == "kernel" for call in calls):
            errors.append(f"{wrapper_path.name}: no recognized pointwise kernel")
    if not modules or not before or not after:
        errors.append("Missing emitted wrapper or scheduler evidence")
    if case.get("realize_pointwise"):
        # Names link pre/post nodes; distinct body ids exclude a single LoopBody chain.
        pre = before[0] if len(before) == 1 else []
        post = after[0] if len(after) == 1 else []
        parts = [child for node in pre for child in node["children"]]
        fused = post[0]["children"] if len(post) == 1 and post[0]["fused"] else []
        expected = case["expected_scheduler_nodes"]
        evidence["fusion_verified"] = (
            len(pre) == len(parts) == len(fused) == expected
            and len({part.get("loop_body_id") for part in parts}) == expected
            and len({part.get("loop_body_id") for part in fused}) == expected
            and all("loop_body_id" in part for part in parts + fused)
            and {part["name"] for part in parts} == {part["name"] for part in fused}
        )
        if not evidence["fusion_verified"]:
            errors.append("Expected distinct SchedulerNodes fused into one kernel")
    evidence.update(status="error" if errors else "ok", errors=errors)
    write_json(directory / "evidence.json", evidence)
    return {"status": evidence["status"], "path": str(directory / "evidence.json")}


def wall_call(fn, inputs, npu):
    start = perf_counter_ns()
    output = fn(*inputs)
    npu.synchronize()
    return output, (perf_counter_ns() - start) / 1e6


def measure(
    torch, case, manifest, protocol, kwargs, device, artifacts_dir, *, submit_only=False
):
    from torch._inductor import config
    from torch._inductor.graph import GraphLowering
    from torch.utils._pytree import tree_map

    generator = torch.Generator(device="cpu").manual_seed(manifest["seed"])
    inputs = [
        torch.randn(shape, generator=generator, dtype=torch.float32).to(device)
        for shape in case["input_shapes"]
    ]
    fn = make_model(torch, case["model"], manifest["parameters"]["chain_scale"])
    reference = fn(*inputs)
    torch.npu.synchronize()
    torch._dynamo.reset()
    before, after, modules, compilation = [], [], [], []
    original_backend = torch._TorchCompileInductorWrapper.__call__
    original_module = GraphLowering._compile_to_module_lines

    def timed_backend(self, *args, **call_kwargs):
        start = perf_counter_ns()
        try:
            return original_backend(self, *args, **call_kwargs)
        finally:
            compilation.append((perf_counter_ns() - start) / 1e6)

    def capture_module(self, code):
        index = len(modules)
        modules.append((code.value, None))
        module = original_module(self, code)
        modules[index] = (code.value, module)
        return module

    def capture_before(nodes):
        before.append(scheduler_snapshot(nodes))
        return nodes

    def capture_after(nodes):
        after.append(scheduler_snapshot(nodes))
        return nodes

    try:
        with (
            config.patch(
                force_disable_caches=True,
                post_grad_custom_post_pass=(
                    realize_pointwise if case.get("realize_pointwise") else None
                ),
                _pre_fusion_custom_pass=capture_before,
                _post_fusion_custom_pass=capture_after,
            ),
            mock.patch.object(
                torch._TorchCompileInductorWrapper, "__call__", timed_backend
            ),
            mock.patch.object(
                GraphLowering, "_compile_to_module_lines", capture_module
            ),
        ):
            start = perf_counter_ns()
            compiled = torch.compile(fn, **kwargs)
            setup = (perf_counter_ns() - start) / 1e6
            output, first = wall_call(compiled, inputs, torch.npu)
    finally:
        # Includes failure artifacts; filesystem work is outside every timed interval.
        evidence = save_artifacts(artifacts_dir, modules, before, after, case)
    if evidence["status"] != "ok" or not compilation:
        raise RuntimeError(
            f"Incomplete compilation/fusion evidence: {evidence['path']}"
        )
    torch.testing.assert_close(
        tree_map(lambda value: value.cpu(), output),
        tree_map(lambda value: value.cpu(), reference),
        rtol=protocol["rtol"],
        atol=protocol["atol"],
    )
    # Clear compilation/inspection garbage before measuring steady-state calls.
    # Automatic GC stays in its normal state throughout warmup and sampling.
    gc_start = perf_counter_ns()
    collected = gc.collect()
    prewarm_gc = {
        "collected": collected,
        "elapsed_ms": (perf_counter_ns() - gc_start) / 1e6,
        "enabled_during_sampling": gc.isenabled(),
    }
    warmup_start = perf_counter_ns()
    warmup_calls = 0
    while (
        warmup_calls < protocol["warmup_calls"]
        or (perf_counter_ns() - warmup_start) / 1e6 < protocol["warmup_ms"]
    ):
        output, _ = wall_call(compiled, inputs, torch.npu)
        warmup_calls += 1
    warmup_elapsed_ms = (perf_counter_ns() - warmup_start) / 1e6
    host, device_times = [], []
    for _ in range(protocol["samples_per_metric"]):
        output, elapsed = wall_call(compiled, inputs, torch.npu)
        host.append(elapsed)
    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    start.record()
    end.record()
    end.synchronize()
    for _ in range(protocol["samples_per_metric"]):
        start.record()
        output = compiled(*inputs)
        end.record()
        end.synchronize()
        device_times.append(start.elapsed_time(end))  # Native NPU event unit: ms.
    result = {
        "status": "ok",
        "torch_compile_setup_ms": stats([setup]),
        "backend_compile_ms": {"segments": compilation, "total": sum(compilation)},
        "first_call_ms": stats([first]),
        "prewarm_gc": prewarm_gc,
        "warmup": {"calls": warmup_calls, "elapsed_ms": warmup_elapsed_ms},
        "warm_host_ms": stats(host),
        "device_event_ms": stats(device_times),
        "evidence": evidence,
    }
    if submit_only:
        submissions = []
        for _ in range(protocol["samples_per_metric"]):
            torch.npu.synchronize()
            start = perf_counter_ns()
            output = compiled(*inputs)
            submissions.append((perf_counter_ns() - start) / 1e6)
            torch.npu.synchronize()
        result["submit_only_ms"] = stats(submissions)
    return result, compiled, inputs


def profile_case(torch, compiled, inputs, directory, *, level=1, metrics="pipe"):
    """Optional diagnostic after measurement; never used by the timing gate."""
    from torch_npu.profiler import (
        AiCMetrics,
        ProfilerActivity,
        ProfilerLevel,
        _ExperimentalConfig,
        profile,
        tensorboard_trace_handler,
    )

    torch.npu.synchronize()
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
        experimental_config=_ExperimentalConfig(
            profiler_level=getattr(ProfilerLevel, f"Level{level}"),
            aic_metrics={
                "none": AiCMetrics.AiCoreNone,
                "pipe": AiCMetrics.PipeUtilization,
                "memory": AiCMetrics.Memory,
                "memory-ub": AiCMetrics.MemoryUB,
            }[metrics],
            data_simplification=False,
        ),
        on_trace_ready=tensorboard_trace_handler(str(directory)),
    ) as profiler:
        for _ in range(3):
            _output = compiled(*inputs)
            torch.npu.synchronize()
            profiler.step()
    return {"directory": str(directory), "calls": 3, "level": level, "metrics": metrics}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def benchmark(args, manifest, protocol):
    import torch
    import torch_npu
    from torch_npu.utils._dynamo import _NpuBackendScope

    # Configure before CPU input generation or assert_close can start parallel work.
    # In particular, OpenMP workers from correctness checks must not spin in warm timing.
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)

    options = {"npu_backend": "default"}
    if args.backend != "triton":
        import tilelang_compile_npu as tlcn

        tlcn.install()
        options = {
            "npu_backend": "tilelang",
            "tilelang_options": {
                "target": args.backend,
                "execution_backend": "tvm_ffi",
            },
        }
    kwargs = {
        "backend": "inductor",
        "dynamic": False,
        "fullgraph": True,
        "options": options,
    }
    torch.npu.set_device(args.device)
    # Native backend loading installs passes; finish it before the per-case
    # observation/fusion hooks, including when a fusion case runs first.
    with _NpuBackendScope(options["npu_backend"]):
        pass
    versions = {"torch": torch.__version__, "torch_npu": torch_npu.__version__}
    package = "triton-ascend" if args.backend == "triton" else "tilelang"
    versions[package] = importlib.metadata.version(package)
    if package == "tilelang":
        versions["tilelang_distribution"] = versions.pop(package)
    report = {
        "backend": args.backend,
        "versions": versions,
        "device": {"index": args.device, "name": torch.npu.get_device_name()},
        "cpu": {
            "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
            "affinity": sorted(os.sched_getaffinity(0)),
        },
        "manifest": manifest,
        "protocol": protocol,
        "compile_kwargs": kwargs,
        "scope": "exploration" if args.case else "full_manifest",
        "selected_cases": args.case or [case["name"] for case in manifest["cases"]],
        "diagnostics": {"profile": args.profile, "submit_only": args.submit_only},
        "artifacts_dir": str(args.artifacts_dir),
        "compiler_environment": {
            key: os.getenv(key)
            for key in (
                "ASCEND_HOME_PATH",
                "ASCEND_RT_VISIBLE_DEVICES",
                "CC",
                "CXX",
                "TLCN_TRITON_CXX",
                "TORCHINDUCTOR_COMPILE_THREADS",
                "TORCH_WARM_POOL",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OMP_WAIT_POLICY",
                "KMP_BLOCKTIME",
            )
        },
        "cache_dirs": {
            key: os.getenv(key)
            for key in (
                "TORCHINDUCTOR_CACHE_DIR",
                "TRITON_CACHE_DIR",
                "TILELANG_CACHE_DIR",
            )
        },
        "results": {},
    }
    with torch.inference_mode():
        for case in manifest["cases"]:
            if args.case and case["name"] not in args.case:
                continue
            try:
                result, compiled, inputs = measure(
                    torch,
                    case,
                    manifest,
                    protocol,
                    kwargs,
                    f"npu:{args.device}",
                    args.artifacts_dir / case["name"],
                    submit_only=args.submit_only,
                )
                if args.profile:
                    try:
                        result["profile"] = profile_case(
                            torch,
                            compiled,
                            inputs,
                            args.artifacts_dir / case["name"] / "profile",
                            level=args.profile_level,
                            metrics=args.profile_metrics,
                        )
                    except Exception as error:
                        result["profile"] = {
                            "error": f"{type(error).__name__}: {error}"
                        }
            except Exception as error:
                result = {
                    "status": "error",
                    "error": f"{type(error).__name__}: {error}",
                }
            # Read the runtime version after compilation has loaded TileLang;
            # provenance collection must not change its initialization order.
            if package == "tilelang" and "tilelang" in sys.modules:
                versions[package] = sys.modules["tilelang"].__version__
            report["results"][case["name"]] = result
            write_json(args.output, report)
            print(f"{args.backend} {case['name']}: {result['status']}", flush=True)
    return all(row["status"] == "ok" for row in report["results"].values())


def summarize(paths):
    reports = [json.loads(Path(path).read_text()) for path in paths]
    runs = {report["backend"]: report for report in reports}
    if len(reports) != 3 or set(runs) != {"triton", "ascend", "pto"}:
        raise ValueError("Need one result file each for triton, ascend, pto")
    baseline = runs["triton"]
    for report in reports:
        if any(
            report[key] != baseline[key] for key in ("manifest", "protocol", "device")
        ):
            raise ValueError("Case definitions, protocol and device must match")
        if any(
            report["versions"][key] != baseline["versions"][key]
            for key in ("torch", "torch_npu")
        ):
            raise ValueError("Torch and torch_npu versions must match")
    root = Path(__file__).resolve().parent
    frozen_manifest = json.loads((root / "cases.json").read_text())
    frozen_protocol = json.loads((root / "protocol.json").read_text())
    gate = frozen_protocol["gate"]
    # A complete historical cohort remains comparable on its own settings.
    # The reports must agree with each other, not with today's sampling defaults.
    complete = (
        baseline["manifest"] == frozen_manifest
        and all(report.get("scope") == "full_manifest" for report in reports)
        and all(
            set(report["results"])
            == {case["name"] for case in frozen_manifest["cases"]}
            for report in reports
        )
    )
    print(
        "Scope: full frozen manifest"
        if complete
        else "Scope: exploratory/incomplete; full gate cannot pass"
    )
    metric, statistic = gate["metric"], gate["statistic"]
    rows = []
    print(
        "| case | Tr host ms | Ascend/Tr host | PTO/Tr host | Ascend/Tr event | PTO/Tr event | status |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | --- |")
    for case in baseline["manifest"]["cases"]:
        data = [
            runs[b]["results"].get(case["name"]) for b in ("triton", "ascend", "pto")
        ]
        row = {
            "case": case["name"],
            "status": "MISSING/ERROR",
            "host_ratios": [],
            "event_ratios": [],
            "host_cv": [],
        }
        if all(item and item["status"] == "ok" for item in data):
            for key, field in (
                (metric, "host_ratios"),
                ("device_event_ms", "event_ratios"),
            ):
                denominator = data[0][key][statistic]
                row[field] = [
                    item[key][statistic] / denominator if denominator > 0 else None
                    for item in data[1:]
                ]
            ratios = row["host_ratios"]
            row["status"] = (
                "PASS"
                if all(
                    r is not None and r <= gate["max_tl_over_triton"] for r in ratios
                )
                else "FAIL"
            )
            row["host_cv"] = [item[metric]["cv"] for item in data]
            if any(item.get("evidence", {}).get("status") != "ok" for item in data):
                row["status"] += "; EVIDENCE MISSING"
        host = (
            data[0][metric][statistic]
            if data[0] and data[0]["status"] == "ok"
            else None
        )
        values = (
            [host]
            + (row["host_ratios"] or [None, None])
            + (row["event_ratios"] or [None, None])
        )
        cells = " | ".join(
            "n/a" if value is None else f"{value:.4f}" for value in values
        )
        print(f"| {case['name']} | {cells} | {row['status']} |")
        rows.append(row)
    return {
        "gate": gate,
        "recorded_gate": baseline["protocol"]["gate"],
        "reports": [str(path) for path in paths],
        "scope": "full_manifest" if complete else "exploration_or_incomplete",
        "rows": rows,
        "passed": complete
        and bool(rows)
        and all(row["status"] == "PASS" for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("triton", "ascend", "pto"))
    parser.add_argument("--output", help="Result JSON; optional for --summarize")
    parser.add_argument("--case", action="append", help="Exact case name; repeatable")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--artifacts-dir", type=Path, help="Default: <output stem>.artifacts/"
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Profile three extra warm calls after timing (default: Level1 + PipeUtilization)",
    )
    parser.add_argument(
        "--profile-level",
        type=int,
        choices=(1, 2),
        default=1,
        help="Independent profiler collection level; Level2 adds runtime API detail",
    )
    parser.add_argument(
        "--profile-metrics",
        choices=("none", "pipe", "memory", "memory-ub"),
        default="pipe",
        help="One PMU group per diagnostic run; 'none' disables PMU collection",
    )
    parser.add_argument(
        "--submit-only",
        action="store_true",
        help="Add a host submission diagnostic; gate stays host+sync",
    )
    parser.add_argument("--summarize", nargs=3, metavar="FILE")
    args = parser.parse_args()
    if args.summarize:
        summary = summarize(args.summarize)
        if args.output:
            write_json(args.output, summary)
        raise SystemExit(0 if summary["passed"] else 1)
    if args.backend is None or args.output is None:
        parser.error("Benchmark mode requires --backend and --output")
    if args.artifacts_dir is None:
        args.artifacts_dir = Path(args.output).with_suffix(".artifacts")
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "cases.json").read_text())
    protocol = json.loads((root / "protocol.json").read_text())
    unknown = set(args.case or []) - {case["name"] for case in manifest["cases"]}
    if unknown:
        parser.error(f"Unknown cases: {sorted(unknown)}")
    if (
        manifest["dtype"] != "float32"
        or protocol["warmup_calls"] < 1
        or protocol["warmup_ms"] < 0
        or protocol["samples_per_metric"] < 1
    ):
        parser.error(
            "Protocol requires fp32, positive warmup/sample counts and nonnegative warmup_ms"
        )
    raise SystemExit(0 if benchmark(args, manifest, protocol) else 1)


if __name__ == "__main__":
    main()
