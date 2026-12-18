"""Compare torch.compile backends with optional ACLGraph replay."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKENDS = {
    "eager": "torch.compile / eager",
    "triton": "Inductor / Triton-Ascend",
    "ascend": "Inductor / TileLang / Ascend",
    "pto": "Inductor / TileLang / PTO",
}

ACLGRAPH_BACKENDS = {
    "eager": BACKENDS["eager"],
    "npugraph_ex": "torch.compile / npugraph_ex",
    **{key: f"{label} + ACLGraph" for key, label in BACKENDS.items() if key != "eager"},
}


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def seed_int(value):
    seed = int(value)
    if not -(2**63) <= seed < 2**64:
        raise argparse.ArgumentTypeError(
            "seed is outside the PyTorch manual_seed range"
        )
    return seed


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=path.parent, prefix=f".{path.name}."
    ) as staging:
        temporary = Path(staging) / path.name
        temporary.write_text(
            json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        temporary.replace(path)


def render_report(report, *, include_artifacts=True):
    lines = [f"# NPU benchmark — {', '.join(report['suites'])}", ""]
    aclgraph = report.get("aclgraph", False)
    backends = ACLGRAPH_BACKENDS if aclgraph else BACKENDS
    for backend in backends:
        device = report["runs"][backend].get("device")
        if device:
            run = report["runs"][backend]
            versions = [
                f"{name} {version}" for name, version in run.get("versions", {}).items()
            ]
            if run.get("cann_version"):
                versions.append(f"CANN {run['cann_version']}")
            elif run.get("cann"):
                versions.append(Path(run["cann"]).name)
            lines.extend(
                [
                    f"Device {report['device_index']} · {device}",
                    "",
                    " · ".join(versions),
                    "",
                ]
            )
            break
    settings = (
        f"Seed {report['seed']} · Warmup ≥ {report['warmup_ms']} ms · "
        f"{report['samples']} end-to-end samples"
    )
    if aclgraph:
        lines.extend(
            [
                f"{settings} per case and backend.",
                "",
                "Host measures time until the call returns. End-to-end includes NPU "
                "synchronization. Replays per call are checked separately on two inputs.",
                "",
                "| Case | Backend | End-to-end median (µs) | E2E speedup | Host median (µs) | Replays/call |",
                "| --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
    else:
        lines.extend(
            [
                f"{settings} · {report['profile_calls']} profiled forwards per case and backend.",
                "",
                "Both metrics are in µs per model call. Speedup is eager time / backend time.",
                "",
                "| Case | Backend | End-to-end median (µs) | E2E speedup |"
                " Kernel sum (µs) | Kernel speedup |"
                + (" Trace |" if include_artifacts else ""),
                "| --- | --- | ---: | ---: | ---: | ---: |"
                + (" --- |" if include_artifacts else ""),
            ]
        )
    errors = []
    for case in report["cases"]:
        baseline = report["runs"]["eager"]["cases"][case]
        for backend, label in backends.items():
            result = report["runs"][backend]["cases"][case]
            if result["status"] == "error":
                lines.append(
                    f"| {case} | {label} | error | — | — | — |"
                    + (" — |" if include_artifacts and not aclgraph else "")
                )
                errors.append(
                    f"- {case} / {backend} — {result['error'].splitlines()[0]}"
                    + (f" ([log](workers/{backend}.log))" if include_artifacts else "")
                )
                continue
            e2e = result["end_to_end_us"]["median"]
            e2e_speedup = "—"
            if e2e > 0 and "end_to_end_us" in baseline:
                e2e_speedup = f"{baseline['end_to_end_us']['median'] / e2e:.2f}×"
            if aclgraph:
                lines.append(
                    f"| {case} | {label} | {e2e:.3f} | {e2e_speedup} | "
                    f"{result['host_us']['median']:.3f} | {result['replays_per_call']} |"
                )
                continue
            kernel = result["kernel"]
            baseline_kernel = baseline.get("kernel")
            kernel_time = "—" if kernel is None else f"{kernel['sum_per_call_us']:.3f}"
            kernel_speedup = "—"
            if kernel is not None and baseline_kernel is not None:
                kernel_us = kernel["sum_per_call_us"]
                if kernel_us > 0:
                    kernel_speedup = (
                        f"{baseline_kernel['sum_per_call_us'] / kernel_us:.2f}×"
                    )
            if result["status"] == "partial":
                message = result.get("profile_error", "Profiling did not complete")
                errors.append(
                    f"- {case} / {backend} — {message.splitlines()[0]}"
                    + (f" ([log](workers/{backend}.log))" if include_artifacts else "")
                )
            trace = f"[JSON]({result['trace']})" if "trace" in result else "—"
            lines.append(
                f"| {case} | {label} | {e2e:.3f} | {e2e_speedup} | "
                f"{kernel_time} | {kernel_speedup} |"
                + (f" {trace} |" if include_artifacts else "")
            )
    for backend, run in report["runs"].items():
        if "worker_error" in run:
            errors.append(
                f"- {backend} — {run['worker_error']}"
                + (f" ([log](workers/{backend}.log))" if include_artifacts else "")
            )
    if errors:
        lines.extend(["", "## Errors", "", *errors])
    if report.get("op_analysis"):
        lines.extend(["", "[Operator groups and pipeline timings](op_analysis.md)"])
    if include_artifacts:
        lines.extend(["", "[Raw results and environment](report.json)"])
    return "\n".join(lines) + "\n"


def write_report(directory, report):
    markdown = render_report(report)
    (directory / "report.md").write_text(markdown)
    write_json(directory / "report.json", report)
    print(markdown, end="", flush=True)
    print(f"Report saved in {directory}", flush=True)


def run_benchmarks(args, case_names):
    directory = args.output_dir
    workers = directory / "workers"
    workers.mkdir()
    report = {
        "cases": case_names,
        "suites": list(args.suites),
        "suite_scripts": {name: str(path) for name, path in args.suites.items()},
        "seed": args.seed,
        "device_index": args.device,
        "warmup_ms": args.warmup_ms,
        "samples": args.samples,
        "runs": {},
    }
    backends = ACLGRAPH_BACKENDS if args.aclgraph else BACKENDS
    if args.aclgraph:
        report["aclgraph"] = True
    else:
        report["profile_calls"] = args.profile_calls
    # Keep comparison groups independent of an interactive TileLang default.
    worker_env = os.environ.copy()
    worker_env.pop("TLCN_NPUGRAPH_EX", None)
    # torch_npu resolves npu_backend="default" through this variable too.
    worker_env.pop("TORCHINDUCTOR_NPU_BACKEND", None)

    def worker(backend, label, *, diagnostic=False):
        command = [
            sys.executable,
            "-m",
            "benchmarks.run",
            "--worker",
            backend,
            "--device",
            str(args.device),
            "--output-dir",
            str(directory),
            "--warmup-ms",
            str(args.warmup_ms),
            "--samples",
            str(args.samples),
            "--seed",
            str(args.seed),
        ]
        if args.aclgraph:
            command.append("--aclgraph")
        else:
            command.extend(("--profile-calls", str(args.profile_calls)))
        for script in args.suites.values():
            command.extend(("--suite", str(script)))
        for case in case_names:
            command.extend(("--case", case))
        if diagnostic:
            command.append("--op-analysis")
        elif args.trace:
            command.append("--trace")
        if backend == "triton":
            command = ["bash", str(ROOT / "scripts/with_triton_compiler.sh"), *command]
        suffix = ".op_analysis" if diagnostic else ""
        log_path = workers / f"{backend}{suffix}.log"
        print(f"Running {label} ({len(case_names)} cases) · {log_path}", flush=True)
        with log_path.open("w") as log:
            completed = subprocess.run(
                command,
                cwd=ROOT,
                env=worker_env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        return completed.returncode

    for backend, label in backends.items():
        code = worker(backend, label)
        result_path = workers / f"{backend}.json"
        if result_path.is_file():
            run = json.loads(result_path.read_text())
        else:
            run = {"cases": {}, "worker_error": "Worker did not write results"}
        if code:
            run["worker_error"] = f"Worker exited with code {code}"
        for case in case_names:
            run["cases"].setdefault(
                case,
                {
                    "status": "error",
                    "error": run.get("worker_error", "Worker did not report this case"),
                },
            )
        report["runs"][backend] = run
    if args.op_analysis:
        report["op_analysis"] = {"worker_errors": {}}
    write_report(directory, report)
    if args.op_analysis:
        for backend, label in backends.items():
            code = worker(backend, f"{label} diagnostics", diagnostic=True)
            if code:
                report["op_analysis"]["worker_errors"][backend] = (
                    f"Diagnostic worker exited with code {code}"
                )
        write_json(directory / "report.json", report)
        from benchmarks.op_analysis.report import analyze

        analyze(directory)
    return int(
        any(
            "worker_error" in run
            or any(result["status"] != "ok" for result in run["cases"].values())
            for run in report["runs"].values()
        )
    )


def main(argv=None):
    from benchmarks.cases import discover_suites, load_cases, select_suites

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--list", action="store_true", help="List cases by suite")
    parser.add_argument(
        "--suite",
        action="append",
        metavar="NAME|SCRIPT",
        help="Repeatable suite name, Python script path, or 'all' (default: examples)",
    )
    parser.add_argument(
        "--case",
        action="append",
        metavar="CASE",
        help="Repeatable case name or suite/name in the selected suites",
    )
    parser.add_argument("--device", type=int, default=0, help="Visible NPU index")
    parser.add_argument("--seed", type=seed_int, default=42, help="CPU input seed")
    parser.add_argument(
        "--output-dir", type=Path, help="Write directly here (default: ./run_*)"
    )
    parser.add_argument(
        "--warmup-ms",
        type=positive_int,
        default=200,
        help="Minimum latency warmup time",
    )
    parser.add_argument(
        "--samples", type=positive_int, default=30, help="End-to-end samples per case"
    )
    parser.add_argument(
        "--profile-calls",
        type=positive_int,
        help="Profiled forwards per case (default: 10 in regular mode)",
    )
    parser.add_argument(
        "--trace", action="store_true", help="Keep each trace_view.json"
    )
    parser.add_argument(
        "--op-analysis",
        action="store_true",
        help="Collect marked profiles and compare operator groups and pipeline timings",
    )
    parser.add_argument(
        "--aclgraph",
        "--npugraph_ex",
        action="store_true",
        help="Compare eager, npugraph_ex and three Inductor backends with ACLGraph replay",
    )
    parser.add_argument("--worker", choices=ACLGRAPH_BACKENDS, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.aclgraph:
        if args.op_analysis or args.trace or args.profile_calls is not None:
            parser.error(
                "--aclgraph does not support --op-analysis, --trace or --profile-calls"
            )
    else:
        if args.worker == "npugraph_ex":
            parser.error("The npugraph_ex worker requires --aclgraph")
        if args.profile_calls is None:
            args.profile_calls = 10
    try:
        args.suites = select_suites(
            args.suite or ("all" if args.list else "examples",), discover_suites()
        )
        cases = load_cases(args.suites)
    except (OSError, SyntaxError, ValueError) as error:
        parser.error(str(error))
    selected = {}
    for name in args.case or cases:
        matches = [case for case in cases if name in (case, case.split("/", 1)[1])]
        if not matches:
            parser.error(
                f"Unknown case {name!r}; use --list to see the selected suites"
            )
        if len(matches) > 1:
            parser.error(f"Ambiguous case {name!r}; use a suite/name")
        selected[matches[0]] = cases[matches[0]]
    if args.list:
        for name, case in selected.items():
            print(f"{name:42} {case.model_name}")
        return 0

    if args.worker:
        if args.op_analysis:
            from benchmarks.op_analysis.capture import capture_backend

            capture_backend(args, selected)
            return 0
        from benchmarks.measure import measure_backend

        result_path = args.output_dir / "workers" / f"{args.worker}.json"
        measure_backend(args, selected, partial(write_json, result_path))
        return 0
    if args.device < 0:
        parser.error("--device must be nonnegative")
    if not args.aclgraph and not shutil.which("msprof"):
        parser.error("msprof was not found on PATH; load the CANN environment first")

    if args.output_dir is None:
        args.output_dir = Path(tempfile.mkdtemp(dir=Path.cwd(), prefix="run_"))
    else:
        args.output_dir = args.output_dir.resolve()
        try:
            args.output_dir.mkdir(parents=True, exist_ok=True)
        except FileExistsError:
            parser.error(f"--output-dir is not a directory: {args.output_dir}")
        reserved = ["workers", "artifacts", "report.md", "report.json"]
        if args.op_analysis:
            reserved.extend(["op_analysis.md", "op_analysis.json"])
        for name in reserved:
            if (args.output_dir / name).exists() or (
                args.output_dir / name
            ).is_symlink():
                parser.error(
                    f"Benchmark output already exists: {args.output_dir / name}"
                )
    return run_benchmarks(args, list(selected))


if __name__ == "__main__":
    if not __package__:
        sys.path.insert(0, str(ROOT))
    raise SystemExit(main())
