"""Join device rows to marked host submissions within one profiler export."""

import json
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation

from benchmarks.kernels import kernel_rows, ns, replay_windows, validate_replays


def read_tasks(path):
    tasks = []
    for row, core, duration in kernel_rows(path):
        try:
            start = ns(row.get("Start Time(us)"))
        except (InvalidOperation, ValueError, OverflowError):
            start = None
        tasks.append(
            {
                "id": len(tasks),
                "name": row["Name"],
                "core": core,
                "duration_us": duration,
                "blocks": row.get("Block Num"),
                "mix_blocks": row.get("Mix Block Num"),
                "device": row.get("Device_id", "").strip(),
                "stream": row.get("Stream ID", "").strip(),
                "task": row.get("Task ID", "").strip(),
                "start_ns": start,
                "pmu": {k: v for k, v in row.items() if k.startswith(("aic", "aiv"))},
            }
        )
    return tasks


def position(event):
    return event["pid"], event["tid"], ns(event["ts"])


def contains(span, event):
    start = ns(span["ts"])
    return span["tid"] == event["tid"] and start <= ns(event["ts"]) < start + ns(
        span["dur"]
    )


def correlate(events, tasks, sites, windows=()):
    """Match explicitly linked events only. Never zip by launch order or name."""
    starts = defaultdict(list)
    ends = defaultdict(list)
    devices = defaultdict(list)
    submissions = defaultdict(list)
    enqueue = defaultdict(list)
    dequeue = defaultdict(list)
    forwards, markers, captures = [], [], []
    device_ids = {t["device"] for t in tasks}
    single_device = next(iter(device_ids)) if len(device_ids) == 1 else None
    for event in events:
        cat = event.get("cat")
        args = event.get("args", {})
        name = event.get("name", "")
        if cat in {"async_npu", "HostToDevice"} and "id" in event:
            edge = cat, event["id"]
            if event["ph"] == "s":
                starts[edge].append(event)
            elif event["ph"] == "f":
                ends[position(event)].append(edge)
        if event["ph"] != "X":
            continue
        if name == "benchmark.forward":
            forwards.append(event)
        elif name == "benchmark.capture":
            captures.append(event)
        elif name.startswith("benchmark.site:"):
            markers.append(event)
        elif cat == "enqueue" and "correlation_id" in args:
            enqueue[args["correlation_id"]].append(event)
        elif cat == "dequeue":
            dequeue[event["tid"]].append(event)
        elif "Task Id" in args:
            device = str(args.get("Device Id", args.get("Device ID", single_device)))
            stream = str(args.get("Physic Stream Id", event["tid"]))
            devices[device, stream, str(args["Task Id"]), ns(event["ts"])].append(event)
        elif args.get("connection_id") is not None and name.startswith(
            ("AscendCL@", "Node@", "Runtime@")
        ):
            submissions[args["connection_id"]].append(event)

    forwards.sort(key=lambda e: ns(e["ts"]))
    scopes = defaultdict(list)
    for info in sites.values():
        info["marker_counts"] = [0] * len(forwards)
    for marker in markers:
        site = marker["name"].removeprefix("benchmark.site:")
        if site in sites:
            for i, forward in enumerate(forwards):
                if contains(forward, marker):
                    sites[site]["marker_counts"][i] += 1
                    scopes[marker["tid"]].append((marker, i, site))
                    break
            else:
                if any(contains(span, marker) for span in captures):
                    # Recording happens once. Each linked replay gets its own
                    # forward index from the synchronized device timestamp.
                    sites[site]["captured"] = True
                    scopes[marker["tid"]].append((marker, None, site))

    def owners(host):
        # The CANN and Python tracks have different synthetic pids. On a
        # worker thread, follow the task queue back to the Python enqueue.
        for span in dequeue[host["tid"]]:
            if contains(span, host):
                for source in enqueue[span["args"].get("correlation_id")]:
                    yield from in_scope(source)
        yield from in_scope(host)

    def in_scope(event):
        for marker, i, site in scopes[event["tid"]]:
            if contains(marker, event):
                yield i, site

    def key(t):
        return t["device"], t["stream"], t["task"], t["start_ns"]

    counts = Counter(map(key, tasks))
    for task in tasks:
        rows = devices[key(task)]
        if not task["device"] or len(rows) != 1 or counts[key(task)] != 1:
            task["unmatched"] = "missing or ambiguous device event"
            continue
        device = rows[0]
        candidates = defaultdict(set)
        for edge in ends[position(device)]:
            for host in starts[edge]:
                for owner in owners(host):
                    candidates[owner].add(edge[0])
        # Direct TileLang calls can lack the HostToDevice start. The enclosing
        # AscendCL event shares the device connection_id, unlike the nested
        # Runtime@LaunchKernelV2 event.
        connection = device["args"].get("connection_id")
        for host in submissions[connection]:
            for owner in owners(host):
                candidates[owner].add("connection_id")
        if len(candidates) != 1:
            task["unmatched"] = (
                "ambiguous host markers" if candidates else "no linked host marker"
            )
            continue
        (forward, site), evidence = next(iter(candidates.items()))
        if forward is None:
            forward = next(
                (
                    i
                    for i, (start, end) in enumerate(windows)
                    if start <= task["start_ns"] < end
                ),
                None,
            )
            if forward is None:
                task["unmatched"] = "outside synchronized forward"
                continue
            evidence.add("graph_capture")
        task.update(forward=forward, site=site, evidence=sorted(evidence))
        if sites[site].get("kind") == "graph_input":
            continue
        if not sites[site]["sources"] or sites[site].get("unknown_origins"):
            task["unmatched"] = "unknown FX origin"
    return len(forwards)


def load_profile(path, calls, worker_error=None, *, replays=None):
    """Keep available data when an individual export or trace link is missing."""
    run = {"calls": calls, "errors": [], "sites": {}, "nodes": [], "tasks": []}
    files = ("compile_metadata.json", "trace_view.json", "kernel_details.csv")
    try:
        metadata = json.loads((path / files[0]).read_text())
        if metadata["calls"] != calls or metadata["backend"] != path.parent.name:
            raise ValueError("Diagnostic metadata does not match this run")
        run.update(metadata)
    except (OSError, ValueError, KeyError) as error:
        run["errors"].append(worker_error or str(error))
    run["artifacts"] = [name for name in files if (path / name).is_file()]
    errors = run["errors"]
    try:
        tasks = run["tasks"] = read_tasks(path / "kernel_details.csv")
    except (OSError, RuntimeError, ValueError, TypeError, InvalidOperation) as error:
        errors.append(str(error))
        return run

    try:
        events = json.loads((path / "trace_view.json").read_text(), parse_float=Decimal)
        if isinstance(events, dict):
            events = events["traceEvents"]
        windows = ()
        if run.get("aclgraph"):
            windows = replay_windows(events, calls)
            if any(t["start_ns"] is None for t in tasks):
                raise ValueError("Missing device timestamps")
            # Keep the original recording in the raw profile for host links.
            # Only steady-state forwards contribute to timings and PMU metrics.
            tasks[:] = [t for t in tasks if t["start_ns"] >= windows[0][0]]
            for index, task in enumerate(tasks):
                task["id"] = index
            kernels = [(t["start_ns"], t["name"], t["core"]) for t in tasks]
            run["model_executions"] = validate_replays(
                events, kernels, windows, replays
            )
        count = correlate(events, tasks, run["sites"], windows)
        run["captured_calls"] = count
        run["timing_valid"] = bool(count == calls and tasks and len(tasks) % count == 0)
        if not run["timing_valid"]:
            errors.append(
                f"Captured {len(tasks)} tasks in {count}/{calls} forward markers"
            )
        if count:
            run["calls"] = count
        launches = sum(
            e.get("ph") == "X" and e["name"].startswith("Runtime@LaunchKernel")
            for e in events
        )
        if not run.get("aclgraph") and launches and launches != len(tasks):
            run["timing_valid"] = False
            errors.append(f"Captured {len(tasks)} tasks for {launches} kernel launches")
        for site, info in run["sites"].items():
            if (
                not info.get("captured")
                and info.get("kind") != "graph_input"
                and not all(info["marker_counts"])
            ):
                errors.append(f"Missing forward marker for call site {site}")
    except (OSError, ValueError, TypeError, KeyError, InvalidOperation) as error:
        run["timing_valid"] = False
        errors.append(f"Trace association failed: {error}")
        for task in tasks:
            task["unmatched"] = "trace unavailable"
    run["sequence"] = check_sequence(path.parent / "kernel_details.csv", tasks)
    # Eager uses an FX interpreter for marking. A mismatch invalidates the
    # baseline. For compiled graphs, keep the independently measured groups
    # but warn that they cannot explain the regular result.
    if path.parent.name == "eager":
        if run["sequence"]["matches"] is False:
            errors.append("Marked and regular Eager kernel sequences differ")
        elif "error" in run["sequence"]:
            errors.append(
                f"Cannot validate regular Eager sequence: {run['sequence']['error']}"
            )
    return run


def check_sequence(path, tasks):
    """Cross-check the two captures, never transfer timings between them."""
    try:
        regular = read_tasks(path)
    except (OSError, RuntimeError, ValueError, TypeError) as error:
        return {"matches": None, "error": str(error)}
    if not regular or not tasks:
        return {"matches": None, "error": "Empty kernel sequence"}
    for i, (a, b) in enumerate(zip(regular, tasks, strict=False)):
        if (a["name"], a["core"]) != (b["name"], b["core"]):
            return {
                "matches": False,
                "index": i,
                "regular": [a["name"], a["core"]],
                "diagnostic": [b["name"], b["core"]],
            }
    if len(regular) != len(tasks):
        return {"matches": False, "index": min(len(regular), len(tasks))}
    # Autotuning can change launch dimensions without changing the name.
    different_blocks = sum(
        any(
            a[k] is not None and b[k] is not None and a[k] != b[k]
            for k in ("blocks", "mix_blocks")
        )
        for a, b in zip(regular, tasks, strict=True)
    )
    return {"matches": True, "different_blocks": different_blocks}
