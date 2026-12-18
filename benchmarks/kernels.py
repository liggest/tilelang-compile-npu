"""Shared task filtering for regular measurements and offline profiles."""

import csv
import math
from collections import Counter
from decimal import Decimal
from itertools import pairwise

KERNEL_CORES = {"AI_CORE", "AI_VECTOR_CORE", "AI_CPU", "MIX_AIC", "MIX_AIV"}


def kernel_rows(csv_path, excluded=None):
    with csv_path.open(newline="") as handle:
        rows = csv.DictReader(handle)
        required = {"Name", "Accelerator Core", "Duration(us)"}
        if not required.issubset(rows.fieldnames or ()):
            raise RuntimeError(f"Missing kernel timing columns in {csv_path}")
        for row in rows:
            core = row["Accelerator Core"].strip().upper().replace(" ", "_")
            if core not in KERNEL_CORES:
                if excluded is not None:
                    excluded[core] += 1
                continue
            duration = float(row["Duration(us)"])
            if not math.isfinite(duration) or duration < 0:
                raise RuntimeError(f"Invalid kernel duration in {csv_path}: {duration}")
            yield row, core, duration


def ns(value):
    # Epoch microseconds have more significant digits than a double can store.
    return int(Decimal(str(value).strip()) * 1000)


def replay_windows(events, calls):
    # Host and device clocks can differ by more than one complete forward.
    boundaries = sorted(
        ns(e["ts"])
        for e in events
        if e.get("ph") == "X"
        and e["name"] == "benchmark.boundary"
        and "Task Id" in e.get("args", {})
    )
    if len(boundaries) != calls + 1:
        raise ValueError(
            f"Expected {calls + 1} device boundaries, got {len(boundaries)}"
        )
    return list(pairwise(boundaries))


def validate_replays(events, kernels, windows, replays=None):
    """Check each synchronized replay against the device track and the CSV."""
    executions, devices = [], []
    for event in events:
        if event.get("ph") != "X":
            continue
        args = event.get("args", {})
        model = args.get("Model Id")
        if event.get("name") == "MODEL_EXECUTE":
            executions.append((ns(event["ts"]), model))
        core = args.get("Task Type")
        if core in KERNEL_CORES:
            devices.append((ns(event["ts"]), core, model))

    expected = None
    total = 0
    for start, end in windows:
        graphs = [model for t, model in executions if start <= t < end]
        if not graphs or (replays is not None and len(graphs) != replays):
            raise ValueError(
                f"Captured {len(graphs)} MODEL_EXECUTE events, expected {replays or 'replay'}"
            )
        trace = [(t, core, model) for t, core, model in devices if start <= t < end]
        # An incomplete export may contain only graph-external input copies.
        if None in graphs or not set(graphs).issubset(model for _, _, model in trace):
            raise ValueError("Missing device kernels for a replayed graph")
        rows = [(t, name, core) for t, name, core in kernels if start <= t < end]
        if Counter((t, c) for t, c, _ in trace) != Counter((t, c) for t, _, c in rows):
            raise ValueError("Replay device events do not match kernel_details.csv")
        batch = (graphs, Counter((name, core) for _, name, core in rows))
        if expected is not None and batch != expected:
            raise ValueError("Inconsistent graphs or device kernels across replays")
        expected = batch
        total += len(graphs)
    if any(t < windows[0][0] or t >= windows[-1][1] for t, _, _ in kernels):
        raise ValueError("Device kernels outside replay windows")
    return total
