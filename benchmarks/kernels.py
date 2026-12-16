"""Shared task filtering for regular measurements and offline profiles."""

import csv
import math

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
