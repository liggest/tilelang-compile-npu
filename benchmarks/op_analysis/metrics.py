"""Compare connected components of actual tasks and original FX instances."""

import math
from collections import Counter, defaultdict

UNITS = {
    "aic": ("mac", "fixpipe", "mte1", "mte2", "mte3", "scalar"),
    "aiv": ("vec", "mte2", "mte3", "scalar"),
}


def number(value):
    try:
        n = float(value)
    except (TypeError, ValueError):
        return None
    return n if math.isfinite(n) and n >= 0 else None


def applicable(task, core):
    kind = task["core"]
    if kind in {"AI_CORE", "AI_VECTOR_CORE", "AI_CPU"}:
        return kind == {"aic": "AI_CORE", "aiv": "AI_VECTOR_CORE"}[core]
    # MIX_AIC can run both Cube and Vector instructions, or Cube alone.
    cycles = number(task["pmu"].get(f"{core}_total_cycles"))
    other = "aiv" if core == "aic" else "aic"
    return not (cycles == 0 and number(task["pmu"].get(f"{other}_total_cycles")))


def pipeline(tasks, calls):
    result = {}
    for core, units in UNITS.items():
        active = [t for t in tasks if applicable(t, core)]
        for unit in units:
            key = f"{core}_{unit}"
            # Zero cycles on both sides can mean that CANN returned an
            # empty PMU sample. Do not turn those placeholder zeroes into time.
            values = [
                number(t["pmu"].get(f"{key}_time(us)"))
                if number(t["pmu"].get(f"{core}_total_cycles")) != 0
                else None
                for t in active
            ]
            valid = [x for x in values if x is not None]
            result[key] = {
                "applicable": len(values),
                "measured": len(valid),
                "us": math.fsum(valid) / calls
                if valid and len(valid) == len(values)
                else None,
            }
    return result


def summary(tasks, calls):
    return {
        "task_ids": [t["id"] for t in tasks],
        "tasks_per_call": len(tasks) / calls,
        "us": math.fsum(t["duration_us"] for t in tasks) / calls,
        "pipeline": pipeline(tasks, calls),
    }


def signature(nodes):
    return [(n["id"], n["op"], n["target"], n["modules"], n["inputs"]) for n in nodes]


def prepare(run, nodes):
    tasks, sites, calls = run["tasks"], run["sites"], run["calls"]
    if run["nodes"] and signature(run["nodes"]) != signature(nodes):
        run["errors"].append("Dynamo graph does not match the reference graph")
        for task in tasks:
            task["unmatched"] = "different FX graph"

    sources = {node["id"] for node in nodes}
    by_site = defaultdict(list)
    unmatched = []
    for task in tasks:
        if "unmatched" not in task and not sources.issuperset(
            sites[task["site"]]["sources"]
        ):
            task["unmatched"] = "unknown FX instance"
        if "unmatched" in task:
            unmatched.append(task)
        else:
            by_site[task["site"]].append(task)
    for site, info in sites.items():
        rows = by_site[site]
        info.update(summary(rows, calls))
        per_forward = [Counter() for _ in range(calls)]
        for row in rows:
            if row["forward"] < calls:
                per_forward[row["forward"]][row["name"], row["core"]] += 1
        if any(counts != per_forward[0] for counts in per_forward):
            run["errors"].append(f"Inconsistent tasks across forwards at site {site}")
    total = math.fsum(t["duration_us"] for t in tasks)
    matched = math.fsum(t["duration_us"] for rows in by_site.values() for t in rows)
    run["coverage"] = {
        "tasks": len(tasks),
        "matched": len(tasks) - len(unmatched),
        "total_us": total,
        "matched_us": matched,
        "time_fraction": matched / total if total else None,
        "unmatched_us": math.fsum(t["duration_us"] for t in unmatched),
        "unmatched_ids": [t["id"] for t in unmatched],
        "pipeline": pipeline(tasks, calls),
    }
    run["complete"] = not run["errors"] and not unmatched and bool(tasks)
    if unmatched:
        for reason, count in Counter(t["unmatched"] for t in unmatched).items():
            run["errors"].append(f"{count} unmatched tasks ({reason})")
    for key, value in run["coverage"]["pipeline"].items():
        if value["measured"] < value["applicable"]:
            run["errors"].append(
                f"{key}_time(us) available on {value['measured']}/{value['applicable']} applicable tasks"
            )
    run["status"] = "error" if not tasks else "partial" if run["errors"] else "ok"


def components(nodes, runs):
    # Joining all backend edges takes the transitive closure of the different
    # fusion boundaries. Keep the original per-site edges in the output.
    owner = {n["id"]: {n["id"]} for n in nodes}
    for run in runs.values():
        for site in run["sites"].values():
            if site["task_ids"]:
                merged = set().union(*(owner[src] for src in site["sources"]))
                for src in merged:
                    owner[src] = merged
    seen = set()
    for src, group in owner.items():
        if src not in seen:
            seen.update(group)
            yield [key for key in owner if key in group]


def group_result(run, sources, no_work):
    rows = []
    site_ids = []
    covered = set(no_work)
    if run["complete"]:
        covered.update(n["id"] for n in run["nodes"] if n.get("unused"))
    for site, info in run["sites"].items():
        if info["task_ids"] and set(sources).intersection(info["sources"]):
            site_ids.append(site)
            covered.update(info["sources"])
            rows.extend(run["tasks"][i] for i in info["task_ids"])
    result = summary(rows, run["calls"])
    result["sites"] = site_ids
    result["missing_sources"] = sorted(set(sources) - covered)
    result["complete"] = run["complete"] and not result["missing_sources"]
    if run["complete"] and result["missing_sources"]:
        run["errors"].append(
            f"Unresolved FX sources: {', '.join(result['missing_sources'])}"
        )
        run["status"] = "partial"
    result["status"] = (
        ("measured" if rows else "no_device_work")
        if result["complete"]
        else "incomplete"
    )
    if not result["complete"] and not rows:
        result["us"] = None
    return result


def compare(runs):
    nodes = runs["eager"]["nodes"] or next(
        (r["nodes"] for r in runs.values() if r["nodes"]), []
    )
    for run in runs.values():
        prepare(run, nodes)
    eager = runs["eager"]
    no_work = {
        src
        for src, site in eager["sites"].items()
        if not site["task_ids"] and eager["complete"]
    }
    groups = []
    for sources in components(nodes, runs):
        results = {b: group_result(r, sources, no_work) for b, r in runs.items()}
        base = results["eager"]
        for b, result in results.items():
            if b == "eager" or not (base["complete"] and result["complete"]):
                continue
            result["delta_us"] = result["us"] - base["us"]
            result["speedup"] = base["us"] / result["us"] if result["us"] > 0 else None
            for key, item in result["pipeline"].items():
                baseline = base["pipeline"][key]["us"]
                if item["us"] is not None and baseline is not None:
                    item["delta_us"] = item["us"] - baseline
        groups.append({"sources": sources, "backends": results})
    return {"nodes": nodes, "runs": runs, "groups": groups}
