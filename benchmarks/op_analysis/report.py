"""Build the same comparison from a fresh run or a saved artifact directory."""

import json
import re
from collections import Counter
from pathlib import Path

from benchmarks.run import write_json

from .correlate import load_profile
from .metrics import UNITS, compare

LABELS = {
    "eager": "Eager",
    "npugraph_ex": "npugraph_ex",
    "triton": "Triton",
    "ascend": "Ascend",
    "pto": "PTO",
}


def analyze(directory):
    report = json.loads((directory / "report.json").read_text())
    if "op_analysis" not in report:
        raise ValueError("This run has no diagnostics. Collect it with --op-analysis.")
    analysis = {"cases": {}}
    for case in report["cases"]:
        runs = {}
        for backend in report["runs"]:
            path = directory / "artifacts" / case / backend / "op_analysis"
            worker_error = report["op_analysis"]["worker_errors"].get(backend)
            replays = report["runs"][backend]["cases"][case].get("replays_per_call")
            runs[backend] = load_profile(
                path, report["profile_calls"], worker_error, replays=replays
            )
        data = analysis["cases"][case] = compare(runs)
        data["totals"] = totals(report, case, runs)
    write_json(directory / "op_analysis.json", analysis)
    (directory / "op_analysis.md").write_text(render(analysis), encoding="utf-8")
    for case, data in analysis["cases"].items():
        for backend, run in data["runs"].items():
            if run.get("sequence", {}).get("matches") is False:
                print(
                    f"{case} / {backend}: regular and diagnostic kernel sequences differ",
                    flush=True,
                )
            if run["status"] != "ok":
                print(
                    f"{case} / {backend} diagnostics {run['status']}: {run['errors'][0]}",
                    flush=True,
                )
    print(f"Operator analysis saved in {directory / 'op_analysis.md'}", flush=True)
    return analysis


def fmt(value, *, delta=False):
    if value is None:
        return "N/A"
    return f"{value:+.3f}" if delta and abs(value) >= 0.0005 else f"{value:z.3f}"


def pipe_table(results, core, units):
    headings = " | ".join(f"{u.upper()} | Δ {u.upper()}" for u in units)
    yield f"| 后端 | {headings} |"
    yield "| --- |" + " ---: |" * (2 * len(units))
    for backend, result in results.items():
        cells = [LABELS[backend]]
        for unit in units:
            item = result["pipeline"][f"{core}_{unit}"]
            if not item["applicable"] and result["complete"]:
                cells.extend(["—", "—"])
            else:
                cells.extend(
                    [
                        fmt(item["us"]),
                        "—"
                        if backend == "eager"
                        else fmt(item.get("delta_us"), delta=True),
                    ]
                )
        yield "| " + " | ".join(cells) + " |"


def kernels(run, result):
    names = Counter(run["tasks"][i]["name"] for i in result["task_ids"])
    return "<br>".join(
        f"`{name}`" + (f" × {n / run['calls']:g}" if n > run["calls"] else "")
        for name, n in names.items()
    ) or ("无设备任务" if result["complete"] else "N/A")


def totals(report, case, runs):
    """Use the published regular result and all diagnostic tasks, including unmatched ones."""
    result = {}
    for backend, run in runs.items():
        regular = report["runs"][backend]["cases"][case].get("kernel") or {}
        coverage = run["coverage"]
        count = regular.get("task_count")
        result[backend] = {
            "regular": {
                "tasks_per_call": count / report["profile_calls"]
                if count is not None
                else None,
                "us": regular.get("sum_per_call_us"),
            },
            "diagnostic": {
                "tasks_per_call": coverage["tasks"] / run["calls"]
                if run.get("timing_valid")
                else None,
                "us": coverage["total_us"] / run["calls"]
                if run.get("timing_valid")
                else None,
            },
        }
    for capture in ("regular", "diagnostic"):
        baseline = result["eager"][capture]["us"]
        for pair in result.values():
            item = pair[capture]
            item["speedup"] = (
                baseline / item["us"] if baseline is not None and item["us"] else None
            )
    return result


def totals_table(case, data):
    lines = [
        "",
        f"## {case}",
        "",
        "**每次 forward 的设备任务与 Kernel 总耗时**",
        "",
        "| 后端 | 常规任务数 | 常规耗时 (µs) | 常规加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    warnings = []
    for b, pair in data["totals"].items():
        cells = [LABELS[b]]
        for item in pair.values():
            count, speed = item["tasks_per_call"], item["speedup"]
            cells.extend(
                [
                    f"{count:g}" if count is not None else "N/A",
                    fmt(item["us"]),
                    f"{speed:.2f}×" if speed is not None else "N/A",
                ]
            )
        seq = data["runs"][b].get("sequence", {})
        match = seq.get("matches")
        status = {True: "一致", False: "**不一致**", None: "未核对"}[match]
        if match is False:
            detail = f"第 {seq['index'] + 1} 条任务起不同"
            if "regular" in seq:
                a, c = seq["regular"], seq["diagnostic"]
                detail += f"，常规为 `{a[0]}` ({a[1]})，诊断为 `{c[0]}` ({c[1]})"
            warnings.append(
                f"- **{LABELS[b]} 的分组仅反映诊断采集，无法解释主报告。** {detail}。"
            )
        elif seq.get("different_blocks"):
            status = "一致，Block 数不同"
        elif seq.get("error"):
            warnings.append(f"- {LABELS[b]} · 无法核对任务序列，{seq['error']}")
        lines.append("| " + " | ".join([*cells, status]) + " |")
    if warnings:
        lines.extend(["", *warnings])
    return lines


def coverage_table(case, data, *, include_artifacts):
    lines = [
        "",
        "**诊断任务归属（全部采集轮次）**",
        "",
        "| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |"
        + (" 诊断产物 |" if include_artifacts else ""),
        "| --- | ---: | ---: | --- |" + (" --- |" if include_artifacts else ""),
    ]
    issues = []
    for b, run in data["runs"].items():
        c = run["coverage"]
        frac = c["time_fraction"]
        percent = f"{frac:.1%}" if frac is not None else "N/A"
        row = f"| {LABELS[b]} | {c['matched']}/{c['tasks']} | {percent} | {run['status']} |"
        if include_artifacts:
            path = f"artifacts/{case}/{b}/op_analysis"
            labels = {
                "trace_view.json": "trace",
                "kernel_details.csv": "CSV",
                "compile_metadata.json": "编译",
            }
            links = " · ".join(f"[{labels[f]}]({path}/{f})" for f in run["artifacts"])
            row += f" {links or '—'} |"
        lines.append(row)
        staging = run["sites"].get("graph_input")
        if staging and staging["task_ids"]:
            issues.append(
                f"- {LABELS[b]} · 图输入拷贝 {staging['us']:.3f} µs/次，计入总耗时，单独统计。"
            )
        if c["unmatched_ids"]:
            issues.append(
                f"- {LABELS[b]} · 未匹配 {len(c['unmatched_ids'])} 条任务，合计 {c['unmatched_us']:.3f} µs（全部采集轮次）"
            )
        for error in run["errors"]:
            log = f" ([日志](workers/{b}.op_analysis.log))" if include_artifacts else ""
            issues.append(f"- {LABELS[b]} · {error.splitlines()[0]}{log}")
    if issues:
        lines.extend(["", *issues])
    return lines


OP_NAMES = {
    "linear": "Linear",
    "sigmoid": "Sigmoid",
    "relu": "ReLU",
    "embedding_bag": "EmbeddingBag",
}


def source_description(node):
    name = OP_NAMES.get(node["target"], node["target"])
    parts = [f"- {name}"]
    if node["modules"]:
        parts.append(f"模块 `{node['modules'][-1]}`")
    parts.append(f"FX 节点 `{node['id']}`")
    # Use the innermost frame saved by Dynamo. Offline replay needs no source tree.
    frames = re.findall(
        r'File "([^"]+)", line (\d+)[^\n]*\n[ \t]+([^\n]+)', node.get("source") or ""
    )
    if frames:
        filename, line, code = frames[-1]
        parts.append(f"`{Path(filename).name}:{line}`")
        if not node["modules"]:
            parts.append(f"`{code.strip()}`")
    return " · ".join(parts)


def group_tables(index, group, nodes, runs):
    results = group["backends"]
    ops = [nodes[s] for s in group["sources"]]
    title = " + ".join(OP_NAMES.get(n["target"], n["target"]) for n in ops)
    lines = [
        "",
        f"### Group {index:02} · {title}",
        "",
        *(source_description(n) for n in ops),
        "",
    ]
    if all(r["complete"] and not r["task_ids"] for r in results.values()):
        lines.append("无设备任务。")
        return lines
    lines.extend(
        [
            "**设备执行情况**",
            "",
            "| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for b, r in results.items():
        speed = r.get("speedup")
        speedup = f"{speed:.2f}×" if speed is not None else "N/A"
        delta = fmt(r.get("delta_us"), delta=True)
        if b == "eager":
            speedup = delta = "—"
        names = kernels(runs[b], r)
        count = f"{r['tasks_per_call']:g}" if r["us"] is not None else "N/A"
        lines.append(
            f"| {LABELS[b]} | {names} | {count} | {fmt(r['us'])} | {delta} | {speedup} |"
        )
    for core, units in UNITS.items():
        if all(
            r["complete"] and not r["pipeline"][f"{core}_{units[0]}"]["applicable"]
            for r in results.values()
        ):
            continue
        label = "Cube" if core == "aic" else "Vector"
        lines.extend(
            [
                "",
                f"**{label} 流水线耗时 (µs)**",
                "",
                *pipe_table(results, core, units),
            ]
        )
    return lines


def render(analysis, *, include_artifacts=True):
    lines = [
        "# 算子组与流水线分析",
        "",
        "[常规性能报告](report.md)"
        + (" · [原始映射和任务明细](op_analysis.json)" if include_artifacts else ""),
        "",
        "常规列来自主报告。诊断列和下方各组来自另一次带标记和流水线计数的采集。任务序列按 kernel 名称和核类型逐条核对，即使一致，两次耗时也会有差异。",
        "",
        "总耗时按每次 forward 累加全部设备任务，包含未匹配任务。加速比 = 同一轮采集的 Eager 耗时 / 后端耗时，Δ = 后端 − Eager。流水线可并发，各单元耗时不能相加推算设备耗时。",
        "",
        "每组列出原始算子、模块或源码位置。FX 节点名用于区分图中的调用实例，可能与源码变量名不同。",
        "",
        "— 表示不适用或基准项，N/A 表示缺少数据。归属不全时仅列已匹配部分，不计算差值和加速比。",
    ]
    for case, data in analysis["cases"].items():
        lines.extend(totals_table(case, data))
        lines.extend(coverage_table(case, data, include_artifacts=include_artifacts))
        nodes = {n["id"]: n for n in data["nodes"]}
        for index, group in enumerate(data["groups"], 1):
            lines.extend(group_tables(index, group, nodes, data["runs"]))
    return "\n".join(lines) + "\n"
