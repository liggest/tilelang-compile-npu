"""Compact per-forward tables from the same diagnostics as op_analysis.md."""

import math
from collections import defaultdict

from .formatting import LABELS, fmt, op_name
from .metrics import UNITS, summary

BACKENDS = {**LABELS, "ascend": "TileLang Ascend", "pto": "TileLang PTO"}


def pipe_columns():
    """Keep the detailed report's units, combining same-name pipes across cores."""
    columns = {}
    for core, units in UNITS.items():
        for unit in units:
            columns.setdefault(unit.upper(), []).append(f"{core}_{unit}")
    columns["SCALAR"] = columns.pop("SCALAR")
    return columns


PIPES = pipe_columns()


def pipe_time(pipeline, keys):
    values = [pipeline[k]["us"] for k in keys if pipeline[k]["applicable"]]
    if not values:
        return "—"
    # A missing counter on either active core invalidates the combined value.
    return "N/A" if None in values else fmt(math.fsum(values))


def fmt_speedup(value):
    return f"{value:.2f}x" if value is not None else "N/A"


def row(backend, name, result, speedup):
    cells = [BACKENDS[backend], name.replace("|", r"\|")]
    cells.extend([fmt(result["us"] if result else None), speedup])
    if result is None:
        cells.extend(["N/A"] * len(PIPES))
    else:
        cells.extend(pipe_time(result["pipeline"], keys) for keys in PIPES.values())
    return "| " + " | ".join(cells) + " |"


def backend_rows(backend, run, result):
    # One call can launch several different kernels. Keep identically
    # named launches at distinct call sites separate, even within one group.
    kernels = defaultdict(list)
    for i in result["task_ids"]:
        task = run["tasks"][i]
        kernels[task["site"], task["name"], task["core"]].append(task)
    # The detailed report omits the baseline ratio for Eager groups.
    speedup = fmt_speedup(result.get("speedup"))
    if backend == "eager" and result["complete"] and result["us"]:
        speedup = fmt_speedup(1)
    for (_, name, _), tasks in kernels.items():
        stats = summary(tasks, run["calls"])
        count = stats["tasks_per_call"]
        suffix = f" × {count:g}" if count != 1 else ""
        yield row(
            backend, f"`{name}`{suffix}", stats, speedup if len(kernels) == 1 else ""
        )
    if len(kernels) > 1:
        label = "单算子汇总" if backend == "eager" else f"{BACKENDS[backend]} 汇总"
        yield row(backend, label, result if result["complete"] else None, speedup)
    elif not kernels:
        if result["complete"]:
            yield row(backend, "无设备任务", result, "—")
        else:
            yield row(backend, "未匹配", None, "N/A")


def group_table(index, group, nodes, runs):
    results = group["backends"]
    if not any(result["task_ids"] for result in results.values()):
        return
    ops = [nodes[s] for s in group["sources"]]
    yield ""
    yield f"### 第 {index:02} 组 · {' + '.join(map(op_name, ops))}"
    yield ""
    headings = " | ".join(f"{name}(μs)" for name in PIPES)
    yield f"| 后端 | 算子 | kernel(μs) | 加速比 | {headings} |"
    yield "| --- | --- | ---: | ---: |" + " ---: |" * len(PIPES)

    for backend in BACKENDS:
        if backend in results and runs[backend]["status"] != "error":
            yield from backend_rows(backend, runs[backend], results[backend])


def case_table(case, data):
    yield ""
    yield f"## {case}"
    yield ""
    yield "| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |"
    yield "| --- | ---: | ---: | ---: |"
    notes = []
    for backend, pair in data["totals"].items():
        label = BACKENDS[backend]
        run = data["runs"][backend]
        total = pair["diagnostic"]
        count = total["tasks_per_call"]
        number = f"{count:g}" if count is not None else "N/A"
        yield f"| {label} | {number} | {fmt(total['us'])} | {fmt_speedup(total['speedup'])} |"
        if run["status"] == "error":
            notes.append(f"{label} 诊断失败，未列入分组。")
        elif run["status"] == "partial":
            notes.append(f"{label} 诊断数据不完整，分组仅列已匹配任务。")
        if run.get("sequence", {}).get("matches") is False:
            notes.append(f"{label} 的诊断与常规任务序列不一致。")
        staging = run["sites"].get("graph_input")
        if staging and staging["task_ids"]:
            notes.append(f"{label} 的图输入拷贝 {fmt(staging['us'])} μs 仅计入总表。")
    if notes:
        yield ""
        yield " ".join(notes)

    nodes = {node["id"]: node for node in data["nodes"]}
    for index, group in enumerate(data["groups"], 1):
        yield from group_table(index, group, nodes, data["runs"])


def render_table(analysis):
    lines = [
        "# 算子分析表格",
        "",
        "[常规性能报告](report.md)",
        "",
        "总表和分组均取诊断采集的每次 forward 均值。算子个数按 kernel 执行次数统计。组号沿用[详细报告](op_analysis.md)，省略无设备任务的组。",
        "",
        "加速比 = 同一测例或组内的 Eager kernel 总耗时 / 该后端 kernel 总耗时。耗时先汇总再取三位小数。",
        "",
        "MTE2、MTE3、SCALAR 分别合计 Cube 和 Vector 的同名流水线耗时。— 表示不适用，N/A 表示数据缺失。",
    ]
    for case, data in analysis["cases"].items():
        lines.extend(case_table(case, data))
    return "\n".join(lines) + "\n"
