import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from benchmarks.op_analysis.correlate import correlate, ns
from benchmarks.op_analysis.metrics import compare, pipeline
from benchmarks.op_analysis.report import analyze, render, totals
from benchmarks.op_analysis.table import pipe_time, render_table
from benchmarks.run import main, render_report


def event(name, ts, *, tid=7, pid=1, dur=1, args=None, **kwargs):
    return dict(
        name=name, ph="X", ts=ts, dur=dur, pid=pid, tid=tid, args=args or {}, **kwargs
    )


def device(task, ts, connection):
    return event(
        "same",
        ts,
        pid=2,
        tid=61,
        args={
            "Task Id": task,
            "Task Type": "AI_VECTOR_CORE",
            "Physic Stream Id": 61,
            "connection_id": connection,
        },
    )


def row(task, ts):
    return dict(task=str(task), device="4", stream="61", start_ns=ns(ts))


def test_direct_launch_and_async_queue_correlate_by_identity_not_order():
    ts = "1797258956822834.934"
    later = "1797258956822834.935"
    assert ns(later) - ns(ts) == 1
    events = [
        event("benchmark.forward", 0, dur=50),
        event("benchmark.site:A", 1, dur=10),
        event("benchmark.site:B", 20, dur=10),
        event(
            "AscendCL@aclrtLaunchKernelWithHostArgs",
            3,
            pid=3,
            args={"connection_id": 2},
        ),
        event("Runtime@LaunchKernelV2", 3, pid=3, args={"connection_id": 3}),
        event("Enqueue@op", 21, cat="enqueue", args={"correlation_id": 19}),
        event(
            "Dequeue@op", 70, tid=9, dur=5, cat="dequeue", args={"correlation_id": 19}
        ),
        event("Node@launch", 72, tid=9, pid=3, args={"connection_id": 4}),
        device(12, ts, 2),
        device(12, later, 4),
        device(13, 203, 2),
        device(14, 205, 5),
    ]
    tasks = [row(12, later), row(12, ts), row(13, 203), row(14, 205)]
    sites = {s: {"sources": [s]} for s in ("A", "B")}
    assert correlate(events, tasks, sites) == 1
    assert [t.get("site") for t in tasks] == ["B", "A", "A", None]
    assert tasks[-1]["unmatched"] == "no linked host marker"


def test_flow_fallback_and_conflicting_links():
    events = [
        event("benchmark.forward", 0, dur=100),
        event("benchmark.site:A", 5, dur=10),
        event("benchmark.site:B", 20, dur=10),
        dict(cat="async_npu", ph="s", pid=1, tid=7, ts=8, id=20),
        dict(cat="async_npu", ph="f", pid=2, tid=61, ts=102, id=20),
        device(7, 102, 3),
    ]
    sites = {s: {"sources": [s]} for s in ("A", "B")}
    tasks = [row(7, 102)]
    correlate(events, tasks, sites)
    assert tasks[0]["site"] == "A"
    events.append(event("Node@launch", 21, args={"connection_id": 3}))
    tasks = [row(7, 102)]
    correlate(events, tasks, sites)
    assert "ambiguous" in tasks[0]["unmatched"]
    tasks = [row(7, 102), row(7, 102)]
    correlate(events, tasks, sites)
    assert all("ambiguous device" in t["unmatched"] for t in tasks)


def test_pipeline_uses_time_columns_and_keeps_missing_distinct_from_zero():
    tasks = [
        {
            "core": "MIX_AIC",
            "pmu": {
                "aic_total_cycles": "100",
                "aiv_total_cycles": "20",
                "aic_mac_time(us)": "0.4",
                "aic_fixpipe_time(us)": "0.3",
                "aic_fixpipe_ratio": "0.9",
                "aic_mte1_time(us)": "0.6",
                "aic_mte2_time(us)": "0.2",
                "aic_scalar_time(us)": "0.5",
                "aiv_vec_time(us)": "0",
                "aiv_mte2_time(us)": "1",
                "aiv_scalar_time(us)": "0.3",
            },
        },
        {
            "core": "AI_VECTOR_CORE",
            "pmu": {"aiv_vec_time(us)": "0", "aiv_mte2_ratio": "0.8"},
        },
    ]
    result = pipeline(tasks, 2)
    assert result["aic_mac"] == {"applicable": 1, "measured": 1, "us": 0.2}
    assert result["aic_fixpipe"] == {"applicable": 1, "measured": 1, "us": 0.15}
    assert "aiv_fixpipe" not in result
    assert result["aic_mte1"] == {"applicable": 1, "measured": 1, "us": 0.3}
    assert "aiv_mte1" not in result
    assert result["aic_scalar"]["us"] == 0.25
    assert pipe_time(result, ("aic_scalar", "aiv_scalar")) == "N/A"
    assert result["aiv_vec"]["us"] == 0
    assert result["aiv_mte2"] == {"applicable": 2, "measured": 1, "us": None}
    assert pipe_time(result, ("aiv_vec",)) == "0.000"
    assert pipe_time(result, ("aic_mte2", "aiv_mte2")) == "N/A"
    assert pipe_time(pipeline(tasks[1:], 1), ("aic_fixpipe",)) == "—"
    tasks[0]["pmu"]["aic_fixpipe_time(us)"] = "0"
    assert pipe_time(pipeline(tasks, 1), ("aic_fixpipe",)) == "0.000"
    del tasks[0]["pmu"]["aic_fixpipe_time(us)"]
    assert pipe_time(pipeline(tasks, 1), ("aic_fixpipe",)) == "N/A"
    tasks[0]["pmu"]["aiv_total_cycles"] = "0"
    cube_only = pipeline(tasks[:1], 1)
    assert cube_only["aiv_vec"]["applicable"] == 0
    assert pipe_time(cube_only, ("aic_scalar", "aiv_scalar")) == "0.500"
    tasks[0]["pmu"]["aic_total_cycles"] = "0"
    assert pipeline(tasks[:1], 1)["aiv_vec"]["us"] is None


def run_data(edges):
    nodes = [
        {"id": s, "target": "relu", "op": "call_function", "inputs": [], "modules": []}
        for s in "abcd"
    ]
    sites = {s: {"sources": list(s)} for s in edges}
    tasks = []
    for forward in range(2):
        for site, timings in edges.items():
            for us in timings:
                tasks.append(
                    dict(
                        id=len(tasks),
                        name="same",
                        core="AI_VECTOR_CORE",
                        site=site,
                        duration_us=us,
                        forward=forward,
                        pmu={
                            "aiv_vec_time(us)": str(us / 2),
                            "aiv_mte2_time(us)": "0",
                            "aiv_mte3_time(us)": "0",
                            "aiv_scalar_time(us)": "0.125",
                        },
                    )
                )
    return dict(nodes=nodes, sites=sites, tasks=tasks, calls=2, errors=[])


def test_transitive_groups_count_split_and_shared_tasks_once():
    runs = {
        "eager": run_data({"a": [2, 1], "b": [3], "c": [2], "d": []}),
        "triton": run_data({"ab": [4], "c": [1]}),
        "pto": run_data({"a": [1], "bc": [3]}),
    }
    data = compare(runs)
    group, view = data["groups"]
    assert group["sources"] == list("abc")
    assert view["backends"]["eager"]["status"] == "no_device_work"
    eager, triton, pto = group["backends"].values()
    assert eager["us"] == 8
    assert triton["us"] == 5
    assert pto["delta_us"] == -4
    assert pto["speedup"] == 2
    assert pto["pipeline"]["aiv_vec"]["delta_us"] == -2
    assert len(eager["task_ids"]) == len(set(eager["task_ids"])) == 8
    assert runs["eager"]["sites"]["a"]["us"] == 3
    assert runs["pto"]["sites"]["bc"]["sources"] == ["b", "c"]


def test_operator_table_uses_kernel_names_and_subtotals_for_multirow_backends():
    runs = {
        "eager": run_data({"a": [2, 1], "b": [3], "c": [], "d": []}),
        "triton": run_data({"a": [1], "ab": [2]}),
        "ascend": run_data({"ab": [1, 2]}),
        "pto": run_data({"ab": [4]}),
    }
    report = {"profile_calls": 2, "runs": {}}
    for backend, run in runs.items():
        run["timing_valid"] = True
        regular = {"task_count": 12, "sum_per_call_us": 99}
        report["runs"][backend] = {"cases": {"test": {"kernel": regular}}}
        for task in run["tasks"]:
            if backend == "eager":
                task["name"] = {"a": "aclnnMm_MatMul", "b": "aclnnRelu_Relu"}[
                    task["site"]
                ]
            elif backend == "ascend":
                task["name"] = "tl_first" if task["duration_us"] == 1 else "tl_second"
            if task["site"] == "a" or backend == "pto":
                task["core"] = "MIX_AIC" if backend == "pto" else "AI_CORE"
                task["pmu"].update(
                    {
                        "aic_mac_time(us)": "0.5",
                        "aic_fixpipe_time(us)": "0.125",
                        "aic_mte1_time(us)": "0.08",
                        "aic_mte2_time(us)": "0.1",
                        "aic_mte3_time(us)": "0.2",
                        "aic_scalar_time(us)": "0.25",
                    }
                )
            task["pmu"]["aiv_mte2_time(us)"] = "0.3"
            task["pmu"]["aiv_mte3_time(us)"] = "0.4"
    data = compare(runs)
    data["totals"] = totals(report, "test", runs)
    detailed = render({"cases": {"test": data}}, include_artifacts=False)
    assert "| MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 |" in detailed
    assert detailed.count("| SCALAR | Δ SCALAR |") == 2
    assert "| Triton | 0.500 | -0.500 | 0.125 | -0.125 | 0.080 | -0.080 |" in detailed
    table = render_table({"cases": {"test": data}})
    assert "| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |" in table
    assert (
        "| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |"
        in table
    )
    assert "| Eager | 3 | 6.000 | 1.00x |" in table and "99.000" not in table
    assert "| Triton | 2 | 3.000 | 2.00x |" in table
    assert table.count("### ") == 1
    assert table.splitlines()[-10:] == [
        "| Eager | `aclnnMm_MatMul` × 2 | 3.000 |  | 1.000 | 0.250 | 0.160 | 0.200 | 0.400 | — | 0.500 |",
        "| Eager | `aclnnRelu_Relu` | 3.000 |  | — | — | — | 0.300 | 0.400 | 1.500 | 0.125 |",
        "| Eager | 单算子汇总 | 6.000 | 1.00x | 1.000 | 0.250 | 0.160 | 0.500 | 0.800 | 1.500 | 0.625 |",
        "| Triton | `same` | 1.000 |  | 0.500 | 0.125 | 0.080 | 0.100 | 0.200 | — | 0.250 |",
        "| Triton | `same` | 2.000 |  | — | — | — | 0.300 | 0.400 | 1.000 | 0.125 |",
        "| Triton | Triton 汇总 | 3.000 | 2.00x | 0.500 | 0.125 | 0.080 | 0.400 | 0.600 | 1.000 | 0.375 |",
        "| TileLang Ascend | `tl_first` | 1.000 |  | — | — | — | 0.300 | 0.400 | 0.500 | 0.125 |",
        "| TileLang Ascend | `tl_second` | 2.000 |  | — | — | — | 0.300 | 0.400 | 1.000 | 0.125 |",
        "| TileLang Ascend | TileLang Ascend 汇总 | 3.000 | 2.00x | — | — | — | 0.600 | 0.800 | 1.500 | 0.250 |",
        "| TileLang PTO | `same` | 4.000 | 1.50x | 0.500 | 0.125 | 0.080 | 0.400 | 0.600 | 2.000 | 0.375 |",
    ]


def test_partial_mapping_conserves_time_and_does_not_invent_speedups():
    runs = {
        "eager": run_data({"a": [1], "b": [2], "c": [3], "d": []}),
        "pto": run_data({"ab": [2], "c": [1]}),
    }
    runs["pto"]["tasks"][0]["unmatched"] = "no linked host marker"
    data = compare(runs)
    coverage = runs["pto"]["coverage"]
    assert coverage["matched"] == 3
    assert coverage["time_fraction"] == pytest.approx(4 / 6)
    grouped = sum(g["backends"]["pto"]["us"] or 0 for g in data["groups"])
    assert grouped * 2 + coverage["unmatched_us"] == coverage["total_us"]
    assert "speedup" not in data["groups"][0]["backends"]["pto"]


def save_run(root):
    case = "suite/case"
    report = {
        "cases": [case],
        "profile_calls": 1,
        "runs": {
            backend: {
                "cases": {case: {"kernel": {"task_count": 1, "sum_per_call_us": us}}}
            }
            for backend, us in (("eager", 6), ("pto", 2))
        },
        "op_analysis": {"worker_errors": {}},
    }
    (root / "report.json").write_text(json.dumps(report))
    for backend, duration in (("eager", 6), ("pto", 2)):
        path = root / "artifacts" / case / backend / "op_analysis"
        path.mkdir(parents=True)
        (path / "compile_metadata.json").write_text(
            json.dumps(
                {
                    "calls": 1,
                    "backend": backend,
                    "sites": {"x": {"sources": ["x"]}},
                    "nodes": [
                        {
                            "id": "x",
                            "target": "relu",
                            "op": "call_method",
                            "modules": [],
                            "inputs": [],
                        }
                    ],
                }
            )
        )
        csv = (
            "Task ID,Stream ID,Device_id,Name,Accelerator Core,Start Time(us),Duration(us),"
            "aiv_vec_time(us),aiv_mte2_time(us),aiv_mte3_time(us),aiv_scalar_time(us)\n"
            f"8,61,4,same,AI_VECTOR_CORE,110,{duration},0.2,0.5,0.1,0.4\n"
        )
        (path / "kernel_details.csv").write_text(csv)
        (path.parent / "kernel_details.csv").write_text(csv)
        (path / "trace_view.json").write_text(
            json.dumps(
                {
                    "traceEvents": [
                        event("benchmark.forward", 0, dur=30),
                        event("benchmark.site:x", 5, dur=10),
                        event("AscendCL@launch", 6, args={"connection_id": 1}),
                        device(8, 110, 1),
                    ]
                }
            )
        )
    return path


def test_graph_analysis_links_recording_to_replays_and_separates_input_copy(tmp_path):
    path = save_run(tmp_path)
    meta = path / "compile_metadata.json"
    metadata = json.loads(meta.read_text())
    metadata["aclgraph"] = True
    metadata["sites"]["graph_input"] = {"kind": "graph_input", "sources": []}
    meta.write_text(json.dumps(metadata))
    trace = [
        event("benchmark.capture", 0, dur=50),
        event("benchmark.site:x", 5, dur=10),
        event("AscendCL@launch", 6, args={"connection_id": 1}),
        device(8, 25, 1),
        event("benchmark.boundary", 70, args={"Task Id": 20}),
        event("benchmark.boundary", 120, args={"Task Id": 21}),
        event("benchmark.forward", 80, dur=50),
        event("benchmark.site:graph_input", 81, dur=8),
        event("Runtime@LaunchKernelV2", 85, args={"connection_id": 2}),
        device(9, 90, 2),
        event("MODEL_EXECUTE", 95, args={"Model Id": 17}),
        device(8, 110, 1),
    ]
    trace[-1]["args"]["Model Id"] = 17
    (path / "trace_view.json").write_text(json.dumps(trace))
    csv = path / "kernel_details.csv"
    header, row = csv.read_text().splitlines(keepends=True)
    copy = row.replace("8,61,4,same", "9,61,4,copy").replace(",110,2,", ",90,1,")
    csv.write_text(header + row.replace(",110,2,", ",25,99,") + copy + row)
    (path.parent / "kernel_details.csv").write_text(header + copy + row)
    result = analyze(tmp_path)["cases"]["suite/case"]
    run = result["runs"]["pto"]
    assert run["status"] == "ok"
    assert run["coverage"]["total_us"] == 3
    assert run["sites"]["graph_input"]["us"] == 1
    assert run["sequence"]["matches"]
    assert result["groups"][0]["backends"]["pto"]["us"] == 2
    assert "graph_capture" in run["tasks"][1]["evidence"]
    assert "图输入拷贝" in (tmp_path / "op_analysis.md").read_text()
    table = (tmp_path / "op_table.md").read_text()
    assert "图输入拷贝 1.000 μs 仅计入总表" in table
    assert "| TileLang PTO | 2 | 3.000 | 2.00x |" in table
    assert "| TileLang PTO | `same` | 2.000 | 3.00x |" in table

    trace[-1]["args"]["connection_id"] = 404
    (path / "trace_view.json").write_text(json.dumps(trace))
    result = analyze(tmp_path)["cases"]["suite/case"]
    assert result["runs"]["pto"]["status"] == "partial"
    assert "speedup" not in result["groups"][0]["backends"]["pto"]


def test_offline_cli_no_torch_or_npu_and_deterministic_replay(tmp_path):
    save_run(tmp_path)
    before = (tmp_path / "report.json").read_bytes()
    subprocess.run(
        [sys.executable, "-S", "-m", "benchmarks.op_analysis", str(tmp_path)],
        check=True,
    )
    rendered = (tmp_path / "op_analysis.md").read_text()
    assert "加速比" in rendered and "| 2.000 | -4.000 | 3.00× |" in rendered
    saved = (tmp_path / "op_analysis.json").read_bytes()
    table = (tmp_path / "op_table.md").read_text()
    assert "[常规性能报告](report.md)" in table
    assert "[详细报告](op_analysis.md)" in table
    assert "单算子汇总" not in table
    assert "| Eager | `same` | 6.000 | 1.00x |" in table
    assert render_table(json.loads(saved)) == table
    analyze(tmp_path)
    assert (tmp_path / "op_table.md").read_text() == table
    assert (tmp_path / "op_analysis.json").read_bytes() == saved
    assert (tmp_path / "report.json").read_bytes() == before


def test_static_operator_report_keeps_timings_without_artifact_links(tmp_path):
    save_run(tmp_path)
    analysis = analyze(tmp_path)
    full = render(analysis)
    static = render(analysis, include_artifacts=False)
    assert "(artifacts/" in full and "(op_analysis.json)" in full
    assert "(artifacts/" not in static and "(op_analysis.json)" not in static
    assert "(report.md)" in static
    assert "| 2.000 | -4.000 | 3.00× |" in static
    assert "| PTO | 1/1 | 100.0% | ok |" in static


def test_compiled_sequence_mismatch_keeps_diagnostic_timings_separate(tmp_path):
    path = save_run(tmp_path)
    regular = path.parent / "kernel_details.csv"
    header, row = regular.read_text().splitlines()
    old = row.replace("same", "old").replace(",110,2,", ",110,4,")
    regular.write_text(f"{header}\n{old}\n{old}\n")
    report = json.loads((tmp_path / "report.json").read_text())
    report["runs"]["pto"]["cases"]["suite/case"]["kernel"].update(
        task_count=2, sum_per_call_us=8
    )
    (tmp_path / "report.json").write_text(json.dumps(report))
    case = analyze(tmp_path)["cases"]["suite/case"]
    seq = case["runs"]["pto"]["sequence"]
    assert seq["matches"] is False and seq["index"] == 0
    assert case["totals"]["pto"]["regular"]["speedup"] == 0.75
    assert case["totals"]["pto"]["diagnostic"]["speedup"] == 3
    assert case["groups"][0]["backends"]["pto"]["speedup"] == 3
    rendered = (tmp_path / "op_analysis.md").read_text()
    assert "| PTO | 2 | 8.000 | 0.75× | 1 | 2.000 | 3.00× | **不一致**" in rendered
    assert "无法解释主报告" in rendered and "`old`" in rendered
    table = (tmp_path / "op_table.md").read_text()
    assert "| TileLang PTO | 1 | 2.000 |" in table
    assert "诊断与常规任务序列不一致" in table
    regular.write_text(f"{header}\n{row}\n{row}\n")
    case = analyze(tmp_path)["cases"]["suite/case"]
    assert case["runs"]["pto"]["sequence"] == {"matches": False, "index": 1}


def test_matching_names_still_report_different_block_counts(tmp_path):
    path = save_run(tmp_path)
    for directory, blocks in ((path, 8), (path.parent, 16)):
        csv = directory / "kernel_details.csv"
        header, row = csv.read_text().splitlines()
        csv.write_text(f"{header},Block Num\n{row},{blocks}\n")
    case = analyze(tmp_path)["cases"]["suite/case"]
    assert case["runs"]["pto"]["sequence"] == {"matches": True, "different_blocks": 1}
    assert "Block 数不同" in (tmp_path / "op_analysis.md").read_text()


def test_group_explains_fx_name_and_uses_saved_innermost_frame(tmp_path):
    path = save_run(tmp_path)
    for backend in ("eager", "pto"):
        meta = path.parents[1] / backend / "op_analysis" / "compile_metadata.json"
        data = json.loads(meta.read_text())
        data["nodes"][0]["source"] = (
            '  File "/ref/outer.py", line 1, in forward\n    y = self.foo()\n'
            '  File "/ref/model.py", line 87, in foo\n    x = t.relu()\n'
        )
        meta.write_text(json.dumps(data))
    analyze(tmp_path)
    markdown = (tmp_path / "op_analysis.md").read_text()
    assert "ReLU · FX 节点 `x` · `model.py:87` · `x = t.relu()`" in markdown
    assert "outer.py" not in markdown


def test_offline_partial_export_retains_available_measurements(tmp_path):
    path = save_run(tmp_path)
    csv = path / "kernel_details.csv"
    csv.write_text(csv.read_text().replace("aiv_vec_time(us)", "aiv_vec_ratio"))
    data = analyze(tmp_path)["cases"]["suite/case"]
    result = data["groups"][0]["backends"]["pto"]
    assert result["speedup"] == 3
    assert result["pipeline"]["aiv_vec"]["us"] is None
    assert result["pipeline"]["aiv_mte2"]["us"] == 0.5
    assert data["runs"]["pto"]["status"] == "partial"
    assert "0/1 applicable" in (tmp_path / "op_analysis.md").read_text()
    assert (
        "| 2.000 | 3.00x | — | — | — | 0.500 | 0.100 | N/A | 0.400 |"
        in (tmp_path / "op_table.md").read_text()
    )
    (path / "trace_view.json").unlink()
    data = analyze(tmp_path)["cases"]["suite/case"]
    assert data["runs"]["pto"]["coverage"]["unmatched_us"] == 2
    assert data["totals"]["pto"]["diagnostic"]["speedup"] is None
    assert data["runs"]["eager"]["coverage"]["matched"] == 1
    assert "speedup" not in data["groups"][0]["backends"]["pto"]
    csv.unlink()
    (path / "compile_metadata.json").write_text(
        json.dumps({"backend": "pto", "calls": 1, "errors": ["compiler failed"]})
    )
    assert (
        analyze(tmp_path)["cases"]["suite/case"]["runs"]["pto"]["errors"][0]
        == "compiler failed"
    )
    table = (tmp_path / "op_table.md").read_text()
    assert "| TileLang PTO | N/A | N/A | N/A |" in table
    assert "TileLang PTO 诊断失败" in table


def test_both_workers_bypass_persisted_graphs(tmp_path, monkeypatch):
    import torch
    from torch._inductor import config

    from benchmarks import measure
    from benchmarks.op_analysis import capture

    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda _: None)
    monkeypatch.setattr(torch.npu, "set_device", lambda _: None)
    monkeypatch.setattr(torch.npu, "get_device_name", lambda: "Test")
    observed = []

    def record_config(*args):
        observed.append(
            (
                config.fx_graph_cache,
                config.fx_graph_remote_cache,
                config.emulate_precision_casts,
            )
        )
        return {"status": "ok"}

    monkeypatch.setattr(measure, "measure_case", record_config)
    monkeypatch.setattr(capture, "capture_case", record_config)
    args = SimpleNamespace(
        device=0, worker="pto", output_dir=tmp_path, profile_calls=1, trace=False
    )
    cases = {
        "suite/strict": SimpleNamespace(
            compile_options={"emulate_precision_casts": True}
        ),
        "suite/case": SimpleNamespace(compile_options={}),
    }
    with config.patch(
        fx_graph_cache=True, fx_graph_remote_cache=True, emulate_precision_casts=False
    ):
        measure.measure_backend(args, cases, lambda report: None)
        capture.capture_backend(args, cases)
        assert config.fx_graph_cache and config.fx_graph_remote_cache
        assert not config.emulate_precision_casts
    # The worker-wide settings still apply, but case options are confined
    # to the compiler and do not change the eager reference or profiling.
    assert observed == [(False, False, False)] * 4
    metadata = tmp_path / "artifacts/suite/case/pto/op_analysis/compile_metadata.json"
    assert json.loads(metadata.read_text()) == {
        "case": "suite/case",
        "backend": "pto",
        "calls": 1,
    }


def test_npugraph_ex_uses_same_pass_for_measurement_and_diagnostics(monkeypatch):
    import torch

    from benchmarks.measure import compile_model
    from benchmarks.op_analysis.provenance import diagnostic_model

    def compile_stub(model, *, backend, **kwargs):
        return kwargs["options"] if isinstance(backend, str) else backend

    def lookup(backend):
        assert backend == "npugraph_ex"
        return lambda gm, inputs, *, options: options

    monkeypatch.setattr(torch, "compile", compile_stub)
    monkeypatch.setattr(torch._dynamo, "lookup_backend", lookup)
    case_options = {"emulate_precision_casts": True}
    with torch.inference_mode():
        regular = compile_model(torch.relu, "npugraph_ex", case_options, aclgraph=True)
        capture = diagnostic_model(
            torch.relu, "npugraph_ex", {"aclgraph": True}, case_options
        )
    assert set(regular) == {"post_grad_custom_post_pass"}
    assert capture(SimpleNamespace(graph=torch.fx.Graph()), []) == regular


@pytest.mark.parametrize("backend", ["eager", "triton", "ascend", "pto"])
@pytest.mark.parametrize("aclgraph", [False, True])
def test_case_options_reach_both_inductor_compilers(monkeypatch, backend, aclgraph):
    import torch

    from benchmarks.measure import compile_model
    from benchmarks.op_analysis.provenance import diagnostic_model

    def record_compile(model, *, backend, **kwargs):
        if isinstance(backend, str):
            regular.append(kwargs)
        else:
            # Diagnostic compilation calls Inductor from its capture backend.
            assert "options" not in kwargs

    regular = []
    diagnostic = []
    monkeypatch.setattr(torch, "compile", record_compile)
    monkeypatch.setattr(
        torch,
        "_TorchCompileInductorWrapper",
        lambda mode, options, dynamic: diagnostic.append(options),
    )
    strict = {"emulate_precision_casts": True}
    for options in (strict, {}):
        compile_model(torch.relu, backend, options, aclgraph=aclgraph)
        diagnostic_model(torch.relu, backend, {"aclgraph": aclgraph}, options)

    assert strict == {"emulate_precision_casts": True}
    assert len(regular) == 2
    if backend == "eager":
        assert not diagnostic
        assert all("options" not in call for call in regular)
    else:
        assert [call["options"] for call in regular] == diagnostic
        graph_option = (
            "triton.cudagraphs" if backend == "triton" else "tilelang_npugraph_ex"
        )
        assert diagnostic[0].get(graph_option, False) is aclgraph
        assert diagnostic[0] == {**diagnostic[1], **strict}
        assert "emulate_precision_casts" not in diagnostic[1]
        if backend != "triton":
            assert diagnostic[0]["tilelang_options"]["target"] == backend


@pytest.mark.parametrize("flag", ["--op-analysis", "--op-table"])
def test_regular_results_are_saved_before_diagnostics_even_on_worker_crash(
    tmp_path, monkeypatch, flag
):
    monkeypatch.setattr("benchmarks.run.shutil.which", lambda _: "/bin/msprof")
    monkeypatch.setattr("benchmarks.run.BACKENDS", {"eager": "Eager"})

    def worker(command, **kwargs):
        if "--op-analysis" in command:
            assert (tmp_path / "report.md").exists()
            return SimpleNamespace(returncode=-9)
        (tmp_path / "workers/eager.json").write_text(
            json.dumps(
                {
                    "cases": {
                        "pointwise/add_relu_n1024": {
                            "status": "ok",
                            "end_to_end_us": {"median": 6},
                            "kernel": {"sum_per_call_us": 3},
                        }
                    }
                }
            )
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("benchmarks.run.subprocess.run", worker)
    assert (
        main(
            [
                "--suite",
                "pointwise",
                "--case",
                "add_relu_n1024",
                "--output-dir",
                str(tmp_path),
                flag,
            ]
        )
        == 0
    )
    assert "3.000" in (tmp_path / "report.md").read_text()
    assert "op_analysis.md" in (tmp_path / "report.md").read_text()
    assert "(op_table.md)" in (tmp_path / "report.md").read_text()
    assert "| Eager | N/A | N/A |" in (tmp_path / "op_table.md").read_text()
    assert "exited with code -9" in (tmp_path / "op_analysis.md").read_text()
    report = json.loads((tmp_path / "report.json").read_text())
    static = render_report(report, include_artifacts=False)
    assert "(op_analysis.md)" in static and "(report.json)" not in static


def test_eager_sequence_and_graph_mismatches_block_comparison(tmp_path):
    path = save_run(tmp_path)
    regular = path.parents[1] / "eager" / "kernel_details.csv"
    regular.write_text(regular.read_text().replace("same", "different"))
    case = analyze(tmp_path)["cases"]["suite/case"]
    assert "sequences differ" in case["runs"]["eager"]["errors"][0]
    assert "speedup" not in case["groups"][0]["backends"]["pto"]
    assert (
        "| TileLang PTO | `same` | 2.000 | N/A |"
        in (tmp_path / "op_table.md").read_text()
    )
    meta = path / "compile_metadata.json"
    data = json.loads(meta.read_text())
    data["nodes"][0]["modules"] = ["other.layer"]
    meta.write_text(json.dumps(data))
    case = analyze(tmp_path)["cases"]["suite/case"]
    assert case["runs"]["pto"]["coverage"]["matched"] == 0


def test_wrapper_provenance_excludes_materialized_inputs_and_recovers_gather():
    import torch
    from torch.fx.traceback import NodeSource

    from benchmarks.op_analysis.provenance import call_metadata, graph_nodes
    from tilelang_compile_npu.lowering.indexing import GatherConcatBuffer

    original = torch.fx.Graph()
    x = original.placeholder("x")
    upstream = original.call_function(torch.relu, (x,))
    linear = original.call_function(torch.nn.functional.linear, (upstream, x))
    index = original.call_function(torch.ops.aten.index.Tensor, (x, [x]))
    cat = original.call_function(torch.cat, ([linear, index],))
    original.output(cat)
    nodes = list(graph_nodes(SimpleNamespace(graph=original)))
    lowered = torch.fx.Graph()
    inp = lowered.placeholder("inp")
    mm = lowered.call_function(torch.mm, (inp, inp))
    mm.meta["from_node"] = [NodeSource(linear)]
    gather = lowered.call_function(torch.ops.aten.index.Tensor, (inp, [inp]))
    gather.meta["from_node"] = [NodeSource(index)]
    concat = lowered.call_function(torch.ops.aten.cat.default, ([mm, gather],))
    concat.meta["from_node"] = [NodeSource(cat)]
    template = SimpleNamespace(get_origin_node=lambda: mm, origins=[mm, upstream])
    info = call_metadata([SimpleNamespace(node=template)], nodes)
    assert info["sources"] == [linear.name]
    fused = object.__new__(GatherConcatBuffer)
    fused.origin_node = concat
    info = call_metadata([SimpleNamespace(node=fused)], nodes)
    assert info["sources"] == [index.name, cat.name]
    assert not info["unknown_origins"]
    gather.meta.clear()
    info = call_metadata([SimpleNamespace(node=fused)], nodes)
    assert info["unknown_origins"] == [gather.name]


def test_rmsnorm_rope_provenance_includes_both_operations():
    import torch
    from torch.fx.traceback import NodeSource

    from benchmarks.op_analysis.provenance import call_metadata, graph_nodes
    from tilelang_compile_npu.lowering.rmsnorm_rope import RMSNormRopeBuffer

    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    projection = graph.call_function(torch.mm, (x, x))
    norm = graph.call_function(torch.mul, (projection, x))
    rope = graph.call_function(torch.ops.npu.npu_rotary_mul.default, (norm, x, x))
    for node in (projection, norm, rope):
        node.meta["from_node"] = [NodeSource(node)]
    fused = object.__new__(RMSNormRopeBuffer)
    fused.origin_node = rope
    fused.fused_nodes = (norm, rope)
    nodes = list(graph_nodes(SimpleNamespace(graph=graph)))
    info = call_metadata([SimpleNamespace(node=fused)], nodes)
    assert info["sources"] == [norm.name, rope.name]
    assert not info["unknown_origins"]


def test_grouped_embedding_bag_provenance_only_includes_live_tables():
    import torch
    from torch._inductor.virtualized import V
    from torch.fx.traceback import NodeSource

    from benchmarks.op_analysis.provenance import call_metadata, graph_nodes
    from tilelang_compile_npu.lowering.embedding_bag import EmbeddingBagBuffer

    graph = torch.fx.Graph()
    tables = []
    for i in range(3):
        node = graph.call_function(torch.nn.functional.embedding_bag)
        node.meta["from_node"] = [NodeSource(node)]
        table = object.__new__(EmbeddingBagBuffer)
        table.name = f"buf{i}"
        table.origin_node = node
        tables.append(table)
    tables[0].siblings = tables[1:]
    nodes = list(graph_nodes(SimpleNamespace(graph=graph)))
    with V.set_graph_handler(SimpleNamespace(removed_buffers={"buf0"})):
        info = call_metadata([SimpleNamespace(node=tables[0])], nodes)
    assert info["sources"] == ["embedding_bag_1", "embedding_bag_2"]
    assert not info["unknown_origins"]


@pytest.mark.parametrize("filename", ["op_analysis.json", "op_table.md"])
def test_ordinary_runs_cannot_be_analyzed_or_overwritten(
    tmp_path, monkeypatch, filename
):
    (tmp_path / "report.json").write_text("{}")
    with pytest.raises(ValueError, match="--op-analysis"):
        analyze(tmp_path)
    output = tmp_path / "custom"
    output.mkdir()
    (output / filename).write_text("previous")
    monkeypatch.setattr("benchmarks.run.shutil.which", lambda _: "/bin/msprof")
    with pytest.raises(SystemExit, match="2"):
        main(
            [
                "--suite",
                "pointwise",
                "--case",
                "add_relu_n1024",
                "--op-analysis",
                "--output-dir",
                str(output),
            ]
        )
    assert (output / filename).read_text() == "previous"
