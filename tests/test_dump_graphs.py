import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import dump_graphs


def trace_event(name, payload, *, frame=0, artifact=False):
    event = {"artifact": {"name": name}} if artifact else {name: {}}
    event.update(frame_id=frame, frame_compile_id=0, attempt=0)
    header = f"V1209 11:17:54.488281 123 torch/compiler.py:1] {json.dumps(event)}\n"
    return header + "".join(f"\t{line}\n" for line in payload.split("\n"))


@pytest.mark.parametrize("layout", ["single", "multiple", "ambiguous"])
def test_report_keeps_frames_and_matches_scheduler_ir_by_wrapper(tmp_path, layout):
    debug = tmp_path / "raw" / "torch_compile_debug"
    trace_dir = debug / "tlparse"
    trace_dir.mkdir(parents=True)
    dynamo = (
        "class GraphModule(torch.nn.Module):\n"
        "    def forward(self, x):\n"
        "        y = x.square(); x = None\n"
        "        return (y,)\n"
    )
    after = dynamo.replace("class GraphModule", "class <lambda>").replace(
        "y = x.square()", "y: 'f32[4]' = torch.ops.aten.pow.Tensor_Scalar(x, 2)"
    )
    wrapper = "# AOT ID: ['0_inference']\n"
    other = "# AOT ID: ['1_inference']\n"
    backward = "# AOT ID: ['0_backward']\n"
    trace = (
        trace_event("dynamo_output_graph", dynamo)
        + trace_event("aot_inference_graph", after)
        + trace_event("before_post_grad_graph", after, artifact=True)
        + trace_event("inductor_post_grad_graph", after, artifact=True)
        + trace_event("inductor_output_code", wrapper)
        + trace_event("dynamo_output_graph", dynamo, frame=1)
        + trace_event("inductor_output_code", other, frame=1)
    )
    if layout == "ambiguous":
        trace += trace_event("inductor_output_code", wrapper, frame=1)
    elif layout == "multiple":
        trace += trace_event("inductor_output_code", backward)
    (trace_dir / "dedicated_log_torch_trace_sample.log").write_text(trace)
    wrappers = {"graph-first": wrapper, "graph-other": other}
    if layout == "multiple":
        wrappers["graph-second"] = backward
    for name, code in wrappers.items():
        module = debug.parent / "codegen" / name
        module.mkdir(parents=True)
        (module / "wrapper.py").write_text(code)
        (module / "tilelang_0.py").write_text(name)
    native = debug / "run_pid_123" / "torchinductor" / "model__0_inference_0.0"
    native.mkdir(parents=True)
    (native / "output_code.py").write_text(wrapper)
    (native / "ir_pre_fusion.txt").write_text("op0: SchedulerNode(ComputedBuffer)\n")
    (native / "ir_post_fusion.txt").write_text("op0: FusedSchedulerNode\n")

    output = tmp_path / "readable"
    with dump_graphs.report_folder(output) as report:
        dump_graphs.write_report(debug, report)
    index = output / "index.md"
    first = index.parent / "graph-01"
    second = index.parent / "graph-02"
    assert (first / "dynamo.py").read_text() == dynamo
    assert (first / "aot_inference.py").read_text() == after
    assert (first / "inductor_before_post_grad.py").read_text() == after
    operators = (first / "operators.md").read_text()
    assert "x.square()" in operators
    assert "torch.ops.aten.pow.Tensor_Scalar(x, 2)" in operators
    assert "x = None" not in operators
    assert (second / "dynamo.py").is_file()
    ir_parent = index.parent if layout == "ambiguous" else first
    ir = ir_parent / "scheduler-01" / "ir_post_fusion.txt"
    assert ir.read_text() == "op0: FusedSchedulerNode\n"
    assert ir.relative_to(index.parent).as_posix() in index.read_text()
    assert (second / "codegen" / "wrapper.py").read_text() == other
    if layout == "ambiguous":
        first_codegen = output / "codegen" / "graph-first"
        assert not (first / "codegen").exists()
    elif layout == "multiple":
        first_codegen = first / "codegen" / "wrapper-01"
        assert (first / "codegen" / "wrapper-02" / "wrapper.py").read_text() == backward
        assert (
            first / "codegen" / "wrapper-02" / "tilelang_0.py"
        ).read_text() == "graph-second"
    else:
        first_codegen = first / "codegen"
    assert (first_codegen / "wrapper.py").read_text() == wrapper
    assert (first_codegen / "tilelang_0.py").read_text() == "graph-first"
    assert (first_codegen / "wrapper.py").relative_to(
        output
    ).as_posix() in index.read_text()
    assert not list(output.glob("graphs-*"))
    (output / "notes.txt").write_text("keep this file")
    stale = output / "graph-stale"
    stale.mkdir()
    with dump_graphs.report_folder(output) as report:
        dump_graphs.write_report(debug, report)
    assert (output / "notes.txt").read_text() == "keep this file"
    assert not stale.exists()
    assert (first / "dynamo.py").read_text() == dynamo


@pytest.mark.parametrize("explicit_codegen", [None, "custom-codegen", ""])
def test_model_command_collects_default_codegen_and_honors_explicit_path(
    tmp_path, monkeypatch, explicit_codegen
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["dump_graphs.py", "--output-dir", "out", "--", "model"]
    )
    if explicit_codegen is None:
        monkeypatch.delenv("TLCN_DUMP_DIR", raising=False)
    else:
        monkeypatch.setenv("TLCN_DUMP_DIR", explicit_codegen)

    def run(command, *, env, check):
        assert command == ["model"]
        assert check is False
        raw = Path(env["TORCH_COMPILE_DEBUG_DIR"])
        expected = (
            str(raw / "codegen") if explicit_codegen is None else explicit_codegen
        )
        assert env["TLCN_DUMP_DIR"] == expected
        trace_dir = Path(env["TORCH_TRACE"])
        trace_dir.mkdir(parents=True)
        wrapper = "# wrapper emitted by Inductor\n"
        (trace_dir / "dedicated_log_torch_trace_sample.log").write_text(
            trace_event("dynamo_output_graph", "class GraphModule:\n    pass\n")
            + trace_event("inductor_output_code", wrapper)
        )
        if explicit_codegen is None:
            module = Path(expected) / "graph-collected"
            module.mkdir(parents=True)
            (module / "wrapper.py").write_text(wrapper)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(dump_graphs.subprocess, "run", run)
    assert dump_graphs.main() == 0
    assert (tmp_path / "out" / "index.md").is_file()
    assert (tmp_path / "out" / "graph-01" / "dynamo.py").is_file()
    assert (tmp_path / "out" / "graph-01" / "codegen" / "wrapper.py").is_file() == (
        explicit_codegen is None
    )
