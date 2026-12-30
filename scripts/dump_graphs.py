"""Extract readable TorchDynamo and Inductor reports from a compile-debug run."""

import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

GRAPH_FILES = {
    "dynamo_output_graph": "dynamo.py",
    "aot_inference_graph": "aot_inference.py",
    "aot_forward_graph": "aot_forward.py",
    "aot_backward_graph": "aot_backward.py",
    "before_post_grad_graph": "inductor_before_post_grad.py",
    "inductor_post_grad_graph": "inductor_post_grad.py",
}
OUTPUT_CODE = "inductor_output_code"


def trace_graphs(path):
    """Read selected JSON headers and their tab-prefixed multiline payloads."""
    selected = None
    lines = []
    with path.open(encoding="utf-8") as trace:
        for line in trace:
            if line.startswith("\t"):
                if selected is not None:
                    lines.append(line[1:])
                continue
            if selected is not None and lines:
                yield (*selected, "".join(lines).removesuffix("\n"))
            selected = None
            lines.clear()
            header = line.partition("] ")[2]
            if not header.startswith("{"):
                continue
            try:
                event = json.loads(header)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid Torch trace header in {path}") from error
            stage = next(iter(event), "")
            if stage == "artifact":
                stage = event["artifact"].get("name")
            if stage in GRAPH_FILES or stage == OUTPUT_CODE:
                frame = tuple(
                    event.get(key)
                    for key in (
                        "compiled_autograd_id",
                        "frame_id",
                        "frame_compile_id",
                        "attempt",
                    )
                )
                selected = (frame, stage)
    if selected is not None and lines:
        yield (*selected, "".join(lines).removesuffix("\n"))


def operator_list(source):
    # print_readable() can emit a display name that is illegal as a Python class.
    try:
        graph = ast.parse(source.replace("class <lambda>(", "class GraphModule("))
    except SyntaxError:
        return "Open the full FX file for this graph's operators."

    result = []
    for node in ast.walk(graph):
        if not isinstance(node, ast.ClassDef):
            continue
        for method in node.body:
            if not isinstance(method, ast.FunctionDef) or method.name != "forward":
                continue
            result.append(f"{node.name}.forward({ast.unparse(method.args)})")
            for statement in method.body:
                match statement:
                    case ast.Assign(value=ast.Constant(value=None)) if (
                        statement.col_offset > method.body[0].col_offset
                    ):
                        continue  # FX appends these assignments to release dead values.
                    case ast.AnnAssign(target=target, value=value) if value is not None:
                        result.append(f"  {ast.unparse(target)} = {ast.unparse(value)}")
                    case _:
                        result.append(f"  {ast.unparse(statement)}")
            result.append("")
    return "\n".join(result).rstrip()


def wrapper_digest(source):
    return hashlib.sha256(source.rstrip().encode("utf-8")).digest()


def add_codegen(report, source, wrapper_reports, sections):
    modules_by_graph = defaultdict(list)
    for wrapper in sorted(source.glob("graph-*/wrapper.py")):
        digest = wrapper_digest(wrapper.read_text(encoding="utf-8"))
        matches = wrapper_reports.get(digest, set())
        graph = next(iter(matches)) if len(matches) == 1 else report
        modules_by_graph[graph].append(wrapper.parent)

    for graph, modules in modules_by_graph.items():
        codegen = graph / "codegen"
        if graph == report:
            sections[codegen] = ("Codegen without a unique FX match", [])
        _, links = sections[codegen if graph == report else graph]
        for index, module in enumerate(modules, start=1):
            destination = codegen
            if graph == report:
                destination /= module.name
            elif len(modules) > 1:
                destination /= f"wrapper-{index:02}"
            shutil.copytree(module, destination)
            links.append(destination / "wrapper.py")


@contextmanager
def report_folder(output):
    """Reserve the destination and publish a refreshed report into it."""
    output.mkdir(parents=True, exist_ok=True)
    staging = output / ".dump-graphs"
    staging.mkdir()
    try:
        yield staging
        entries = sorted(staging.iterdir(), key=lambda path: path.name == "index.md")
        index = output / "index.md"
        if index.exists() or index.is_symlink():
            for entry in output.iterdir():
                if entry == staging:
                    continue
                if entry.name == "index.md" or entry.name == "codegen" or entry.name.startswith(
                    ("graph-", "scheduler-")
                ):
                    if entry.is_dir() and not entry.is_symlink():
                        shutil.rmtree(entry)
                    else:
                        entry.unlink()
        for entry in entries:
            destination = output / entry.name
            if destination.exists() or destination.is_symlink():
                raise ValueError(f"Output already exists: {destination}")
        for entry in entries:
            entry.rename(output / entry.name)
    finally:
        shutil.rmtree(staging)


def write_report(source, report):
    source = source.resolve()
    debug = source / "torch_compile_debug"
    if not debug.is_dir():
        debug = source
    traces = sorted((debug / "tlparse").glob("dedicated_log_torch_trace_*.log"))
    if not traces:
        raise ValueError(f"No PyTorch structured traces under {debug / 'tlparse'}")

    sections = {}
    wrapper_reports = defaultdict(set)
    for process, trace in enumerate(traces, start=1):
        frames = defaultdict(lambda: defaultdict(list))
        wrappers = defaultdict(set)
        for frame, stage, payload in trace_graphs(trace):
            if stage == OUTPUT_CODE:
                wrappers[frame].add(wrapper_digest(payload))
            else:
                frames[frame][stage].append(payload)
        for frame, stages in frames.items():
            directory = report / f"graph-{len(sections) + 1:02}"
            directory.mkdir()
            autograd, frame_id, compile_id, attempt = frame
            label = f"{directory.name} · Trace {process} · FX [{frame_id}/{compile_id}]"
            if attempt:
                label += f" · attempt {attempt}"
            if autograd is not None:
                label += f" · compiled autograd {autograd}"
            sections[directory] = (label, [])
            links = sections[directory][1]
            summary = []
            for stage, filename in GRAPH_FILES.items():
                for index, payload in enumerate(
                    dict.fromkeys(stages.get(stage, [])), start=1
                ):
                    path = directory / filename
                    if index > 1:
                        path = path.with_stem(f"{path.stem}_{index}")
                    path.write_text(payload, encoding="utf-8")
                    links.append(path)
                    if stage in {"dynamo_output_graph", "inductor_post_grad_graph"}:
                        summary.append(
                            f"## {path.name}\n\n```text\n{operator_list(payload)}\n```"
                        )
            if summary:
                operators = directory / "operators.md"
                operators.write_text(
                    "# Operators\n\n" + "\n\n".join(summary) + "\n", encoding="utf-8"
                )
                links.insert(0, operators)
            for digest in wrappers[frame]:
                wrapper_reports[digest].add(directory)

    for index, pre_fusion in enumerate(
        sorted(debug.glob("run_*/torchinductor/*/ir_pre_fusion.txt")), start=1
    ):
        native = pre_fusion.parent
        wrapper = native / "output_code.py"
        matches = (
            wrapper_reports.get(
                wrapper_digest(wrapper.read_text(encoding="utf-8")), set()
            )
            if wrapper.is_file()
            else set()
        )
        parent = next(iter(matches)) if len(matches) == 1 else report
        directory = parent / f"scheduler-{index:02}"
        directory.mkdir()
        if parent == report:
            sections[directory] = (f"{directory.name} · {native.name}", [])
            parent = directory
        _, links = sections[parent]
        for name in ("ir_pre_fusion.txt", "ir_post_fusion.txt"):
            path = native / name
            if path.is_file():
                destination = directory / name
                shutil.copyfile(path, destination)
                links.append(destination)

    capture_root = source.parent if source.name == "torch_compile_debug" else source
    add_codegen(report, capture_root / "codegen", wrapper_reports, sections)

    index = report / "index.md"
    entries = [
        "# Compilation graphs",
        "",
        "Start with `operators.md` for the Dynamo and pre-lowering operator lists.",
    ]
    for directory, (label, links) in sections.items():
        entries.extend(["", f"## {label}", ""])
        entries.extend(
            f"- [{path.relative_to(directory)}]({path.relative_to(report).as_posix()})"
            for path in links
        )
    if not sections:
        entries.extend(["", "No graph or scheduler IR was captured."])
    index.write_text("\n".join(entries) + "\n", encoding="utf-8")
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--from-dir", type=Path, help="Read an existing TORCH_COMPILE_DEBUG directory"
    )
    parser.add_argument(
        "command", nargs=argparse.REMAINDER, help="Run a model command after --"
    )
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if bool(command) == bool(args.from_dir):
        parser.error("Provide --from-dir or a model command after --")

    status = 0
    output = args.output_dir.resolve()
    try:
        with report_folder(output) as report:
            if args.from_dir:
                write_report(args.from_dir, report)
            else:
                with TemporaryDirectory(prefix="tlcn-compile-debug-") as raw:
                    env = {
                        **os.environ,
                        "TORCH_COMPILE_DEBUG": "1",
                        "TORCH_COMPILE_DEBUG_DIR": raw,
                        "TORCH_TRACE": str(
                            Path(raw) / "torch_compile_debug" / "tlparse"
                        ),
                        "TORCHINDUCTOR_FORCE_DISABLE_CACHES": "1",
                    }
                    env.setdefault("TLCN_DUMP_DIR", str(Path(raw) / "codegen"))
                    status = subprocess.run(command, env=env, check=False).returncode
                    write_report(Path(raw), report)
    except (OSError, ValueError) as error:
        parser.exit(status or 1, f"{error}\n")
    print(output / "index.md")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
