"""Run after the regular measurements, in a separate process per backend."""

import shutil
import tempfile
import traceback
from contextlib import nullcontext
from pathlib import Path

import torch
import torch_npu
from torch._inductor import config

from benchmarks.measure import (
    assert_outputs_close,
    benchmark_config,
    capture_profile,
    prepare_triton,
    synchronized_call,
)
from benchmarks.run import write_json

from .provenance import diagnostic_model, graph_markers


def capture_case(case, args, path, metadata):
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    model, inputs = case.build(generator=generator, device=f"npu:{args.device}")
    torch._dynamo.reset()
    reference = synchronized_call(model, inputs)
    compiled = diagnostic_model(model, args.worker, metadata, case.compile_options)
    tolerance = (
        dict(zip(("rtol", "atol"), case.tolerance, strict=True))
        if case.tolerance
        else {}
    )
    replay = metadata.get("aclgraph", False)
    path.mkdir(parents=True, exist_ok=True)
    # Inductor compiles on the first call and captures on a later call.
    # npugraph_ex can capture immediately, so profile its first call too.
    if args.worker != "npugraph_ex":
        output = synchronized_call(compiled, inputs)
        assert_outputs_close(output, reference, **tolerance)
        del output
    with (
        graph_markers(args.worker, metadata) if replay else nullcontext(),
        torch.compiler.set_stance("fail_on_recompile")
        if args.worker != "npugraph_ex"
        else nullcontext(),
        tempfile.TemporaryDirectory(prefix="opprof_") as profile_dir,
    ):
        capture_profile(
            compiled,
            inputs,
            args.profile_calls,
            profile_dir,
            torch_npu.profiler.AiCMetrics.PipeUtilization,
            replay=replay,
            capture_warmup=replay,
        )
        if replay:
            assert_outputs_close(
                synchronized_call(compiled, inputs), reference, **tolerance
            )
        for name in ("kernel_details.csv", "trace_view.json"):
            files = list(Path(profile_dir).glob(f"*/ASCEND_PROFILER_OUTPUT/{name}"))
            if len(files) == 1:
                shutil.copyfile(files[0], path / name)
            else:
                metadata.setdefault("errors", []).append(
                    f"Expected one {name}, got {len(files)}"
                )


def capture_backend(args, cases):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.npu.set_device(args.device)
    if args.worker == "triton":
        prepare_triton()
    aclgraph = getattr(args, "aclgraph", False)
    with torch.inference_mode(), config.patch(benchmark_config(aclgraph)):
        for name, case in cases.items():
            path = args.output_dir / "artifacts" / name / args.worker / "op_analysis"
            metadata = {
                "case": name,
                "backend": args.worker,
                "calls": args.profile_calls,
            }
            if aclgraph and args.worker != "eager":
                metadata["aclgraph"] = True
            try:
                capture_case(case, args, path, metadata)
            except Exception as error:
                traceback.print_exc()
                metadata["errors"] = [f"{type(error).__name__}: {error}"]
            write_json(path / "compile_metadata.json", metadata)
