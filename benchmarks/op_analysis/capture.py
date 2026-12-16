"""Run after the regular measurements, in a separate process per backend."""

import shutil
import tempfile
import traceback
from pathlib import Path

import torch
import torch_npu
from torch._inductor import config

from benchmarks.measure import (
    BENCHMARK_CONFIG,
    assert_outputs_close,
    capture_profile,
    prepare_triton,
    synchronized_call,
)
from benchmarks.run import write_json

from .provenance import diagnostic_model


def capture_case(case, args, path, metadata):
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    model, inputs = case.build(generator=generator, device=f"npu:{args.device}")
    torch._dynamo.reset()
    reference = synchronized_call(model, inputs)
    compiled = diagnostic_model(model, args.worker, metadata)
    output = synchronized_call(compiled, inputs)
    tolerance = (
        dict(zip(("rtol", "atol"), case.tolerance, strict=True))
        if case.tolerance
        else {}
    )
    assert_outputs_close(output, reference, **tolerance)
    write_json(path / "compile_metadata.json", metadata)
    with (
        torch.compiler.set_stance("fail_on_recompile"),
        tempfile.TemporaryDirectory(prefix="opprof_") as profile_dir,
    ):
        capture_profile(
            compiled,
            inputs,
            args.profile_calls,
            profile_dir,
            torch_npu.profiler.AiCMetrics.PipeUtilization,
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
    with torch.inference_mode(), config.patch(BENCHMARK_CONFIG):
        for name, case in cases.items():
            path = args.output_dir / "artifacts" / name / args.worker / "op_analysis"
            path.mkdir(parents=True)
            metadata = {
                "case": name,
                "backend": args.worker,
                "calls": args.profile_calls,
            }
            try:
                capture_case(case, args, path, metadata)
            except Exception as error:
                traceback.print_exc()
                metadata["errors"] = [f"{type(error).__name__}: {error}"]
            write_json(path / "compile_metadata.json", metadata)
