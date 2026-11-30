"""Compare compiled backends in one process on shared inputs."""

import argparse
import gc
import importlib.metadata
import json
import random
import time
import timeit
import types
from itertools import permutations
from pathlib import Path
from unittest import mock

import compare


def residual_epilogue(x, residual, bias, scale):
    y = x + residual
    y = y + bias
    y = y * scale
    y = y.relu()
    return y * 0.5 + residual


def clone_function(fn, name):
    return types.FunctionType(
        fn.__code__.replace(co_name=name),
        fn.__globals__,
        name,
        fn.__defaults__,
        fn.__closure__,
    )


def backend_orders(labels, *, blocks=5):
    rng = random.Random(20261126)
    orders = []
    for _ in range(blocks):
        group = list(permutations(labels))
        rng.shuffle(group)
        orders.extend(group)
    return orders


def compile_variant(torch, model, inputs, target, case, directory, reference):
    from torch._inductor import config
    from torch._inductor.graph import GraphLowering
    from torch.utils._pytree import tree_map
    from torch_npu.utils._dynamo import _NpuBackendScope

    import tilelang_compile_npu as tlcn

    tlcn.install()
    options = {"npu_backend": "default"}
    if target != "triton":
        options = {
            "npu_backend": "tilelang",
            "tilelang_options": {"target": target, "execution_backend": "tvm_ffi"},
        }
    # Backend initialization installs passes, so finish it before the hooks.
    with _NpuBackendScope(options["npu_backend"]):
        pass
    modules, before, after = [], [], []
    original_module = GraphLowering._compile_to_module_lines

    def capture_module(self, code):
        module = original_module(self, code)
        modules.append((code.value, module))
        return module

    def capture_nodes(nodes, records):
        records.append(compare.scheduler_snapshot(nodes))
        return nodes

    # Each variant owns its code object and Dynamo cache entries.
    model = clone_function(model, f"{case['name']}_{target}")
    with (
        config.patch(
            force_disable_caches=True,
            post_grad_custom_post_pass=(
                compare.realize_pointwise if case.get("realize_pointwise") else None
            ),
            _pre_fusion_custom_pass=lambda nodes: capture_nodes(nodes, before),
            _post_fusion_custom_pass=lambda nodes: capture_nodes(nodes, after),
        ),
        mock.patch.object(GraphLowering, "_compile_to_module_lines", capture_module),
    ):
        compiled = torch.compile(
            model,
            backend="inductor",
            dynamic=False,
            fullgraph=True,
            options=options,
        )
        output = compiled(*inputs)
        torch.npu.synchronize()
    torch.testing.assert_close(
        tree_map(lambda tensor: tensor.cpu(), output),
        reference,
        rtol=1e-5,
        atol=1e-6,
    )
    evidence = compare.save_artifacts(directory, modules, before, after, case)
    if evidence["status"] != "ok":
        raise RuntimeError(f"Compilation evidence failed: {evidence['path']}")
    metadata = json.loads(Path(evidence["path"]).read_text())
    kernel_names = list(metadata["wrappers"][0]["kernels"])
    if len(modules) != 1 or len(kernel_names) != 1:
        raise RuntimeError("Expected one generated module with one kernel")
    module = modules[0][1]
    name = kernel_names[0]
    kernel = getattr(module, name)
    run = kernel.run if target == "triton" else kernel

    def verify_dispatch():
        calls = []

        def observe(*args, **kwargs):
            calls.append(True)
            return run(*args, **kwargs)

        replacement = (
            types.SimpleNamespace(run=observe) if target == "triton" else observe
        )
        with mock.patch.object(module, name, replacement):
            compiled(*inputs)
            torch.npu.synchronize()
        if len(calls) != 1:
            raise RuntimeError("Compiled call did not dispatch its captured kernel")

    verify_dispatch()
    return compiled, verify_dispatch


def compile_cases(torch, prepared, artifacts):
    # Switching back to Triton repeats non-idempotent torch_npu registrations.
    # Compile every case for one backend before selecting the next backend.
    for target in ("triton", "ascend", "pto"):
        for item in prepared:
            case = item["case"]
            compiled, verify = compile_variant(
                torch,
                item["model"],
                item["inputs"],
                target,
                case,
                artifacts / case["name"] / target,
                item["reference"],
            )
            item["functions"][target] = compiled
            item["dispatch_checks"].append(verify)
            print(f"Compiled {target}: {case['name']}", flush=True)


def measure(torch, functions, inputs, *, residual=False):
    from torch.utils.benchmark import Timer

    warmup_ms = 200 if residual else 600
    gc.collect()
    start = time.perf_counter()
    while (time.perf_counter() - start) * 1000 < warmup_ms:
        for fn in functions.values():
            _output, _elapsed = compare.wall_call(fn, inputs, torch.npu)
    labels = list(functions)
    timers = {}
    if residual:
        timers = {
            label: Timer(
                stmt="output = fn(*inputs); synchronize()",
                globals={
                    "fn": fn,
                    "inputs": inputs,
                    "synchronize": torch.npu.synchronize,
                },
                timer=timeit.default_timer,
                num_threads=1,
            )
            for label, fn in functions.items()
        }
        rng = random.Random(20261126)
        orders = [rng.sample(labels, len(labels)) for _ in range(15)]
    else:
        orders = backend_orders(labels)
    rows = []
    with mock.patch.object(
        torch._TorchCompileInductorWrapper,
        "__call__",
        side_effect=RuntimeError("Unexpected compilation during measurement"),
    ):
        for order in orders:
            values = {}
            for label in order:
                if residual:
                    values[label] = timers[label].timeit(number=10).mean * 1e6
                else:
                    _output, elapsed = compare.wall_call(
                        functions[label], inputs, torch.npu
                    )
                    values[label] = elapsed * 1000
            rows.append({"order": order, "microseconds": values})
    return {
        "warmup_ms": warmup_ms,
        "calls_per_sample": 10 if residual else 1,
        "raw_rounds": rows,
        "summary_us": {
            label: compare.stats([row["microseconds"][label] for row in rows])
            for label in labels
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("pointwise", "residual"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--case", action="append", help="Pointwise case name; repeatable"
    )
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args(argv)
    manifest = json.loads(Path(__file__).with_name("cases.json").read_text())
    cases = manifest["cases"]
    if args.suite == "residual":
        if args.case:
            parser.error("--case is available for the pointwise suite")
        cases = [
            {
                "name": "residual_4096x1024",
                "input_shapes": [[4096, 1024], [4096, 1024], [1024], []],
            }
        ]
    elif args.case:
        unknown = set(args.case) - {case["name"] for case in cases}
        if unknown:
            parser.error(f"Unknown cases: {sorted(unknown)}")
        cases = [case for case in cases if case["name"] in args.case]

    import torch
    from torch._inductor import config
    from torch.utils._pytree import tree_map

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.npu.set_device(args.device)
    torch._dynamo.reset()
    report = {
        "suite": args.suite,
        "unit": "microseconds",
        "metric": "compiled call plus torch.npu.synchronize",
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("torch", "torch-npu", "triton-ascend", "ptoas")
        },
        "device": torch.npu.get_device_name(),
        "results": {},
    }
    prepared = []
    artifacts = args.output.with_suffix(".artifacts")
    with torch.inference_mode(), config.patch({"triton.cudagraphs": False}):
        for case in cases:
            residual = args.suite == "residual"
            seed = 42 if residual else manifest["seed"]
            generator = torch.Generator().manual_seed(seed)
            inputs = [
                torch.randn(shape, generator=generator, dtype=torch.float32).to(
                    f"npu:{args.device}"
                )
                for shape in case["input_shapes"]
            ]
            if residual:
                inputs[-1] = torch.tensor(0.7, device=f"npu:{args.device}")
                model = residual_epilogue
            else:
                model = compare.make_model(
                    torch, case["model"], manifest["parameters"]["chain_scale"]
                )
            reference = tree_map(lambda tensor: tensor.cpu(), model(*inputs))
            functions = {"eager": model} if residual else {}
            prepared.append(
                {
                    "case": case,
                    "model": model,
                    "inputs": inputs,
                    "reference": reference,
                    "functions": functions,
                    "dispatch_checks": [],
                }
            )
        compile_cases(torch, prepared, artifacts)
        import tilelang

        report["versions"]["tilelang"] = tilelang.__version__
        labels = list(prepared[0]["functions"])
        print("| case | " + " | ".join(labels) + " |")
        print("| --- | " + " | ".join("---:" for _ in labels) + " |")
        for item in prepared:
            case = item["case"]
            result = measure(
                torch, item["functions"], item["inputs"], residual=residual
            )
            for verify in item["dispatch_checks"]:
                verify()
            report["results"][case["name"]] = result
            compare.write_json(args.output, report)
            values = [
                f"{result['summary_us'][label]['median']:.2f}" for label in labels
            ]
            print(f"| {case['name']} | " + " | ".join(values) + " |", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
