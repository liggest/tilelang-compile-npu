"""Check a DLRM inference graph using the repository's benchmark backends."""

import argparse

import torch
import torch_npu
from torch._inductor import config

from benchmarks.measure import (
    BENCHMARK_CONFIG,
    compile_model,
    prepare_triton,
    synchronized_call,
)

from .dlrm_model import build_model, make_random_batch


def gather_pairs(values, row, col):
    return values[:, row, col]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend", required=True, choices=("eager", "triton", "ascend", "pto")
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-indices", type=int, default=5)
    parser.add_argument("--interaction-op", choices=("dot", "cat"), default="dot")
    parser.add_argument(
        "--component", choices=("model", "bottom-mlp", "dot-gather"), default="model"
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.component == "dot-gather" and args.interaction_op != "dot":
        parser.error("dot-gather requires dot interaction")

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.npu.set_device(args.device)
    torch.manual_seed(args.seed)
    device = torch.device("npu", args.device)
    print(
        f"backend={args.backend} device={device} ({torch.npu.get_device_name()}) "
        f"torch={torch.__version__} torch_npu={torch_npu.__version__} "
        f"interaction={args.interaction_op} component={args.component} batch={args.batch_size} "
        f"indices_per_lookup={args.num_indices} seed={args.seed} fullgraph=True",
        flush=True,
    )
    model, table_sizes, dense_features = build_model(args.interaction_op, device)
    model.eval()
    inputs = make_random_batch(
        args.batch_size, dense_features, table_sizes, args.num_indices, device
    )

    if args.component == "bottom-mlp":
        model, inputs = model.bot_l, (inputs[0],)
    elif args.component == "dot-gather":
        features = len(table_sizes) + 1
        scores = torch.randn(
            args.batch_size, features, features, device=device, dtype=inputs[0].dtype
        )
        model, inputs = gather_pairs, (scores, model.li, model.lj)

    with torch.inference_mode(), config.patch(BENCHMARK_CONFIG):
        print("NPU eager reference", flush=True)
        expected = synchronized_call(model, inputs).cpu()
        if args.backend == "triton":
            print(f"Triton reduction compatibility={prepare_triton()}", flush=True)
        print("torch.compile and first forward", flush=True)
        compiled = compile_model(model, args.backend)
        outputs = [synchronized_call(compiled, inputs).cpu()]
        print("Repeat forward with recompilation forbidden", flush=True)
        with torch.compiler.set_stance("fail_on_recompile"):
            outputs.extend(synchronized_call(compiled, inputs).cpu() for _ in range(2))

    for result in outputs:
        torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-6)
    max_diff = max((result - expected).abs().max().item() for result in outputs)
    print(f"PASS shape={tuple(expected.shape)} max_abs_diff={max_diff:.3e}")


if __name__ == "__main__":
    main()
