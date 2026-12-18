"""Replay TileLang kernels and a custom op, optionally split around the op."""

import argparse
from unittest.mock import patch

import torch

import tilelang_compile_npu as tlcn


@torch.library.custom_op("tlcn_example::sine", mutates_args=())
def _sine(x: torch.Tensor) -> torch.Tensor:
    return x.sin()


@_sine.register_fake
def _(x):
    return torch.empty_like(x)


def sine_relu(x, bias):
    return torch.relu(_sine(x * 0.5 + bias) + bias)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("ascend", "pto"), default="ascend")
    parser.add_argument(
        "--split", action="store_true", help="Run the custom op outside capture"
    )
    args = parser.parse_args()
    tlcn.install()

    options = {
        "npu_backend": "tilelang",
        "tilelang_options": {"target": args.target},
        "tilelang_npugraph_ex": True,
    }
    if args.split:
        options["custom_should_partition_ops"] = ["tlcn_example::sine"]

    compiled = torch.compile(
        sine_relu,
        backend="inductor",
        options=options,
        dynamic=False,
        fullgraph=True,
    )

    # Only instrument the final call. Replay counting is for diagnostics.
    replay = torch.npu.NPUGraph.replay
    calls = 0

    def count_replay(graph):
        nonlocal calls
        calls += 1
        return replay(graph)

    with torch.inference_mode():
        bias = torch.randn(4096, device="npu")
        torch._dynamo.mark_static_address(bias, guard=True)
        for _ in range(3):
            compiled(torch.randn_like(bias), bias)
        x = torch.randn_like(bias)
        saved = compiled(x, bias).clone()
        expected = sine_relu(x, bias)
        bias.add_(0.5)
        x = torch.randn_like(bias)
        with patch.object(torch.npu.NPUGraph, "replay", count_replay):
            result = compiled(x, bias)
        torch.testing.assert_close(saved, expected)
        torch.testing.assert_close(result, sine_relu(x, bias))
        assert calls == (2 if args.split else 1), calls

    print(f"PASS: target={args.target}, replays={calls}")


if __name__ == "__main__":
    main()
