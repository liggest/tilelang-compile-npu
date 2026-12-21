"""Compare Transformer inference against eager on the same NPU and weights."""

import argparse

import torch

from benchmarks.measure import inductor_options

from .clip import clip_encoder, clip_vision_model
from .qwen3 import Qwen3DecoderLayer, prefill_inputs


def compile_model(model, target):
    dtype = next(model.parameters()).dtype
    return torch.compile(
        model,
        backend="inductor",
        options={
            **inductor_options(target),
            # Keep eager rounding between fused low-precision operations.
            "emulate_precision_casts": dtype in (torch.float16, torch.bfloat16),
            # Short vision stacks otherwise get a channels-last convolution copy.
            "layout_optimization": False,
        },
        fullgraph=True,
        dynamic=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("ascend", "pto"), default="ascend")
    parser.add_argument("--model", choices=("clip", "vision", "qwen3"), default="qwen3")
    parser.add_argument("--layers", type=int, help="CLIP depth (default 12)")
    parser.add_argument(
        "--dtype", choices=("float32", "float16", "bfloat16"), default="float32"
    )
    args = parser.parse_args()
    if args.layers is not None and (args.layers < 1 or args.model == "qwen3"):
        parser.error("--layers selects a positive number of CLIP layers")

    torch.manual_seed(0)
    if args.model == "qwen3":
        model = Qwen3DecoderLayer()
        inputs = prefill_inputs(
            128, generator=torch.Generator().manual_seed(42), device="cpu"
        )
    else:
        vision = args.model == "vision"
        build = clip_vision_model if vision else clip_encoder
        model = build(args.layers or 12)
        inputs = (torch.randn((1, 3, 224, 224) if vision else (1, 50, 768)),)

    dtype = getattr(torch, args.dtype)
    model = model.eval().to(device="npu", dtype=dtype)
    inputs = tuple(
        t.to(device="npu", dtype=dtype if t.is_floating_point() else t.dtype)
        for t in inputs
    )
    compiled = compile_model(model, args.target)
    with torch.inference_mode():
        expected = model(*inputs)
        output = compiled(*inputs)
        if args.model == "vision":
            expected, output = expected.to_tuple(), output.to_tuple()
        else:
            expected, output = (expected,), (output,)
        tolerance = 1e-5 if dtype == torch.float32 else 0
        torch.testing.assert_close(output, expected, rtol=tolerance, atol=tolerance)
        error = max(
            (x - y).abs().max().item() for x, y in zip(output, expected, strict=True)
        )
    print(
        f"PASS {args.model} target={args.target} dtype={args.dtype} "
        f"input={tuple(inputs[0].shape)} max_abs={error:.3g}"
    )


if __name__ == "__main__":
    main()
