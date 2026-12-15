"""Compile FP32 pointwise arithmetic, SiLU or a masked square root.

Run: python examples/pointwise.py --target ascend --width 65
Use --target pto for PTO; positive widths need not be multiples of 64.
"""

import argparse

import torch

import tilelang_compile_npu as tlcn


def pointwise(a, b, bias, scale):
    return torch.relu((a - b) * scale + bias + 0.125)


def silu(x):
    return torch.nn.functional.silu(x)


def masked_sqrt(x, enabled):
    valid = enabled & (x >= 0) & ~torch.isinf(x)
    return torch.where(valid, x, 0.0).sqrt(), valid


def make_case(op, width):
    shape = (2, 3, width)
    a = torch.randn(shape, device="npu", dtype=torch.float32)
    if op == "silu":
        return silu, (a,)
    if op == "masked-sqrt":
        a[0, 0, 0] = torch.inf
        a[0, 1, 0] = torch.nan
        enabled = torch.rand(shape, device="npu") > 0.25
        return masked_sqrt, (a, enabled)
    b = torch.randn_like(a)
    bias = torch.randn(width, device="npu", dtype=torch.float32)
    scale = torch.tensor(0.25, device="npu", dtype=torch.float32)
    return pointwise, (a, b, bias, scale)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--op", choices=("affine", "silu", "masked-sqrt"), default="affine"
    )
    parser.add_argument("--target", choices=("ascend", "pto"), default="ascend")
    parser.add_argument("--width", type=int, default=65)
    args = parser.parse_args()
    if args.width <= 0:
        parser.error("--width must be positive")

    tlcn.install()
    model, inputs = make_case(args.op, args.width)
    compiled = torch.compile(
        model,
        backend="inductor",
        options={
            "npu_backend": "tilelang",
            "tilelang_options": {"target": args.target},
        },
        dynamic=False,
        fullgraph=True,
    )
    with torch.inference_mode():
        expected = model(*inputs)
        output = compiled(*inputs)
        torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-6)

    print(
        f"PASS {args.op} target={args.target} shape={tuple(inputs[0].shape)}"
        f" dtype={inputs[0].dtype}"
    )


if __name__ == "__main__":
    main()
