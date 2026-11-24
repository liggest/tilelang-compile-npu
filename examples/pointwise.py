"""Compile fp32 pointwise arithmetic, last-dimension bias and a device scalar.

Run: python examples/pointwise.py --target ascend --width 65
Use --target pto for PTO; positive widths need not be multiples of 64.
"""

import argparse

import torch

import tilelang_compile_npu as tlcn


def pointwise(a, b, bias, scale):
    return torch.relu((a - b) * scale + bias + 0.125)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("ascend", "pto"), default="ascend")
    parser.add_argument("--width", type=int, default=65)
    args = parser.parse_args()
    if args.width <= 0:
        parser.error("--width must be positive")

    tlcn.install()
    compiled = torch.compile(
        pointwise,
        backend="inductor",
        options={
            "npu_backend": "tilelang",
            "tilelang_options": {"target": args.target},
        },
        dynamic=False,
        fullgraph=True,
    )
    with torch.inference_mode():
        # Keep the original rank; [width] bias broadcasts on the final axis.
        shape = (2, 3, args.width)
        a = torch.randn(shape, device="npu", dtype=torch.float32)
        b = torch.randn_like(a)
        bias = torch.randn(args.width, device="npu", dtype=torch.float32)
        scale = torch.tensor(0.25, device="npu", dtype=torch.float32)
        expected = pointwise(a, b, bias, scale)
        output = compiled(a, b, bias, scale)
        torch.testing.assert_close(
            output.cpu(), expected.cpu(), rtol=1e-5, atol=1e-6, equal_nan=True
        )
        assert output.shape == shape

    print(
        f"PASS: target={args.target}, shape={tuple(output.shape)}, dtype={output.dtype}"
    )


if __name__ == "__main__":
    main()
