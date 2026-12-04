"""Compile Cube matmul with Vector operations before and after it."""

import argparse

import torch

import tilelang_compile_npu as tlcn


def scaled_relu(x, weight, scale, bias):
    scaled_weight = weight * scale
    return (torch.mm(x, scaled_weight.t()) + bias).relu()


def addmm(x, weight, bias):
    return torch.addmm(bias, x, weight.t())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", choices=("scaled-relu", "addmm"), default="scaled-relu")
    parser.add_argument("--target", choices=("ascend", "pto"), default="ascend")
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="bfloat16")
    args = parser.parse_args()

    dtype = getattr(torch, args.dtype)
    generator = torch.Generator().manual_seed(42)
    if args.op == "scaled-relu":
        op = scaled_relu
        x = torch.randn(32, 96, generator=generator)
        weight = torch.randn(32, 96, generator=generator)
        scale = torch.linspace(0.5, 1.5, 96)
        bias = torch.linspace(-1.0, 1.0, 32)
        inputs = (x, weight, scale, bias)
    else:
        op = addmm
        x = torch.randn(13, 64, generator=generator)
        weight = torch.randn(64, 64, generator=generator)
        bias = torch.linspace(-1.0, 1.0, 64)
        inputs = (x, weight, bias)

    tlcn.install()
    compiled = torch.compile(
        op,
        backend="inductor",
        options={
            "npu_backend": "tilelang",
            "tilelang_options": {"target": args.target},
        },
        fullgraph=True,
        dynamic=False,
    )
    with torch.inference_mode():
        inputs = tuple(value.to(device="npu", dtype=dtype) for value in inputs)
        expected = op(*inputs)
        output = compiled(*inputs)
        torch.testing.assert_close(output.cpu(), expected.cpu())

    print(
        f"PASS {args.op} target={args.target} output={tuple(output.shape)} dtype={dtype}"
    )


if __name__ == "__main__":
    main()
