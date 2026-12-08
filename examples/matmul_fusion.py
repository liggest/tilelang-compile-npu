"""Compile Cube matmul with Vector operations before and after it."""

import argparse

import torch

import tilelang_compile_npu as tlcn


def scaled(x, weight, x_scale, weight_scale):
    return torch.mm(x * x_scale, (weight * weight_scale).T)


def bias_relu(x, weight, bias):
    return (torch.mm(x, weight.T) + bias).relu()


def scaled_residual_relu(x, weight, scale, row_scale, residual):
    projection = torch.mm(x, (weight * scale).T)
    return (projection * row_scale + residual).relu()


def addmm(x, weight, bias):
    return torch.addmm(bias, x, weight.T, alpha=0.3, beta=0.7)


def make_case(name):
    generator = torch.Generator().manual_seed(42)
    if name == "scaled":
        x = torch.randn(48, 96, generator=generator)
        weight = torch.randn(48, 96, generator=generator)
        x_scale = torch.linspace(0.5, 1.5, 96)
        weight_scale = x_scale.flip(0)
        return scaled, (x, weight, x_scale, weight_scale)
    if name == "bias-relu":
        x = torch.randn(32, 96, generator=generator)
        weight = torch.randn(32, 96, generator=generator)
        bias = torch.linspace(-1.0, 1.0, 32)
        return bias_relu, (x, weight, bias)
    if name == "scaled-residual-relu":
        x = torch.randint(-4, 5, (64, 96), generator=generator).float() / 8
        weight = torch.randint(-4, 5, (64, 96), generator=generator).float() / 8
        scale = torch.arange(4, 12, dtype=torch.float32).repeat(12) / 8
        # Powers of two make the row multiply exact before the residual add.
        row_scale = torch.tensor([0.5, 1.0, 2.0, 1.0]).repeat(16).view(64, 1)
        residual = torch.randint(-4, 5, (64, 64), generator=generator).float() / 8
        return scaled_residual_relu, (x, weight, scale, row_scale, residual)

    x = torch.randn(13, 64, generator=generator)
    weight = torch.randn(64, 64, generator=generator)
    bias = torch.linspace(-1.0, 1.0, 64)
    return addmm, (x, weight, bias)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--op",
        choices=("bias-relu", "scaled", "scaled-residual-relu", "addmm"),
        default="bias-relu",
    )
    parser.add_argument("--target", choices=("ascend", "pto"), default="ascend")
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="bfloat16")
    args = parser.parse_args()

    dtype = getattr(torch, args.dtype)
    op, inputs = make_case(args.op)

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
