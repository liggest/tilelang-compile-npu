"""Swap two axes of a tensor or merge attention heads on NPU."""

import argparse

import torch

import tilelang_compile_npu as tlcn


def transpose(x):
    return x.transpose(0, 1).contiguous()


def merge_heads(x):
    # [batch, heads, tokens, dim] -> [batch, tokens, heads * dim]
    return x.transpose(1, 2).contiguous().flatten(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--op", choices=("transpose", "merge-heads"), default="merge-heads"
    )
    parser.add_argument("--target", choices=("ascend", "pto"), default="ascend")
    parser.add_argument(
        "--head-dim", type=int, default=64, help="Input width (default: 64)"
    )
    args = parser.parse_args()
    if args.head_dim < 1:
        parser.error("--head-dim must be positive")

    if args.op == "transpose":
        model, shape = transpose, (8, 128, args.head_dim)
    else:
        model, shape = merge_heads, (2, 8, 128, args.head_dim)

    tlcn.install()
    compiled = torch.compile(
        model,
        backend="inductor",
        options={
            "npu_backend": "tilelang",
            "tilelang_options": {"target": args.target},
        },
        fullgraph=True,
        dynamic=False,
    )
    generator = torch.Generator().manual_seed(42)
    x = torch.randn(shape, generator=generator, dtype=torch.bfloat16)
    with torch.inference_mode():
        output = compiled(x.npu())
        torch.testing.assert_close(
            output.cpu(), model(x), rtol=0, atol=0, check_stride=True
        )
    print(
        f"PASS {args.op} target={args.target} input={tuple(x.shape)} output={tuple(output.shape)}"
    )


if __name__ == "__main__":
    main()
