"""Compile a single or batched matrix multiply with transposed weights on NPU."""

import argparse

import torch

import tilelang_compile_npu as tlcn


def matmul(x, weight):
    return torch.mm(x, weight.t())


def batched_matmul(x, weight):
    return torch.bmm(x, weight.transpose(1, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", choices=("mm", "bmm"), default="mm")
    parser.add_argument("--k", type=int, help="Shared dimension of the two matrices")
    parser.add_argument("--target", choices=("ascend", "pto"), default="ascend")
    parser.add_argument(
        "--dtype", choices=("float16", "bfloat16", "float32"), default="float16"
    )
    args = parser.parse_args()
    if args.k is not None and args.k <= 0:
        parser.error("--k must be positive")

    tlcn.install()
    model = batched_matmul if args.op == "bmm" else matmul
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

    dtype = getattr(torch, args.dtype)
    generator = torch.Generator().manual_seed(42)
    batch = (3,) if args.op == "bmm" else ()
    k = args.k if args.k is not None else (63 if batch else 64)
    x = torch.randn(*batch, 8, k, generator=generator).to(dtype)
    weight = torch.randn(*batch, 32, k, generator=generator).to(dtype)
    with torch.inference_mode():
        expected = model(x.float(), weight.float()).to(dtype)
        output = compiled(x.npu(), weight.npu())
        torch.testing.assert_close(output.cpu(), expected)

    print(
        f"PASS {args.op} target={args.target} input={tuple(x.shape)}"
        f" weight={tuple(weight.shape)} dtype={dtype}"
    )


if __name__ == "__main__":
    main()
