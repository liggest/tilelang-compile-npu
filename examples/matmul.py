"""Compile a static matrix multiply with transposed weights on NPU."""

import argparse

import torch

import tilelang_compile_npu as tlcn


def matmul(x, weight):
    return torch.mm(x, weight.t())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("ascend", "pto"), default="ascend")
    parser.add_argument(
        "--dtype", choices=("float16", "bfloat16", "float32"), default="float16"
    )
    args = parser.parse_args()

    tlcn.install()
    compiled = torch.compile(
        matmul,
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
    x = torch.randn(8, 64, generator=generator).to(dtype)
    weight = torch.randn(32, 64, generator=generator).to(dtype)
    with torch.inference_mode():
        expected = matmul(x.float(), weight.float()).to(dtype)
        output = compiled(x.npu(), weight.npu())
        torch.testing.assert_close(output.cpu(), expected)

    print(
        f"PASS matmul target={args.target} input={tuple(x.shape)}"
        f" weight={tuple(weight.shape)} dtype={dtype}"
    )


if __name__ == "__main__":
    main()
