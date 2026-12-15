"""Compile a static fp32 vector add with the TileLang NPU backend."""

import argparse

import torch

import tilelang_compile_npu as tlcn


def add(a, b):
    return a + b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("ascend", "pto"), default="ascend")
    parser.add_argument(
        "--numel", type=int, default=1024, help="Positive multiple of 64"
    )
    args = parser.parse_args()
    tlcn.install()

    with torch.inference_mode():
        a = torch.randn(args.numel, device="npu", dtype=torch.float32)
        b = torch.randn_like(a)
        compiled_add = torch.compile(
            add,
            backend="inductor",
            options={
                "npu_backend": "tilelang",
                "tilelang_options": {"target": args.target},
            },
            dynamic=False,
            fullgraph=True,
        )
        output = compiled_add(a, b)
        torch.testing.assert_close(output.cpu(), add(a, b).cpu(), rtol=1e-5, atol=1e-6)

    print(f"PASS: target={args.target}, numel={args.numel}")


if __name__ == "__main__":
    main()
