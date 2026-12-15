"""Compile a last-axis reduction, RMSNorm, softmax or log-softmax on NPU."""

import argparse

import torch

import tilelang_compile_npu as tlcn


def row_sum(x):
    return x.float().sum(dim=-1)


def row_min(x):
    return x.float().amin(dim=-1)


def log_softmax(x):
    return torch.log_softmax(x.float(), dim=-1).to(x.dtype)


def rmsnorm(x, weight):
    wide = x.float()
    inverse_rms = (wide.square().mean(dim=-1, keepdim=True) + 1e-5).rsqrt()
    return (wide * inverse_rms * weight.float()).to(x.dtype)


def stable_softmax(x):
    wide = x.float()
    numerators = (wide - wide.amax(dim=-1, keepdim=True)).exp()
    return (numerators / numerators.sum(dim=-1, keepdim=True)).to(x.dtype)


def main():
    models = {
        "sum": row_sum,
        "amin": row_min,
        "rmsnorm": rmsnorm,
        "softmax": stable_softmax,
        "log-softmax": log_softmax,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", choices=models, required=True)
    parser.add_argument("--target", choices=("ascend", "pto"), default="ascend")
    parser.add_argument(
        "--dtype", choices=("float32", "float16", "bfloat16"), default="float32"
    )
    parser.add_argument("--rows", type=int, default=13)
    parser.add_argument("--width", type=int, default=129)
    args = parser.parse_args()
    if args.rows < 1 or not 2 <= args.width <= 256:
        parser.error("use positive --rows and --width between 2 and 256")

    tlcn.install()
    model = models[args.op]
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
    x = torch.randn(args.rows, args.width, generator=generator, dtype=dtype)
    inputs = (x,)
    if args.op == "rmsnorm":
        inputs += (torch.linspace(0.5, 1.5, args.width, dtype=dtype),)
    with torch.inference_mode():
        expected = model(*inputs)
        output = compiled(*(value.npu() for value in inputs))
        torch.testing.assert_close(output.cpu(), expected)

    print(f"PASS {args.op} target={args.target} shape={tuple(x.shape)} dtype={dtype}")


if __name__ == "__main__":
    main()
