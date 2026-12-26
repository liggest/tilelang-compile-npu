"""Compile independent rows of last-axis reductions, RMSNorm or softmax on NPU."""

import argparse

import torch

import tilelang_compile_npu as tlcn
from tilelang_compile_npu.codegen.row import MAX_WIDTH


def row_sum(x):
    return x.float().sum(dim=-1)


def row_min(x):
    return x.float().amin(dim=-1)


def top1(logits):
    # Keep both projections of the same reduction.
    return logits.float().max(dim=-1)


def has_outlier(x):
    return (x.abs() > 6.0).any(dim=-1)


def group_amax(x, weight, token_scale):
    return (x * weight * token_scale).abs().amax(dim=-1, keepdim=True)


def log_softmax(x):
    return torch.log_softmax(x.float(), dim=-1).to(x.dtype)


def rmsnorm(x, weight):
    wide = x.float()
    inverse_rms = (wide.square().mean(dim=-1, keepdim=True) + 1e-5).rsqrt()
    return (wide * inverse_rms * weight.float()).to(x.dtype)


def layer_norm(x, weight, bias):
    return torch.nn.functional.layer_norm(x, (x.shape[-1],), weight, bias)


def softmax_with_stats(x):
    wide = x.float()
    maximum = wide.amax(dim=-1, keepdim=True)
    numerators = (wide - maximum).exp()
    denominator = numerators.sum(dim=-1, keepdim=True)
    return (numerators / denominator).to(x.dtype), maximum, denominator


def stable_softmax(x):
    return softmax_with_stats(x)[0]


def make_inputs(op, rows, width, dtype):
    if op == "group-amax":
        # Each token shares one scale across two independently reduced rows.
        x = torch.arange(rows * 2 * width, dtype=dtype).view(rows, 2, width) - 57
        weight = torch.arange(1, 2 * width + 1, dtype=dtype).view(2, width) / 32
        token_scale = torch.arange(1, rows + 1, dtype=dtype).view(rows, 1, 1) / 16
        return x, weight, token_scale

    generator = torch.Generator().manual_seed(42)
    shape = (rows, width)
    if op in ("top1", "has-outlier"):
        x = torch.randint(-16, 17, shape, generator=generator).to(dtype) / 4
        # Last-column winners exercise the tail. For top1 a tie selects index 0.
        x[::2, -1] = 8
        if op == "top1":
            x[::4, 0] = 8
        return (x,)
    if op == "sum":
        # Exact binary fractions avoid cancellation noise on very wide rows.
        x = torch.randint(-32, 33, shape, generator=generator).to(dtype) / 16
    else:
        x = torch.randn(shape, generator=generator, dtype=dtype)
    if op in ("rmsnorm", "layer-norm"):
        weight = torch.linspace(0.5, 1.5, width, dtype=dtype)
        if op == "layer-norm":
            return x, weight, torch.linspace(-0.25, 0.25, width, dtype=dtype)
        return x, weight
    return (x,)


def main():
    models = {
        "sum": row_sum,
        "amin": row_min,
        "top1": top1,
        "has-outlier": has_outlier,
        "group-amax": group_amax,
        "rmsnorm": rmsnorm,
        "layer-norm": layer_norm,
        "softmax": stable_softmax,
        "softmax-stats": softmax_with_stats,
        "log-softmax": log_softmax,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", choices=models, required=True)
    parser.add_argument("--target", choices=("ascend", "pto"), default="ascend")
    parser.add_argument(
        "--dtype", choices=("float32", "float16", "bfloat16"), default="float32"
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=13,
        help="Token count for group-amax, row count otherwise",
    )
    parser.add_argument(
        "--width", type=int, help="Default: 32 for group-amax, 129 otherwise"
    )
    args = parser.parse_args()
    if args.width is None:
        args.width = 32 if args.op == "group-amax" else 129
    if args.op == "group-amax" and args.dtype != "float32":
        parser.error("group-amax requires --dtype float32")
    if args.rows < 1 or args.width < 2:
        parser.error("use positive --rows and --width of at least 2")
    if args.width > MAX_WIDTH and (
        args.dtype != "float32"
        or args.op in ("group-amax", "rmsnorm", "layer-norm", "log-softmax")
    ):
        parser.error(
            "above 4096 columns use FP32 sum, amin, top1, has-outlier, softmax or softmax-stats"
        )

    tlcn.install()
    model = models[args.op]
    precise_norm = args.op == "layer-norm" and args.dtype != "float32"
    compiled = torch.compile(
        model,
        backend="inductor",
        options={
            "npu_backend": "tilelang",
            "tilelang_options": {"target": args.target},
            "emulate_precision_casts": precise_norm,
        },
        fullgraph=True,
        dynamic=False,
    )

    dtype = getattr(torch, args.dtype)
    inputs = make_inputs(args.op, args.rows, args.width, dtype)
    with torch.inference_mode():
        device_inputs = tuple(value.npu() for value in inputs)
        expected = model(*(device_inputs if precise_norm else inputs))
        output = compiled(*device_inputs)
        if args.op in ("top1", "has-outlier"):
            torch.testing.assert_close(
                output, expected, check_device=False, rtol=0, atol=0
            )
        elif precise_norm:
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
        elif args.op == "group-amax":
            torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
        else:
            torch.testing.assert_close(output, expected, check_device=False)

    print(
        f"PASS {args.op} target={args.target} shape={tuple(inputs[0].shape)} dtype={dtype}"
    )


if __name__ == "__main__":
    main()
