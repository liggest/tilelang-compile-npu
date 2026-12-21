"""Explore horizontal fusion of independent branches that share an input."""

import argparse

import torch

import tilelang_compile_npu as tlcn


def affine_branches(x, bias, weight):
    shifted = x + bias
    scaled = x * weight
    return shifted, torch.relu(shifted), scaled, scaled.square()


def row_stats(x, b):
    # On a square input the same vector can index columns and rows.
    return (x + b).sum(-1), (x * b[:, None]).amax(-1), x.amin(-1)


def weighted_stats(x, bias, weight):
    return torch.relu(x * weight), (x + bias).sum(-1)


def make_case(op, width):
    generator = torch.Generator().manual_seed(42)

    def values(*shape):
        # Binary fractions keep the row sums exact across reduction orders.
        return torch.randint(-32, 33, shape, generator=generator).float() / 16

    rows = width if op == "row-stats" else 1024
    x, bias = values(rows, width), values(width)
    if op == "row-stats":
        return row_stats, (x, bias)
    model = affine_branches if op == "affine" else weighted_stats
    return model, (x, bias, values(width))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--op",
        choices=("affine", "row-stats", "weighted-stats"),
        required=True,
    )
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--target", choices=("ascend", "pto"), default="ascend")
    args = parser.parse_args()
    if args.width < 1:
        parser.error("--width must be positive")
    if args.op in ("row-stats", "weighted-stats") and not 2 <= args.width <= 4096:
        parser.error("the statistics examples require --width between 2 and 4096")

    tlcn.install()
    model, inputs = make_case(args.op, args.width)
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
    with torch.inference_mode():
        expected = model(*inputs)
        output = compiled(*(value.npu() for value in inputs))
        torch.testing.assert_close(output, expected, check_device=False, rtol=0, atol=0)

    print(
        f"PASS {args.op} target={args.target} input={tuple(inputs[0].shape)} "
        f"outputs={[tuple(t.shape) for t in output]}"
    )


if __name__ == "__main__":
    main()
