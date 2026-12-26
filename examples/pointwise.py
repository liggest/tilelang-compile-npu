"""Compile pointwise arithmetic, broadcasting, masking and flattening on NPU.

Run: python examples/pointwise.py --target ascend --width 65
Use --target pto for PTO; positive widths need not be multiples of 64.
"""

import argparse

import torch

import tilelang_compile_npu as tlcn


def pointwise(a, b, bias, scale):
    return torch.relu((a - b) * scale + bias + 0.125)


def silu(x):
    return torch.nn.functional.silu(x)


def quick_gelu(x):
    return x * torch.sigmoid(1.702 * x)


def fake_quant(x):
    # Model a symmetric int8 grid with a scale of 1/32. Keep the output floating.
    return (x * 32).round().clamp(-127, 127) / 32


def wrap_phase(x):
    # On negative angles only remainder wraps into [0, 360).
    return x.fmod(360.0), x.remainder(360.0)


def masked_sqrt(x, enabled):
    valid = enabled & (x >= 0) & ~torch.isinf(x)
    return torch.where(valid, x, 0.0).sqrt(), valid


def flatten_with_features(x, bias, scale):
    features = x + bias
    return features, features.flatten() * scale


def flatten_only(x, bias, scale):
    return flatten_with_features(x, bias, scale)[1]


def make_case(op, width, dtype=torch.float32):
    if op in ("flatten", "flatten-only"):
        model = flatten_with_features if op == "flatten" else flatten_only
        generator = torch.Generator().manual_seed(42)

        def values(*shape):
            return torch.randint(-32, 33, shape, generator=generator).to(dtype) / 16

        x = values(1024, width)
        return model, (x, values(width), values(x.numel()))

    shape = (2, 3, width)
    if op in ("fake-quant", "wrap-phase"):
        if op == "fake-quant":
            # Include both rounding ties and values outside the grid.
            values = [-8, -2.5 / 32, -1.5 / 32, 0.5 / 32, 1.5 / 32, 8]
            model = fake_quant
        else:
            values = [-721, -360, -45, 45, 360, 721]
            model = wrap_phase
        x = torch.tensor(values, dtype=dtype).repeat(width).view(shape)
        return model, (x,)
    a = torch.randn(shape, dtype=dtype)
    if op == "quick-gelu":
        return quick_gelu, (a,)
    if op == "silu":
        return silu, (a,)
    if op == "masked-sqrt":
        a[0, 0, 0] = torch.inf
        a[0, 1, 0] = torch.nan
        enabled = torch.rand(shape) > 0.25
        return masked_sqrt, (a, enabled)
    b = torch.randn_like(a)
    bias = torch.randn(width, dtype=dtype)
    scale = torch.tensor(0.25, dtype=dtype)
    return pointwise, (a, b, bias, scale)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--op",
        choices=(
            "affine",
            "silu",
            "quick-gelu",
            "fake-quant",
            "wrap-phase",
            "masked-sqrt",
            "flatten",
            "flatten-only",
        ),
        default="affine",
    )
    parser.add_argument(
        "--dtype",
        choices=("float32", "float16", "bfloat16"),
        default="float32",
        help="Floating-point input dtype for the selected example.",
    )
    parser.add_argument("--target", choices=("ascend", "pto"), default="ascend")
    parser.add_argument("--width", type=int, default=65)
    args = parser.parse_args()
    if args.width <= 0:
        parser.error("--width must be positive")

    tlcn.install()
    model, inputs = make_case(args.op, args.width, getattr(torch, args.dtype))
    compiled = torch.compile(
        model,
        backend="inductor",
        options={
            "npu_backend": "tilelang",
            "tilelang_options": {"target": args.target},
            "emulate_precision_casts": args.dtype != "float32",
        },
        dynamic=False,
        fullgraph=True,
    )
    with torch.inference_mode():
        device_inputs = tuple(value.npu() for value in inputs)
        precise = args.dtype != "float32"
        expected = model(*(device_inputs if precise else inputs))
        output = compiled(*device_inputs)
        rtol, atol = (
            (0, 0)
            if precise
            or args.op in ("flatten", "flatten-only", "fake-quant", "wrap-phase")
            else (1e-5, 1e-6)
        )
        torch.testing.assert_close(
            output, expected, check_device=False, rtol=rtol, atol=atol
        )

    print(
        f"PASS {args.op} target={args.target} shape={tuple(inputs[0].shape)}"
        f" dtype={inputs[0].dtype}"
    )


if __name__ == "__main__":
    main()
