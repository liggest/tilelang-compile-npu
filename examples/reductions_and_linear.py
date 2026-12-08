"""Compile grouped reductions, RMS-scaled linear layers, and FP8 weight decoding."""

import argparse

import torch
import torch.nn.functional as F

import tilelang_compile_npu as tlcn


def group_amax(x, weight, token_scale):
    return (x * weight * token_scale).abs().amax(dim=-1, keepdim=True)


def rms_scaled_linear(x, weight):
    flat = x.flatten(2).float()
    inverse_rms = (flat.square().mean(dim=-1, keepdim=True) + 1e-20).rsqrt()
    return F.linear(flat, weight) * inverse_rms


def fp8_linear(x, weight, encoded_scale):
    scale = (encoded_scale.view(torch.uint8).float() - 127).exp2()
    scale = scale.repeat_interleave(32, dim=0).repeat_interleave(32, dim=1)
    decoded = weight.float() * scale
    return F.linear(x, decoded).bfloat16()


def make_case(name):
    generator = torch.Generator().manual_seed(42)
    if name == "group-amax":
        x = torch.arange(13 * 2 * 32, dtype=torch.float32).view(13, 2, 32) - 57
        weight = torch.arange(1, 65, dtype=torch.float32).view(2, 32) / 32
        token_scale = torch.arange(1, 14, dtype=torch.float32).view(13, 1, 1) / 16
        return group_amax, (x.npu(), weight.npu(), token_scale.npu())
    if name == "rms-scaled-linear":
        x = torch.randn(1, 13, 4, 64, generator=generator).bfloat16().npu()
        weight = (torch.randn(24, 256, generator=generator) * 0.0625).npu()
        return rms_scaled_linear, (x, weight)

    x = torch.randn(1, 13, 64, generator=generator).npu()
    weight = torch.randn(64, 64, generator=generator).to(torch.float8_e4m3fn)
    weight = weight.view(torch.uint8).npu().view(torch.float8_e4m3fn)
    # Each E8M0 exponent byte supplies the scale for one 32 × 32 block.
    encoded_scale = torch.tensor([[120, 122], [124, 121]], dtype=torch.uint8)
    encoded_scale = encoded_scale.npu().view(torch.float8_e8m0fnu)
    return fp8_linear, (x, weight, encoded_scale)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--op", choices=("group-amax", "rms-scaled-linear", "fp8-linear"), required=True
    )
    parser.add_argument("--target", choices=("ascend", "pto"), default="ascend")
    args = parser.parse_args()

    tlcn.install()
    with torch.inference_mode():
        op, inputs = make_case(args.op)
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
        expected = op(*inputs)
        output = compiled(*inputs)
        rtol, atol = (2e-5, 2e-6) if args.op == "rms-scaled-linear" else (0, 0)
        torch.testing.assert_close(output.cpu(), expected.cpu(), rtol=rtol, atol=atol)

    print(
        f"PASS {args.op} target={args.target} output={tuple(output.shape)} "
        f"dtype={output.dtype}"
    )


if __name__ == "__main__":
    main()
