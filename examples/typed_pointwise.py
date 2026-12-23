"""Run mixed integer and floating-point expressions on NPU.

Run: python examples/typed_pointwise.py --target ascend
"""

import argparse

import torch
import torch.nn.functional as F

import tilelang_compile_npu as tlcn


def unpack_scores(packed, scores):
    # Extract an integer field, scale it and use a boolean predicate to select.
    level = (packed >> 3) & 31
    bucket = torch.div(level, 3, rounding_mode="trunc")
    enabled = ((packed & 1) != 0) & (bucket > 0)
    return torch.where(enabled, torch.expm1(scores * bucket.float()), 0.0)


def gather_gelu(x, bits):
    columns = torch.arange(bits.shape[1], dtype=bits.dtype, device=bits.device)
    ids = (bits ^ columns) & 63
    gathered = torch.gather(x, 1, ids)
    return F.gelu(F.pad(gathered, (1, 2), value=-0.25))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("ascend", "pto"), default="ascend")
    args = parser.parse_args()
    tlcn.install()
    torch.manual_seed(42)
    cases = (
        (
            unpack_scores,
            torch.randint(256, (9, 131), dtype=torch.int32),
            torch.randn(9, 131) / 16,
        ),
        (gather_gelu, torch.randn(9, 67), torch.randint(-100, 100, (9, 131))),
    )
    with torch.inference_mode():
        for model, a, b in cases:
            compiled = torch.compile(
                model,
                dynamic=False,
                fullgraph=True,
                options={
                    "npu_backend": "tilelang",
                    "tilelang_options": {"target": args.target},
                },
            )
            actual = compiled(a.npu(), b.npu())
            torch.testing.assert_close(actual.cpu(), model(a, b), rtol=1e-5, atol=1e-6)
            print(
                f"PASS {model.__name__} target={args.target} shape={tuple(actual.shape)}"
            )


if __name__ == "__main__":
    main()
