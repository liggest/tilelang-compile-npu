"""Compile an EmbeddingBag sum or mean and reuse it with variable bag lengths."""

import argparse

import torch

import tilelang_compile_npu as tlcn


def embedding_bag(weight, indices, offsets):
    return torch.nn.functional.embedding_bag(indices, weight, offsets, mode="sum")


def embedding_bag_mean(weight, indices, offsets):
    return torch.nn.functional.embedding_bag(indices, weight, offsets)


def main():
    models = {"sum": embedding_bag, "mean": embedding_bag_mean}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("ascend", "pto"), default="ascend")
    parser.add_argument("--mode", choices=models, default="sum")
    parser.add_argument(
        "--dtype", choices=("float32", "float16", "bfloat16"), default="float32"
    )
    parser.add_argument("--width", type=int, default=13)
    args = parser.parse_args()
    if args.width < 1:
        parser.error("--width must be positive")

    tlcn.install()
    model = models[args.mode]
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
    dtype = getattr(torch, args.dtype)
    weight = torch.randn(17, args.width, generator=generator, dtype=dtype).npu()
    # In the first call the bags are [2, 2, 5], [], [1, 7] and [0, 9, 4].
    indices = torch.tensor([2, 2, 5, 1, 7, 0, 9, 4], device="npu")
    offsets = torch.tensor([0, 3, 3, 5], device="npu")
    with torch.inference_mode():
        result = compiled(weight, indices, offsets)
        torch.testing.assert_close(result, model(weight, indices, offsets))
        torch.testing.assert_close(result[1], torch.zeros_like(result[1]))
        with torch.compiler.set_stance("fail_on_recompile"):
            offsets.copy_(torch.tensor([0, 1, 4, 8], device="npu"))
            indices.copy_(indices.roll(1))
            result = compiled(weight, indices, offsets)
            torch.testing.assert_close(result, model(weight, indices, offsets))
    print(
        f"PASS embedding_bag target={args.target} mode={args.mode} "
        f"dtype={dtype} output={tuple(result.shape)}"
    )


if __name__ == "__main__":
    main()
