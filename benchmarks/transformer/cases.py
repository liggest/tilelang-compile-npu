"""Single-layer Transformer cases with fixed weights and generated inputs."""

from functools import partial

import torch

from benchmarks.cases import Case, Suite, normal_inputs

from .clip import CLIPEncoderLayer
from .qwen3 import Qwen3DecoderLayer, prefill_inputs


def layer_case(layer, make_inputs, *, dtype=torch.float32):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        model = layer().to(dtype=dtype)
    if dtype == torch.bfloat16:
        return Case(
            model,
            make_inputs,
            tolerance=(0, 0),
            compile_options={"emulate_precision_casts": True},
        )
    return Case(model, make_inputs, tolerance=(1e-5, 1e-5))


def qwen3_case(dtype):
    return layer_case(
        Qwen3DecoderLayer, partial(prefill_inputs, 128, dtype=dtype), dtype=dtype
    )


SUITE = Suite(
    name="transformer",
    cases={
        "clip-vit-b32": layer_case(CLIPEncoderLayer, normal_inputs((1, 50, 768))),
        "qwen3-0_6b-prefill": qwen3_case(torch.float32),
        "qwen3-0_6b-prefill-bf16": qwen3_case(torch.bfloat16),
    },
)
