"""Single-device DLRM inference with fixed-size dense and sparse inputs."""

from functools import partial

import torch
from torch.utils._pytree import tree_map

from benchmarks.cases import Case, Suite

from .dlrm_model import build_model, make_random_batch

BATCH_SIZE = 256
INDICES_PER_LOOKUP = 5
MODEL_SEED = 0


def make_inputs(table_sizes, dense_features, *, generator, device):
    inputs = make_random_batch(
        BATCH_SIZE,
        dense_features,
        table_sizes,
        INDICES_PER_LOOKUP,
        "cpu",
        generator=generator,
    )
    return tree_map(lambda tensor: tensor.to(device), inputs)


def dlrm_case(interaction):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(MODEL_SEED)
        model, table_sizes, dense_features = build_model(interaction)
    return Case(
        model,
        partial(make_inputs, table_sizes, dense_features),
        tolerance=(1e-5, 1e-6),
    )


SUITE = Suite(
    name="dlrm",
    cases={"dot-b256": dlrm_case("dot"), "cat-b256": dlrm_case("cat")},
)
