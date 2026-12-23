"""FP32 inference with a three-layer MLP trained on synthetic data."""

import torch
from torch import nn

from benchmarks.cases import Case, Suite

BATCH_SIZE = 256


def sample_data(generator):
    centers = torch.randn(16, 64, generator=generator)
    # Draw both splits in full so weight initialization starts at the same RNG state.
    splits = []
    for count in (4096, 1024):
        targets = torch.randint(16, (count,), generator=generator)
        noise = torch.randn(count, 64, generator=generator)
        features = centers.index_select(0, targets) + noise * 1.6
        splits.append((features, targets))
    train, (features, targets) = splits
    return train, (features[:BATCH_SIZE], targets[:BATCH_SIZE])


def train_classifier(x, y):
    model = nn.Sequential(
        nn.Linear(64, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 16),
    )
    loss = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.004)
    for _ in range(3):
        for start in range(0, len(x), BATCH_SIZE):
            batch = slice(start, start + BATCH_SIZE)
            optimizer.zero_grad(set_to_none=True)
            loss(model(x[batch]), y[batch]).backward()
            optimizer.step()
    return model


def make_inputs(*, generator, device):
    _, (batch, _) = sample_data(generator)
    return (batch.to(device),)


class ClassificationCase(Case):
    def build(self, *, generator, device):
        # Workers build cases inside inference_mode. Train only on demand, on CPU.
        with torch.inference_mode(False), torch.random.fork_rng(devices=[]):
            train, (batch, _) = sample_data(generator)
            # nn.Linear initializes from the default CPU generator.
            torch.random.set_rng_state(generator.get_state())
            model = self.model(*train)
        return model.to(device).eval(), (batch.to(device),)


SUITE = Suite(
    name="classification",
    cases={
        "mlp-b256": ClassificationCase(train_classifier, make_inputs, (1e-4, 1e-4)),
    },
)
