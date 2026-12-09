"""Six-operation residual epilogue with broadcast bias."""

from benchmarks.cases import Case, Suite, normal_inputs


def residual_epilogue(x, residual, bias, scale):
    y = x + residual
    y = y + bias
    y = y * scale
    y = y.relu()
    return y * 0.5 + residual


def residual_inputs(*, generator, device):
    import torch

    inputs = normal_inputs((4096, 1024), (4096, 1024), (1024,))(
        generator=generator, device=device
    )
    return (*inputs, torch.tensor(0.7, dtype=torch.float32, device=device))


SUITE = Suite(
    name="residual",
    cases={
        "residual_4096x1024": Case(residual_epilogue, residual_inputs, (1e-5, 1e-6)),
    },
)
