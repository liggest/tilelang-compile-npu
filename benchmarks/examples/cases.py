"""Benchmark workloads for model functions imported from examples/."""

from functools import partial

from benchmarks.cases import Case, Suite, normal_inputs

FP32_TOLERANCE = (1e-5, 1e-6)


def pointwise_inputs(width, *, generator, device):
    import torch

    shape = (2, 3, width)
    inputs = normal_inputs(shape, shape, (width,))(generator=generator, device=device)
    return (*inputs, torch.tensor(0.25, dtype=torch.float32, device=device))


def row_inputs(rows, dtype, *, generator, device, weighted=False):
    import torch

    width = 129
    dtype = getattr(torch, dtype)
    x = torch.randn((rows, width), generator=generator, dtype=dtype).to(device)
    if weighted:
        return (x, torch.linspace(0.5, 1.5, width, dtype=dtype).to(device))
    return (x,)


def matmul_bias_inputs(m, n, k, *, generator, device):
    import torch

    inputs = normal_inputs((m, k), (n, k), dtype="bfloat16")(
        generator=generator, device=device
    )
    bias = torch.linspace(-1, 1, n, dtype=torch.float32)
    return (*inputs, bias.to(device=device, dtype=torch.bfloat16))


def scaled_inputs(*, generator, device):
    import torch

    inputs = normal_inputs((48, 96), (48, 96), dtype="bfloat16")(
        generator=generator, device=device
    )
    scale = torch.linspace(0.5, 1.5, 96, dtype=torch.float32)
    return (
        *inputs,
        scale.to(device=device, dtype=torch.bfloat16),
        scale.flip(0).to(device=device, dtype=torch.bfloat16),
    )


def scaled_residual_inputs(*, generator, device):
    import torch

    x = torch.randint(-4, 5, (64, 96), generator=generator).float() / 8
    weight = torch.randint(-4, 5, (64, 96), generator=generator).float() / 8
    scale = torch.arange(4, 12, dtype=torch.float32).repeat(12) / 8
    row_scale = torch.tensor([0.5, 1.0, 2.0, 1.0]).repeat(16).view(64, 1)
    residual = torch.randint(-4, 5, (64, 64), generator=generator).float() / 8
    return tuple(
        value.to(device=device, dtype=torch.bfloat16)
        for value in (x, weight, scale, row_scale, residual)
    )


def group_amax_inputs(*, generator, device):
    import torch

    x = torch.arange(13 * 2 * 32, dtype=torch.float32).view(13, 2, 32) - 57
    weight = torch.arange(1, 65, dtype=torch.float32).view(2, 32) / 32
    scale = torch.arange(1, 14, dtype=torch.float32).view(13, 1, 1) / 16
    return tuple(value.to(device) for value in (x, weight, scale))


def rms_linear_inputs(*, generator, device):
    import torch

    x = torch.randn((1, 13, 4, 64), generator=generator).bfloat16()
    weight = torch.randn((24, 256), generator=generator) * 0.0625
    return x.to(device), weight.to(device)


def fp8_linear_inputs(*, generator, device):
    import torch

    x = torch.randn((1, 13, 64), generator=generator).to(device)
    weight = torch.randn((64, 64), generator=generator).to(torch.float8_e4m3fn)
    scale = torch.tensor([[120, 122], [124, 121]], dtype=torch.uint8)
    return (
        x,
        weight.view(torch.uint8).to(device).view(torch.float8_e4m3fn),
        scale.to(device).view(torch.float8_e8m0fnu),
    )


SUITE = Suite(
    name="examples",
    cases={
        **{
            name: Case(
                "examples.minimal_add:add",
                normal_inputs((length,), (length,)),
                FP32_TOLERANCE,
            )
            for name, length in (("add", 1024), ("add-tail", 1025), ("add-1m", 1048576))
        },
        "pointwise": Case(
            "examples.pointwise:pointwise",
            partial(pointwise_inputs, 65),
            FP32_TOLERANCE,
        ),
        "row-sum": Case("examples.rowwise:row_sum", partial(row_inputs, 13, "float32")),
        "rmsnorm": Case(
            "examples.rowwise:rmsnorm",
            partial(row_inputs, 13, "bfloat16", weighted=True),
        ),
        "rmsnorm-many-rows": Case(
            "examples.rowwise:rmsnorm",
            partial(row_inputs, 1024, "bfloat16", weighted=True),
        ),
        "softmax": Case(
            "examples.rowwise:stable_softmax", partial(row_inputs, 13, "float16")
        ),
        "matmul": Case(
            "examples.matmul:matmul", normal_inputs((8, 64), (32, 64), dtype="bfloat16")
        ),
        "matmul-bias-relu": Case(
            "examples.matmul_fusion:bias_relu", partial(matmul_bias_inputs, 32, 32, 96)
        ),
        "matmul-scaled": Case("examples.matmul_fusion:scaled", scaled_inputs),
        "matmul-scaled-residual-relu": Case(
            "examples.matmul_fusion:scaled_residual_relu", scaled_residual_inputs
        ),
        "addmm": Case(
            "examples.matmul_fusion:addmm", partial(matmul_bias_inputs, 13, 64, 64)
        ),
        "group-amax": Case(
            "examples.reductions_and_linear:group_amax", group_amax_inputs, (0, 0)
        ),
        "rms-scaled-linear": Case(
            "examples.reductions_and_linear:rms_scaled_linear",
            rms_linear_inputs,
            (2e-5, 2e-6),
        ),
        "fp8-linear": Case(
            "examples.reductions_and_linear:fp8_linear", fp8_linear_inputs, (0, 0)
        ),
    },
)
