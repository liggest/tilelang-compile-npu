"""Benchmark workloads for model functions imported from examples/."""

from functools import partial

from benchmarks.cases import Case, Suite, normal_inputs

FP32_TOLERANCE = (1e-5, 1e-6)


def pointwise_inputs(width, *, generator, device):
    import torch

    shape = (2, 3, width)
    inputs = normal_inputs(shape, shape, (width,))(generator=generator, device=device)
    return (*inputs, torch.tensor(0.25, dtype=torch.float32, device=device))


def phase_inputs(*, generator, device):
    import torch

    angles = torch.randn(262145, generator=generator) * 720
    return (angles.to(device),)


def masked_sqrt_inputs(*, generator, device):
    import torch

    x = torch.randn((2, 3, 65), generator=generator)
    x[0, 0, 0] = torch.inf
    x[0, 1, 0] = torch.nan
    enabled = torch.rand(x.shape, generator=generator) > 0.25
    return x.to(device), enabled.to(device)


def unpack_inputs(*, generator, device):
    import torch

    shape = (256, 1021)
    packed = torch.randint(256, shape, dtype=torch.int32, generator=generator)
    scores = torch.randn(shape, generator=generator) / 16
    return packed.to(device), scores.to(device)


def gather_inputs(*, generator, device):
    import torch

    x = torch.randn((256, 67), generator=generator)
    bits = torch.randint(-100, 100, (256, 1021), generator=generator)
    return x.to(device), bits.to(device)


def binary_fraction_inputs(*shapes):
    # Match the examples and keep sums exact across different reduction orders.
    def make_inputs(*, generator, device):
        import torch

        return tuple(
            (torch.randint(-32, 33, shape, generator=generator).float() / 16).to(device)
            for shape in shapes
        )

    return make_inputs


def embedding_bag_inputs(width, dtype, *, generator, device):
    import torch

    weight = torch.randn((17, width), generator=generator, dtype=getattr(torch, dtype))
    # Match the example's repeated index and empty second bag.
    indices = torch.tensor([2, 2, 5, 1, 7, 0, 9, 4])
    offsets = torch.tensor([0, 3, 3, 5])
    return weight.to(device), indices.to(device), offsets.to(device)


def row_inputs(rows, dtype, *, generator, device, width=129, weighted=False):
    import torch

    dtype = getattr(torch, dtype)
    x = torch.randn((rows, width), generator=generator, dtype=dtype).to(device)
    if weighted:
        return (x, torch.linspace(0.5, 1.5, width, dtype=dtype).to(device))
    return (x,)


def outlier_inputs(*, generator, device):
    import torch

    x = torch.randn((225, 65), generator=generator).clamp_(-6, 6)
    x[::3, -1] = -7
    x[1::3, 0] = 7
    return (x.to(device),)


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
        "silu": Case(
            "examples.pointwise:silu", normal_inputs((2, 3, 1024)), FP32_TOLERANCE
        ),
        "quick-gelu": Case(
            "examples.pointwise:quick_gelu",
            normal_inputs((1, 50, 3072)),
            FP32_TOLERANCE,
        ),
        "fake-quant": Case(
            "examples.pointwise:fake_quant", normal_inputs((1048576,)), (0, 0)
        ),
        "wrap-phase": Case("examples.pointwise:wrap_phase", phase_inputs, (0, 0)),
        "masked-sqrt": Case(
            "examples.pointwise:masked_sqrt", masked_sqrt_inputs, FP32_TOLERANCE
        ),
        "unpack-scores": Case(
            "examples.mixed_type:unpack_scores", unpack_inputs, FP32_TOLERANCE
        ),
        "gather-gelu": Case(
            "examples.mixed_type:gather_gelu", gather_inputs, FP32_TOLERANCE
        ),
        "flatten": Case(
            "examples.pointwise:flatten_with_features",
            binary_fraction_inputs((1024, 129), (129,), (1024 * 129,)),
            (0, 0),
        ),
        "flatten-only": Case(
            "examples.pointwise:flatten_only",
            binary_fraction_inputs((1024, 129), (129,), (1024 * 129,)),
            (0, 0),
        ),
        "row-amin": Case(
            "examples.rowwise:row_min", partial(row_inputs, 13, "float32", width=3)
        ),
        "row-sum": Case("examples.rowwise:row_sum", partial(row_inputs, 13, "float32")),
        "top1": Case(
            "examples.rowwise:top1",
            partial(row_inputs, 4096, "float32", width=256),
            (0, 0),
        ),
        "has-outlier": Case("examples.rowwise:has_outlier", outlier_inputs, (0, 0)),
        "layer-norm": Case(
            "examples.rowwise:layer_norm", normal_inputs((1, 50, 768), (768,), (768,))
        ),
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
        "softmax-stats": Case(
            "examples.rowwise:softmax_with_stats",
            partial(row_inputs, 13, "float32", width=32769),
        ),
        "log-softmax": Case(
            "examples.rowwise:log_softmax", partial(row_inputs, 13, "float32")
        ),
        "transpose": Case(
            "examples.transpose:transpose",
            normal_inputs((8, 128, 64), dtype="bfloat16"),
            (0, 0),
        ),
        "merge-heads": Case(
            "examples.transpose:merge_heads",
            normal_inputs((2, 8, 128, 64), dtype="bfloat16"),
            (0, 0),
        ),
        "horizontal-affine": Case(
            "examples.horizontal_fusion:affine_branches",
            binary_fraction_inputs((1024, 128), (128,), (128,)),
            (0, 0),
        ),
        "horizontal-row-stats": Case(
            "examples.horizontal_fusion:row_stats",
            binary_fraction_inputs((129, 129), (129,)),
            (0, 0),
        ),
        "horizontal-weighted-stats": Case(
            "examples.horizontal_fusion:weighted_stats",
            binary_fraction_inputs((1024, 128), (128,), (128,)),
            (0, 0),
        ),
        **{
            f"embedding-bag-{mode}-{label}": Case(
                f"examples.embedding_bag:{model}",
                partial(embedding_bag_inputs, width, dtype),
            )
            for mode, model in (
                ("sum", "embedding_bag"),
                ("mean", "embedding_bag_mean"),
            )
            for label, dtype, width in (
                ("fp32", "float32", 13),
                ("fp16", "float16", 13),
                ("bf16", "bfloat16", 65),
            )
        },
        "matmul": Case(
            "examples.matmul:matmul", normal_inputs((8, 64), (32, 64), dtype="bfloat16")
        ),
        "matmul-k257": Case(
            "examples.matmul:matmul",
            normal_inputs((8, 257), (32, 257), dtype="bfloat16"),
        ),
        "bmm": Case(
            "examples.matmul:batched_matmul",
            normal_inputs((3, 8, 63), (3, 32, 63), dtype="bfloat16"),
        ),
        "bmm-fp32": Case(
            "examples.matmul:batched_matmul", normal_inputs((3, 8, 63), (3, 32, 63))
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
        "group-amax": Case("examples.rowwise:group_amax", group_amax_inputs, (0, 0)),
        "rms-scaled-linear": Case(
            "examples.linear:rms_scaled_linear",
            rms_linear_inputs,
            (2e-5, 2e-6),
        ),
        "fp8-linear": Case("examples.linear:fp8_linear", fp8_linear_inputs, (0, 0)),
        "custom-op": Case(
            "examples.aclgraph:sine_relu",
            normal_inputs((4096,), (4096,)),
            FP32_TOLERANCE,
        ),
    },
)
