"""Model-shaped row fusion through torch.compile on both TileLang targets."""

import ast

import pytest
import torch
from torch._inductor import config
from torch._inductor.utils import run_and_get_code
from torch.utils._pytree import tree_map_only

import tilelang_compile_npu as tlcn

pytestmark = pytest.mark.npu


def rmsnorm_and_inverse(x, weight=None):
    value = x.float()
    inv = (value.square().mean(dim=-1, keepdim=True) + 1e-5).rsqrt()
    result = value * inv
    if weight is not None:
        result = result * weight.float()
    return result.to(x.dtype), inv


def rmsnorm(x, weight=None):
    return rmsnorm_and_inverse(x, weight)[0]


def softmax_and_exp(x):
    value = x.float()
    exp = (value - value.amax(dim=-1, keepdim=True)).exp()
    result = exp / exp.sum(dim=-1, keepdim=True)
    return result.to(x.dtype), exp


def stable_softmax(x):
    return softmax_and_exp(x)[0]


def builtin_softmax(x):
    return torch.softmax(x, dim=-1)


def builtin_log_softmax(x):
    return torch.log_softmax(x, dim=-1)


def single_kernel_source(wrapper):
    module = ast.parse(wrapper)
    kernels = [
        stmt
        for stmt in module.body
        if isinstance(stmt, ast.Assign)
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Name)
        and stmt.value.func.id == "_tlcn_compile_kernel"
    ]
    assert len(kernels) == 1, f"expected one fused TileLang kernel, got {len(kernels)}"
    (kernel,) = kernels
    (binding,) = kernel.targets
    assert isinstance(binding, ast.Name)
    call = next(
        stmt
        for stmt in ast.walk(module)
        if isinstance(stmt, ast.FunctionDef) and stmt.name == "call"
    )
    calls = [node for node in ast.walk(call) if isinstance(node, ast.Call)]
    assert (
        sum(
            isinstance(node.func, ast.Name) and node.func.id == binding.id
            for node in calls
        )
        == 1
    )
    assert not any(
        ast.unparse(node.func).startswith(("extern_kernels.", "torch.ops."))
        for node in calls
    )
    source = ast.literal_eval(kernel.value.args[0])
    assert isinstance(source, str)
    return source


def check_both_targets(
    fn, inputs, tmp_path, monkeypatch, *, equal_nan=False, npu_reference=False
):
    tlcn.install()
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))
    sources = {}
    with config.patch(force_disable_caches=True), torch.inference_mode():
        device_inputs = tuple(x.npu() for x in inputs)
        expected = (
            tree_map_only(torch.Tensor, torch.Tensor.cpu, fn(*device_inputs))
            if npu_reference
            else fn(*inputs)
        )
        for target in ("ascend", "pto"):
            compiled = torch.compile(
                fn,
                backend="inductor",
                fullgraph=True,
                dynamic=False,
                options={
                    "npu_backend": "tilelang",
                    "tilelang_options": {"target": target},
                },
            )
            actual, (wrapper,) = run_and_get_code(compiled, *device_inputs)
            (tmp_path / f"{target}_wrapper.py").write_text(wrapper)
            torch.testing.assert_close(
                tree_map_only(torch.Tensor, torch.Tensor.cpu, actual),
                expected,
                equal_nan=equal_nan,
            )
            sources[target] = single_kernel_source(wrapper)
            (tmp_path / f"{target}_kernel.py").write_text(sources[target])
    assert sources["ascend"] == sources["pto"]


def test_grouped_amax_reuses_the_token_scale(tmp_path, monkeypatch):
    def grouped_amax(x, weight, scale):
        return (x * weight * scale).abs().amax(dim=-1, keepdim=True)

    x = torch.arange(13 * 2 * 32, dtype=torch.float32).view(13, 2, 32) - 57
    weight = torch.arange(1, 65, dtype=torch.float32).view(2, 32) / 32
    scale = torch.arange(1, 14, dtype=torch.float32).view(13, 1, 1) / 16
    check_both_targets(grouped_amax, (x, weight, scale), tmp_path, monkeypatch)


@pytest.mark.parametrize(
    ("fn", "shape", "dtype", "weighted"),
    [
        pytest.param(
            rmsnorm, (1, 64), torch.float16, False, id="fp16-single-unweighted"
        ),
        pytest.param(rmsnorm, (13, 129), torch.bfloat16, True, id="bf16-tail-weighted"),
        pytest.param(rmsnorm, (13, 128), torch.float32, True, id="fp32-weighted"),
        pytest.param(
            rmsnorm_and_inverse, (13, 64), torch.float16, True, id="fp16-inverse-output"
        ),
        pytest.param(
            rmsnorm_and_inverse, (7, 768), torch.bfloat16, True, id="wide-bf16-inverse"
        ),
        pytest.param(rmsnorm, (13, 4096), torch.bfloat16, True, id="wide-bf16"),
    ],
)
def test_rmsnorm_fuses_the_row_and_preserves_outputs(
    fn, shape, dtype, weighted, tmp_path, monkeypatch
):
    generator = torch.Generator().manual_seed(123)
    x = (
        torch.randn(shape, generator=generator)
        * torch.linspace(0.125, 2.0, shape[0])[:, None]
    )
    if shape[0] > 1:
        x[0].zero_()  # Check epsilon and an observable inverse RMS for a zero row.
    x[:, -1] += x[:, 0]  # Vary the last valid lane across rows.
    inputs = (x.to(dtype),)
    if weighted:
        weight = torch.linspace(0.125, 1.75, shape[1]).to(dtype)
        inputs += (weight,)
    check_both_targets(fn, inputs, tmp_path, monkeypatch)


@pytest.mark.parametrize(
    ("fn", "shape", "dtype"),
    [
        pytest.param(stable_softmax, (13, 128), torch.float16, id="fp16"),
        pytest.param(stable_softmax, (1, 129), torch.bfloat16, id="bf16-single-tail"),
        pytest.param(stable_softmax, (13, 129), torch.float32, id="fp32-tail"),
        pytest.param(softmax_and_exp, (13, 129), torch.bfloat16, id="bf16-exp-output"),
        pytest.param(builtin_softmax, (1, 64), torch.float16, id="fp16-builtin"),
        pytest.param(builtin_log_softmax, (7, 129), torch.float32, id="log-softmax"),
        pytest.param(builtin_softmax, (7, 768), torch.float32, id="wide-768"),
        pytest.param(stable_softmax, (7, 1024), torch.float32, id="wide-1024"),
        pytest.param(softmax_and_exp, (7, 4096), torch.float32, id="wide-exp-output"),
        pytest.param(builtin_log_softmax, (7, 1025), torch.float32, id="wide-tail"),
    ],
)
def test_softmax_fuses_the_row_and_preserves_outputs(
    fn, shape, dtype, tmp_path, monkeypatch
):
    generator = torch.Generator().manual_seed(123)
    x = torch.randn(shape, generator=generator)
    offsets = torch.where(torch.arange(shape[0]) % 2 == 0, 96.0, -96.0)
    x += offsets[:, None]  # Direct FP32 exp would overflow or underflow.
    x[:, -1] = x[:, :-1].amax(-1) + 2.0  # Put the row maximum in the tail lane.
    check_both_targets(fn, (x.to(dtype),), tmp_path, monkeypatch)


@pytest.mark.parametrize("width", [2, 129, 257])
def test_amin_with_positive_values_and_nonfinite_tail(width, tmp_path, monkeypatch):
    x = torch.linspace(1.0, 2.0, width).repeat(5, 1)
    x[0, -1] = torch.nan
    x[1, -1] = -torch.inf
    x[2].fill_(torch.inf)
    x[3, -1] = 0.125
    check_both_targets(
        lambda t: t.amin(-1), (x,), tmp_path, monkeypatch, equal_nan=True
    )


def test_softmax_nonfinite_rows_match_eager(tmp_path, monkeypatch):
    x = torch.linspace(-4.0, 4.0, 129).repeat(4, 1)
    x[0, -1] = torch.nan
    x[1, -1] = torch.inf
    x[2].fill_(-torch.inf)
    x[3, -1] = -torch.inf
    expected = stable_softmax(x)
    assert torch.isnan(expected[:3]).all()
    assert torch.isfinite(expected[3]).all()
    assert expected[3, -1] == 0
    torch.testing.assert_close(expected[3].sum(), torch.tensor(1.0))
    check_both_targets(stable_softmax, (x,), tmp_path, monkeypatch, equal_nan=True)


def test_masked_row_sum(tmp_path, monkeypatch):
    def fn(x, mask):
        return torch.where(mask, x, 0.0).sum(dim=-1)

    x = torch.arange(7 * 129, dtype=torch.float32).view(7, 129)
    check_both_targets(fn, (x, x.remainder(3) == 0), tmp_path, monkeypatch)


@pytest.mark.parametrize(
    "width,dtype",
    [
        (3, torch.float32),
        (257, torch.float32),
        (768, torch.float16),
        (768, torch.bfloat16),
        (4096, torch.float32),
    ],
)
def test_layer_norm_affine_and_both_statistics(width, dtype, tmp_path, monkeypatch):
    def fn(x, weight, bias):
        return torch.native_layer_norm(x, (width,), weight, bias, 1e-5)

    rng = torch.Generator().manual_seed(33)
    x = torch.randn((2, 7, width), generator=rng, dtype=dtype)
    x[0, 0].fill_(2)
    weight = torch.linspace(0.75, 1.25, width, dtype=dtype)
    bias = torch.linspace(-0.5, 0.5, width, dtype=dtype)
    # NPU eager saves FP32 mean and rstd for half inputs. CPU uses the input dtype.
    check_both_targets(fn, (x, weight, bias), tmp_path, monkeypatch, npu_reference=True)


@pytest.mark.parametrize("correction", [0, 1])
def test_variance_and_mean(correction, tmp_path, monkeypatch):
    def fn(x):
        return torch.var_mean(x, dim=-1, correction=correction)

    # The differences are small relative to the mean. E[x²] - E[x]² would
    # lose precision here, while the centered second pass preserves them.
    x = 1024 + torch.arange(7 * 768).reshape(7, 768).remainder(7).float() / 8
    check_both_targets(fn, (x,), tmp_path, monkeypatch)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_variance_only_returns_the_input_dtype(dtype, tmp_path, monkeypatch):
    def fn(x):
        return torch.var(x, dim=1, keepdim=True)

    x = torch.randn(7, 769, generator=torch.Generator().manual_seed(15))
    check_both_targets(fn, (x.to(dtype),), tmp_path, monkeypatch)
