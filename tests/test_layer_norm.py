"""Check the precision-preserving LayerNorm template and its native boundary."""

from math import prod
from types import SimpleNamespace

import pytest
import torch
from torch._inductor import config, ir
from torch._inductor.utils import run_and_get_code
from torch._inductor.virtualized import V

import tilelang_compile_npu as tlcn
from tilelang_compile_npu.codegen.layer_norm import layer_norm_source
from tilelang_compile_npu.lowering.layer_norm import (
    _decompose_layer_norm,
    _try_layer_norm,
)


def test_missing_layer_norm_decomposition_is_restored_only_for_tilelang(monkeypatch):
    from torch._inductor import decomposition

    x = SimpleNamespace(device=torch.device("npu"), dtype=torch.float32)
    args = (x, [64], None, None, 1e-5)
    monkeypatch.setattr(decomposition, "_native_layer_norm", lambda *args: "decomposed")
    monkeypatch.setenv("TORCHINDUCTOR_NPU_BACKEND", "tilelang")
    with config.patch(emulate_precision_casts=True):
        assert _decompose_layer_norm(*args, original=None) == "decomposed"
        x.dtype = torch.float16
        assert _decompose_layer_norm(*args, original=None) is NotImplemented
    monkeypatch.setenv("TORCHINDUCTOR_NPU_BACKEND", "default")
    x.dtype = torch.float32
    assert _decompose_layer_norm(*args, original=None) is NotImplemented


def test_layer_norm_requires_a_supported_dense_suffix():
    graph = SimpleNamespace(is_inference=True, graph_input_storage_offsets={})
    device = torch.device("npu")

    def tensor(shape, *, dtype=torch.float16, stride=None, offset=0):
        layout = ir.FixedLayout(device, dtype, shape, stride=stride, offset=offset)
        return ir.TensorBox.create(ir.InputBuffer(name="x", layout=layout))

    x = tensor([4, 64])
    with V.set_graph_handler(graph), config.patch(emulate_precision_casts=True):
        for value, shape, weight, eps in (
            (tensor([4, 0]), [0], None, 1e-5),
            (tensor([4, 4097]), [4097], None, 1e-5),
            (tensor([0, 64]), [64], None, 1e-5),
            (tensor([4, 64], stride=[1, 4]), [64], None, 1e-5),
            (tensor([4, 64], offset=1), [64], None, 1e-5),
            (tensor([4, 64], dtype=torch.float32), [64], None, 1e-5),
            (x, [4], None, 1e-5),
            (x, [64], tensor([64], dtype=torch.bfloat16), 1e-5),
            (x, [64], tensor([32]), 1e-5),
            (x, [64], None, float("nan")),
            (x, [64], None, -1.0),
        ):
            assert _try_layer_norm(value, shape, weight, None, eps) is None
        graph.graph_input_storage_offsets["x"] = 64
        assert _try_layer_norm(x, [64], None, None, 1e-5) is None
        graph.graph_input_storage_offsets.clear()
        graph.is_inference = False
        assert _try_layer_norm(x, [64], None, None, 1e-5) is None
    with config.patch(emulate_precision_casts=False):
        assert _try_layer_norm(x, [64], None, None, 1e-5) is None


@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_layer_norm_lowers_offline(target, tmp_path, monkeypatch):
    from tilelang.engine.lower import lower
    from torch._inductor.codecache import PyCodeCache

    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    source = layer_norm_source(
        (2, 7, 769),
        (769,),
        torch.float16,
        {"weight": torch.float16, "bias": torch.float16},
        1e-5,
        ("output", "mean", "rstd"),
        8,
    )
    artifact = lower(
        PyCodeCache.load(source).main,
        target=target,
        enable_host_codegen=False,
        enable_device_compile=False,
    )
    assert "vcadd" in artifact.kernel_source
    assert "vmula" in artifact.kernel_source


def _run(fn, target, *args):
    tlcn.install()
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        expected = fn(*args)
        compiled = torch.compile(
            fn,
            fullgraph=True,
            dynamic=False,
            options={
                "npu_backend": "tilelang",
                "tilelang_options": {"target": target},
                "emulate_precision_casts": True,
            },
        )
        actual, (wrapper,) = run_and_get_code(compiled, *args)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
        return wrapper


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    "shape,norm,dtype,affine,eps",
    [
        ((13, 1), (1,), torch.float16, "both", 1e-5),
        ((13, 3), (3,), torch.bfloat16, "none", 0.0),
        ((2, 13, 7, 12), (7, 12), torch.float16, "none", 1e-5),
        ((13, 129), (129,), torch.bfloat16, "fp32", 1e-6),
        ((13, 257), (257,), torch.float16, "bias", 1e-5),
        ((1, 50, 768), (768,), torch.float16, "both", 1e-5),
        ((1, 50, 768), (768,), torch.bfloat16, "both", 1e-5),
        ((113, 4096), (4096,), torch.bfloat16, "weight", 1e-5),
    ],
)
def test_layer_norm_matches_all_three_npu_outputs(
    target, shape, norm, dtype, affine, eps
):
    def fn(x, weight, bias):
        return torch.native_layer_norm(x, norm, weight, bias, eps)

    rng = torch.Generator().manual_seed(33)
    x = torch.randn(shape, generator=rng).to(dtype)
    flat = x.view(-1, prod(norm))
    flat[0].zero_()
    flat[1].fill_(3.125)
    flat[2, 0] = torch.nan
    flat[3, -1] = torch.inf
    flat[4, 0] = -torch.inf
    flat[5, 0] = torch.finfo(dtype).max
    flat[6].fill_(torch.finfo(dtype).max)
    flat[7] = torch.arange(prod(norm)).remainder(3) * 0.5 + 1024

    if eps == 0:
        # Tiny, nonzero variance tests pre-scaling before register padding.
        flat[8].zero_()
        flat[8, :2] = torch.tensor([2.0**-73, -(2.0**-73)])

    def parameter():
        dt = torch.float32 if affine == "fp32" else dtype
        return torch.randn(norm, generator=rng).to(dt).npu()

    weight = parameter() if affine in ("both", "weight", "fp32") else None
    bias = parameter() if affine in ("both", "bias", "fp32") else None
    wrapper = _run(fn, target, x.npu(), weight, bias)
    assert wrapper.count("# TileLang compute: layer_norm") == 1
    assert "torch.ops.aten.native_layer_norm.default(" not in wrapper


@pytest.mark.npu
@pytest.mark.parametrize("index", [0, 1, 2])
def test_layer_norm_only_writes_live_results(index):
    def fn(x):
        return torch.native_layer_norm(x[:, 0], (768,), None, None, 1e-5)[index]

    x = torch.randn(1, 50, 768, dtype=torch.bfloat16).npu()
    wrapper = _run(fn, "ascend", x)
    assert wrapper.count("# TileLang compute: layer_norm") == 1
    assert ("output_flat[" in wrapper) == (index == 0)
    assert ("mean_flat[" in wrapper) == (index == 1)
    assert ("rstd_flat[" in wrapper) == (index == 2)


@pytest.mark.npu
def test_layer_norm_falls_back_for_noncontiguous_rows():
    def fn(x):
        return torch.native_layer_norm(x, (128,), None, None, 1e-5)

    x = torch.randn(128, 17, dtype=torch.float16).npu().T
    wrapper = _run(fn, "ascend", x)
    assert "torch.ops.aten.native_layer_norm.default(" in wrapper
    assert "# TileLang compute: layer_norm" not in wrapper
