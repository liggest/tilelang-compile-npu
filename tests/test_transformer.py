"""Check Transformer semantics and the kernels launched by the NPU wrapper."""

import ast

import pytest
import torch
from test_matmul_epilogue import wrapper_kernels
from torch._inductor import config
from torch._inductor.utils import run_and_get_code

import tilelang_compile_npu as tlcn
from benchmarks.transformer.check_compile import compile_model
from benchmarks.transformer.clip import clip_encoder, clip_vision_model
from benchmarks.transformer.qwen3 import Qwen3DecoderLayer, prefill_inputs, rotary


def test_clip_encoder_matches_transformers_with_the_same_weights():
    pytest.importorskip("transformers")
    reference = clip_vision_model(1).eval().vision_model.encoder
    layer = reference.layers[0]
    model = clip_encoder(1).eval()
    for name, module in {
        "query": layer.self_attn.q_proj,
        "key": layer.self_attn.k_proj,
        "value": layer.self_attn.v_proj,
        "output": layer.self_attn.out_proj,
        "norm1": layer.layer_norm1,
        "norm2": layer.layer_norm2,
        "fc1": layer.mlp.fc1,
        "fc2": layer.mlp.fc2,
    }.items():
        getattr(model[0], name).load_state_dict(module.state_dict())
    with torch.inference_mode():
        tokens = torch.randn(1, 50, 768)
        torch.testing.assert_close(model(tokens), reference(tokens).last_hidden_state)


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("vision", [False, True], ids=["encoder", "hf-vision"])
def test_clip_layer_fullgraph(target, vision):
    if vision:
        pytest.importorskip("transformers")
    tlcn.install()
    torch.manual_seed(0)
    model = (clip_vision_model(1) if vision else clip_encoder(1)).eval().npu()
    shape = (1, 3, 224, 224) if vision else (1, 50, 768)
    compiled = compile_model(model, target)
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        x = torch.randn(shape).npu()
        actual, (wrapper,) = run_and_get_code(compiled, x)
        torch.testing.assert_close(actual, model(x), rtol=1e-5, atol=1e-5)
        with torch.compiler.set_stance("fail_on_recompile"):
            x = torch.randn(shape).npu()
            torch.testing.assert_close(compiled(x), model(x), rtol=1e-5, atol=1e-5)

    # Count executed reductions, including two adjacent norms fused into one kernel.
    kernels = wrapper_kernels(wrapper)
    call = next(
        node
        for node in ast.walk(ast.parse(wrapper))
        if isinstance(node, ast.FunctionDef) and node.name == "call"
    )
    calls = [
        ast.unparse(node.func) for node in ast.walk(call) if isinstance(node, ast.Call)
    ]
    if not vision:
        assert "torch.ops.aten.mm.default" not in calls
        assert "torch.ops.aten.addmm.default" not in calls
        assert sum("T.gemm(" in kernels.get(name, "") for name in calls) == 6
    assert "torch.ops.npu.npu_fusion_attention.default" in calls
    assert not any(
        "layer_norm" in name or "_transformer_encoder_layer" in name for name in calls
    )
    if vision:
        assert "torch.ops.aten.embedding.default" in calls
    assert sum(kernels.get(name, "").count("T.simd.vcadd(") for name in calls) == (
        8 if vision else 4
    )


def test_qwen3_matches_transformers():
    qwen = pytest.importorskip("transformers.models.qwen3.modeling_qwen3")
    config = qwen.Qwen3Config(
        hidden_size=1024,
        num_hidden_layers=1,
        intermediate_size=3072,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        rope_theta=1_000_000,
        rms_norm_eps=1e-6,
        attn_implementation="sdpa",
    )
    model = Qwen3DecoderLayer().eval()
    ref = qwen.Qwen3DecoderLayer(config, 0).eval()
    ref.load_state_dict(model.state_dict())
    x, cos, sin, allowed = prefill_inputs(
        17, generator=torch.Generator().manual_seed(41), device="cpu"
    )
    with torch.inference_mode():
        rope = qwen.Qwen3RotaryEmbedding(config)
        tables = rope(x, torch.arange(17)[None])
        expected = ref(x, position_embeddings=tables)
        actual = model(x, cos, sin, allowed)
        torch.testing.assert_close(actual, expected)


def test_qwen3_prefill_cannot_attend_to_future_tokens():
    model = Qwen3DecoderLayer().eval()
    x, cos, sin, allowed = prefill_inputs(
        17, generator=torch.Generator().manual_seed(41), device="cpu"
    )
    with torch.inference_mode():
        actual = model(x, cos, sin, allowed)
        x[:, 8:].neg_()
        changed = model(x, cos, sin, allowed)
        torch.testing.assert_close(changed[:, :8], actual[:, :8], rtol=0, atol=0)
        assert not torch.equal(changed[:, 8:], actual[:, 8:])


@pytest.mark.npu
@pytest.mark.parametrize(
    "target,dtype",
    [
        ("ascend", torch.float32),
        ("pto", torch.float32),
        ("ascend", torch.float16),
        ("ascend", torch.bfloat16),
        ("pto", torch.bfloat16),
    ],
)
def test_qwen3_prefill(target, dtype):
    torch.manual_seed(0)
    model = Qwen3DecoderLayer().eval().to(device="npu", dtype=dtype)
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        inputs = prefill_inputs(
            128, generator=torch.Generator().manual_seed(42), device="npu"
        )
        inputs = tuple(x.to(dtype) if x.is_floating_point() else x for x in inputs)
        expected = model(*inputs)
        compiled = compile_model(model, target)
        actual, (wrapper,) = run_and_get_code(compiled, *inputs)
        tol = 1e-5 if dtype == torch.float32 else 0
        tolerance = {"rtol": tol, "atol": tol}
        torch.testing.assert_close(actual, expected, **tolerance)
        x, cos, sin, mask = inputs
        # The NPU rotary primitive rounds once after the two FP32 products.
        q = x.view(1, 128, 8, 128)
        torch.testing.assert_close(
            rotary(q, cos, sin).cpu(),
            rotary(q.float().cpu(), cos.float().cpu(), sin.float().cpu()).to(dtype),
        )
        with torch.compiler.set_stance("fail_on_recompile"):
            # Seed 46 exposes a different rounding order in the wide RMSNorms.
            for seed in (43, 46, 47):
                changed = torch.randn(
                    x.shape, generator=torch.Generator().manual_seed(seed)
                )
                updated = (changed.to(x), cos, sin, mask)
                torch.testing.assert_close(
                    compiled(*updated), model(*updated), **tolerance
                )
    assert "torch.ops.aten.mean.dim(" not in wrapper
    if dtype != torch.float32:
        # Both wide RMSNorms keep the sum, inverse scale and BF16/FP16
        # normalization in the same kernel, including the residual block.
        wide = [s for s in wrapper_kernels(wrapper).values() if "tree_data" in s]
        assert len(wide) == 2
        for source in wide:
            assert "T.simd.vcadd(" in source and "T.simd.vsqrt(" in source
            assert 'precision="exact"' in source
    assert (
        wrapper.count("from tilelang_compile_npu.compiler import compile_kernel") == 1
    )
    fused = 0 if dtype == torch.float16 else 2
    assert wrapper.count("# TileLang compute: rmsnorm, rope") == fused
    assert wrapper.count("torch.ops.npu.npu_rotary_mul.default(") == 2 - fused
    assert "torch.ops.npu.npu_fusion_attention.default(" in wrapper
    assert "'BSND'" in wrapper
    assert "torch.ops.aten.mm.default(" not in wrapper
    assert "T.simd.vcadd(" in wrapper


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_clip_low_precision_layer_norm_matches_eager(target, dtype):
    torch.manual_seed(0)
    model = clip_encoder(2).eval().to(device="npu", dtype=dtype)
    x = torch.randn(1, 50, 768).to(device="npu", dtype=dtype)
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        actual, (wrapper,) = run_and_get_code(compile_model(model, target), x)
        torch.testing.assert_close(actual, model(x), rtol=0, atol=0)
    assert "torch.ops.aten.native_layer_norm.default(" not in wrapper
    assert wrapper.count("# TileLang compute: layer_norm\n") == 4
    # Q/K/V feed attention directly. Only the output projection, FC1 and
    # FC2 can absorb pointwise consumers in each layer.
    assert wrapper.count("torch.ops.aten.addmm.out(") == 6
    assert wrapper.count("# TileLang compute: addmm,") == 6
