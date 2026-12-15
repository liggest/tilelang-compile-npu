"""Check segmented sum and mean and their boundary with native EmbeddingBag."""

from types import SimpleNamespace

import pytest
import torch
from torch._inductor import config, lowering
from torch._inductor.utils import run_and_get_code

import tilelang_compile_npu as tlcn
from tilelang_compile_npu.lowering.embedding_bag import register_embedding_bag_lowering


def test_embedding_bag_preserves_cpu_and_unsupported_arguments(monkeypatch):
    from torch_npu._inductor.lowering_patch import capture_lowering_baseline

    ops = (
        torch.ops.aten._embedding_bag.default,
        torch.ops.aten._embedding_bag_forward_only.default,
    )
    baseline = capture_lowering_baseline()
    active = lowering.lowerings.copy()
    monkeypatch.setattr(lowering, "lowerings", active)
    for op in ops:
        monkeypatch.setitem(baseline.lowerings_copy, op, lambda *args: ("cpu", args))

    def fallback(op, add_to_fallback_set):
        assert not add_to_fallback_set
        return lambda *args, **kwargs: (op, args, kwargs)

    monkeypatch.setattr(lowering, "fallback_handler", fallback)
    register_embedding_bag_lowering()

    cpu = SimpleNamespace(get_device=lambda: torch.device("cpu"))
    npu = SimpleNamespace(get_device=lambda: torch.device("npu"))
    for op in ops:
        args = (npu, npu, npu)
        assert active[op](cpu, cpu, cpu) == ("cpu", (cpu, cpu, cpu))
        for kwargs in (
            {"mode": 2},
            {"scale_grad_by_freq": True},
            {"sparse": True},
            {"per_sample_weights": npu},
            {"padding_idx": 1},
        ):
            assert active[op](*args, **kwargs) == (op, args, kwargs)


def _compile(model, target):
    tlcn.install()
    return torch.compile(
        model,
        fullgraph=True,
        dynamic=False,
        options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
    )


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    "width,dtype,include_last",
    [
        (13, torch.int64, False),
        (65, torch.int32, True),
        (1537, torch.int64, False),  # More than one tile per core.
    ],
)
def test_embedding_bag_segmented_sum(target, width, dtype, include_last):
    def model(weight, indices, offsets):
        if include_last:
            return torch.nn.functional.embedding_bag(
                indices, weight, offsets, mode="sum", include_last_offset=True
            )
        return torch.ops.aten._embedding_bag.default(weight, indices, offsets)[0]

    weight = torch.arange(17 * width, dtype=torch.float32, device="npu").view(17, width)
    indices = torch.tensor([0, 16, 16, 2, 8, 4, 9, 2, 14], dtype=dtype, device="npu")
    offsets = torch.tensor([0, 3, 3, 5, 9], dtype=dtype, device="npu")
    compiled = _compile(model, target)
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        args = (weight, indices, offsets)
        actual, (wrapper,) = run_and_get_code(compiled, *args)
        torch.testing.assert_close(actual, model(*args), rtol=0, atol=0)
        assert "tl_embedding_bag_" in wrapper
        assert "torch.ops.aten._embedding_bag" not in wrapper
        # Exercise leading and internal empty bags, repeated rows, and the
        # NPU convention of consuming all indices even with a short sentinel.
        with torch.compiler.set_stance("fail_on_recompile"):
            offsets.copy_(torch.tensor([0, 0, 2, 2, 7], dtype=dtype, device="npu"))
            indices.copy_(indices.roll(1))
            torch.testing.assert_close(compiled(*args), model(*args), rtol=0, atol=0)


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    "op,mode,dtype,width,index_dtype,include_last",
    [
        ("_embedding_bag", 0, torch.float16, 13, torch.int64, False),
        ("_embedding_bag_forward_only", 0, torch.bfloat16, 65, torch.int32, True),
        ("_embedding_bag", 1, torch.float16, 65, torch.int32, True),
        ("_embedding_bag_forward_only", 1, torch.bfloat16, 13, torch.int64, False),
        ("functional", 1, torch.float32, 1, torch.int64, True),
    ],
)
def test_embedding_bag_pooling(
    target, op, mode, dtype, width, index_dtype, include_last
):
    def model(weight, indices, offsets):
        if op == "functional":
            # The high-level API defaults to mean, ATen defaults to sum.
            return torch.nn.functional.embedding_bag(
                indices, weight, offsets, include_last_offset=include_last
            )
        return getattr(torch.ops.aten, op).default(
            weight, indices, offsets, mode=mode, include_last_offset=include_last
        )[0]

    weight = torch.randn(
        17, width, dtype=dtype, generator=torch.Generator().manual_seed(42)
    )
    # The first bag loses the unit term if accumulated in FP16 or BF16.
    weight[:3, 0] = torch.tensor([2048, 1, -2048], dtype=dtype)
    indices = torch.tensor([0, 1, 2, 5, 5, 9, 3, 4], dtype=index_dtype, device="npu")
    offsets = torch.tensor([0, 3, 3, 5, 8], dtype=index_dtype, device="npu")
    args = (weight.npu(), indices, offsets)
    compiled = _compile(model, target)
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        actual, (wrapper,) = run_and_get_code(compiled, *args)
        assert "tl_embedding_bag_" in wrapper
        assert "torch.ops.aten._embedding_bag" not in wrapper
        torch.testing.assert_close(actual, model(*args))
        torch.testing.assert_close(actual[1], torch.zeros_like(actual[1]))
        assert (
            actual[0, 0].item()
            == torch.tensor(1 / 3 if mode else 1, dtype=dtype).item()
        )
        with torch.compiler.set_stance("fail_on_recompile"):
            offsets.copy_(
                torch.tensor([0, 0, 2, 2, 6], dtype=index_dtype, device="npu")
            )
            indices.copy_(indices.roll(1))
            torch.testing.assert_close(compiled(*args), model(*args))


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_embedding_bag_module_mean_with_multiple_consumers(target):
    bag = torch.nn.EmbeddingBag(17, 13, device="npu", dtype=torch.float16).eval()

    def model(indices, offsets):
        pooled = bag(indices, offsets)
        return pooled, (pooled.float() + 0.25).relu()

    args = (
        torch.tensor([1, 2, 3, 3, 5, 6], device="npu"),
        torch.tensor([0, 0, 2, 5], device="npu"),
    )
    compiled = _compile(model, target)
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        actual, (wrapper,) = run_and_get_code(compiled, *args)
        torch.testing.assert_close(actual, model(*args))
        assert "tl_embedding_bag_" in wrapper
        assert "torch.ops.aten._embedding_bag" not in wrapper


@pytest.mark.npu
@pytest.mark.parametrize("auxiliary", [True, False])
def test_embedding_bag_native_boundary(auxiliary):
    def model(weight, indices, offsets):
        result = torch.ops.aten._embedding_bag.default(weight, indices, offsets)
        if auxiliary:
            return result[0], result[2]
        return result[0]

    weight = torch.randn(23, 11, device="npu")
    indices = torch.tensor([1, 3, 5, 8, 2, 8], device="npu")
    offsets = torch.tensor([0, 2, 4], device="npu")
    if not auxiliary:
        # Keep the logical index array contiguous but give it a storage offset.
        indices = indices[1:]
    args = (weight, indices, offsets)
    compiled = _compile(model, "ascend")
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        actual, (wrapper,) = run_and_get_code(compiled, *args)
        torch.testing.assert_close(actual, model(*args))
    assert "torch.ops.aten._embedding_bag.default(" in wrapper
    assert "tl_embedding_bag_" not in wrapper
