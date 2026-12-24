"""Exercise the native NPU boundary for advanced reads in TileLang graphs."""

import ast
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from test_codegen import CpuTileLang
from test_matmul_epilogue import offline_codegen as offline_codegen
from torch._inductor import config, ir, lowering
from torch._inductor.utils import run_and_get_code

import tilelang_compile_npu as tlcn
from tilelang_compile_npu.codegen.gather import gather_concat_source
from tilelang_compile_npu.lowering import concat
from tilelang_compile_npu.lowering.indexing import register_index_lowerings


def test_gather_concat_checks_each_tuple_before_narrowing():
    first = [-2, 1, -3, 2, 0, 0, 2**32, 0]
    last = [2, -3, 0, 0, -4, 3, 0, -(2**32)]
    x = torch.arange(12, dtype=torch.float32).view(2, 2, 3)
    prefix = torch.tensor([[10.0], [20.0]])
    result = torch.full((2, 1 + len(first)), -1.0)
    tree = ast.parse(gather_concat_source(tuple(x.shape), len(first), 1, "float32", 1))
    tree.body.pop(0)
    runtime = CpuTileLang()
    runtime.SimtVF = lambda **kwargs: nullcontext()
    runtime.Parallel = range
    runtime.if_then_else = lambda cond, a, b: a if cond else b
    checks = []

    def check(valid, no_stack_info):
        # Let invalid lanes continue to exercise the independent load guard.
        checks.append(valid)

    def cast(dtype, value):
        assert checks[-1] and 0 <= value < 3
        return value

    runtime.device_assert = check
    runtime.Cast = cast
    namespace = {"T": runtime}
    exec(compile(tree, "<checked gather concat>", "exec"), namespace)
    namespace["main"](x, first, last, prefix, result)
    assert checks == ([True, True] + [False] * 6) * 2
    torch.testing.assert_close(result[:, :1], prefix)
    torch.testing.assert_close(result[:, 1:3], x[:, first[:2], last[:2]])
    assert (result[:, 3:] == -1).all()


def test_index_dispatch_preserves_upstream_and_native_arguments(monkeypatch):
    from torch_npu._inductor.lowering_patch import capture_lowering_baseline

    index = torch.ops.aten.index.Tensor
    embedding = torch.ops.aten.embedding.default
    baseline = capture_lowering_baseline()
    active = lowering.lowerings.copy()
    monkeypatch.setattr(lowering, "lowerings", active)

    def upstream(*args):
        return "upstream", args

    def fallback(op, add_to_fallback_set):
        assert op in (index, embedding)
        assert not add_to_fallback_set
        return lambda *args: (op, args)

    monkeypatch.setitem(baseline.lowerings_copy, index, upstream)
    monkeypatch.setitem(baseline.lowerings_copy, embedding, upstream)
    monkeypatch.setattr(lowering, "fallback_handler", fallback)
    register_index_lowerings()

    def tensor(device, dtype=torch.float32):
        return SimpleNamespace(get_device=lambda: torch.device(device), dtype=dtype)

    cpu_args = (tensor("cpu"), [tensor("cpu", torch.int64)])
    assert active[index](*cpu_args) == ("upstream", cpu_args)
    for indices in (
        [tensor("npu", torch.int64), None, tensor("npu", torch.int64)],
        [None, tensor("npu", torch.bool)],
    ):
        npu_args = (tensor("npu"), indices)
        assert active[index](*npu_args) == (index, npu_args)
    for device in ("cpu", "npu"):
        args = (tensor(device), tensor(device, torch.int64), 1, False, False)
        assert active[embedding](*args) == (
            "upstream" if device == "cpu" else embedding,
            args,
        )


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_native_embedding_feeds_a_tilelang_row(target):
    def model(weight, indices):
        values = torch.nn.functional.embedding(indices, weight, padding_idx=1)
        return torch.nn.functional.layer_norm(values, (257,))

    tlcn.install()
    weight = torch.randn(11, 257, device="npu")
    indices = torch.tensor([[1, 3, 1], [4, 0, 10]], device="npu")
    compiled = torch.compile(
        model,
        backend="inductor",
        fullgraph=True,
        dynamic=False,
        options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
    )
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        expected = model(weight, indices)
        actual, (wrapper,) = run_and_get_code(compiled, weight, indices)
    torch.testing.assert_close(actual, expected)
    assert "torch.ops.aten.embedding.default(" in wrapper
    assert "T.simd.vcadd(" in wrapper
    assert "torch.ops.aten.native_layer_norm.default(" not in wrapper


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_tensor_index_with_broadcast_indices_and_pointwise_consumer(target):
    def model(x, first, last):
        return (x[first, :, last] + 0.25).relu()

    tlcn.install()
    inputs = (
        torch.arange(-168, 168, dtype=torch.float32, device="npu").view(6, 7, 8),
        torch.tensor([[-1], [2]], device="npu"),
        torch.tensor([[1, -3, 6]], device="npu"),
    )
    compiled = torch.compile(
        model,
        backend="inductor",
        fullgraph=True,
        dynamic=False,
        options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
    )
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        expected = model(*inputs)
        result, wrappers = run_and_get_code(compiled, *inputs)
        torch.npu.synchronize()
    torch.testing.assert_close(result.cpu(), expected.cpu(), rtol=0, atol=0)
    (wrapper,) = wrappers
    assert "torch.ops.aten.index.Tensor(" in wrapper
    assert "_tlcn_compile_kernel" in wrapper


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("padding", [False, True])
def test_bmm_index_concat_keeps_dense_strides(offline_codegen, target, padding):
    def model(left, features, first, last):
        dots = torch.bmm(features, features.transpose(1, 2))
        return torch.cat((left.relu(), dots[:, first, last]), dim=1)

    args = (
        torch.empty(256, 16),
        torch.empty(256, 5, 16),
        torch.empty(10, dtype=torch.int64),
        torch.empty(10, dtype=torch.int64),
    )
    # Make the 16-wide prefix eligible for padding to 32 floats.
    with config.patch(comprehensive_padding=padding, padding_stride_threshold=0):
        wrapper = offline_codegen(model, args, target)
    assert "tl_bmm_" in wrapper
    assert "tl_gather_concat_" in wrapper
    assert "torch.ops.aten.index.Tensor(" not in wrapper
    assert "torch.ops.aten.cat.default(" not in wrapper
    assert "empty_strided((256, 16), (16, 1)" in wrapper
    assert "empty_strided((256, 26), (26, 1)" in wrapper


def test_index_concat_rejects_noncontiguous_prefix(offline_codegen):
    def model(left, x, index):
        return torch.cat((left, x[:, index]), dim=1)

    args = (
        torch.empty(16, 23).t(),
        torch.empty(23, 5),
        torch.empty(7, dtype=torch.int64),
    )
    with config.patch(comprehensive_padding=True):
        wrapper = offline_codegen(model, args, "ascend")
    assert "tl_gather_concat_" not in wrapper
    assert "torch.ops.aten.index.Tensor(" in wrapper
    assert "torch.ops.aten.cat.default(" in wrapper


def test_rejected_index_concat_leaves_prefix_lazy(offline_codegen, monkeypatch):
    def model(left, x, index):
        return torch.cat((left.relu(), x[:, index]), dim=1)

    # The native fallback may realize the prefix itself. Check the state
    # immediately after the fusion attempt, before the fallback runs.
    attempt = concat.try_gather_concat
    seen = []

    def observe(inputs, dim):
        storage = inputs[0].data
        prefix = storage.data
        result = attempt(inputs, dim)
        seen.append((type(prefix), storage.data is prefix))
        return result

    monkeypatch.setattr(concat, "try_gather_concat", observe)
    args = (torch.empty(23, 19), torch.empty(23, 5), torch.empty(7, dtype=torch.int32))
    wrapper = offline_codegen(model, args, "ascend")
    assert seen == [(ir.Pointwise, True)]
    assert "torch.ops.aten.index.Tensor(" in wrapper
    assert "torch.ops.aten.cat.default(" in wrapper


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_index_concats_share_one_dense_prefix(target):
    def model(left, x, first, second):
        prefix = left.relu()
        return torch.cat((prefix, x[:, first]), 1), torch.cat((prefix, x[:, second]), 1)

    tlcn.install()
    inputs = (
        torch.randn(23, 19, device="npu"),
        torch.randn(23, 29, device="npu"),
        torch.tensor([0, 2, -1, 7], device="npu"),
        torch.tensor([-29, 5, 8], device="npu"),
    )
    compiled = torch.compile(
        model,
        fullgraph=True,
        dynamic=False,
        options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
    )
    with (
        torch.inference_mode(),
        config.patch(
            force_disable_caches=True,
            comprehensive_padding=True,
            padding_stride_threshold=0,
        ),
    ):
        actual, (wrapper,) = run_and_get_code(compiled, *inputs)
        torch.testing.assert_close(actual, model(*inputs), rtol=0, atol=0)
    assert wrapper.count("empty_strided((23, 19), (19, 1)") == 1
    assert "tl_gather_concat_" in wrapper
    assert "torch.ops.aten.index.Tensor(" not in wrapper
    assert "torch.ops.aten.cat.default(" not in wrapper


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("padding", [False, True])
def test_tensor_index_followed_by_concat(target, reuse, padding):
    def model(left, x, first, last):
        gathered = x[:, first, last]
        joined = torch.cat((left, gathered), dim=-1)
        return (joined, gathered) if reuse else joined

    tlcn.install()
    inputs = (
        torch.randn(23, 19, device="npu"),
        torch.arange(23 * 5 * 6, dtype=torch.float32, device="npu").view(23, 5, 6),
        torch.tensor([-5, -2, 4, 1, 2, -1, 4], device="npu"),
        torch.tensor([5, 2, -6, -1, 4, 0, 1], device="npu"),
    )
    compiled = torch.compile(
        model,
        fullgraph=True,
        dynamic=False,
        options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
    )
    with (
        torch.inference_mode(),
        config.patch(force_disable_caches=True, comprehensive_padding=padding),
    ):
        actual, (wrapper,) = run_and_get_code(compiled, *inputs)
        torch.testing.assert_close(actual, model(*inputs), rtol=0, atol=0)
        # These remain runtime tensor arguments after the first compilation.
        with torch.compiler.set_stance("fail_on_recompile"):
            inputs[-1].copy_(inputs[-1].roll(1))
            torch.testing.assert_close(
                compiled(*inputs), model(*inputs), rtol=0, atol=0
            )
    assert ("torch.ops.aten.index.Tensor(" in wrapper) == reuse
    assert ("torch.ops.aten.cat.default(" in wrapper) == reuse
    assert ("T.device_assert(" in wrapper) != reuse
    assert ("tl_gather_concat_" in wrapper) != reuse
