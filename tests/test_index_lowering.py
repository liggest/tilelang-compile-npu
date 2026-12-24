"""Exercise the native NPU boundary for advanced reads in TileLang graphs."""

import ast
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from test_codegen import CpuTileLang
from torch._inductor import config, lowering
from torch._inductor.utils import run_and_get_code

import tilelang_compile_npu as tlcn
from tilelang_compile_npu.codegen.gather import gather_concat_source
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


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    "reuse,padding", [(False, False), (True, False), (False, True)]
)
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
    native = reuse or padding
    assert ("torch.ops.aten.index.Tensor(" in wrapper) == native
    assert ("torch.ops.aten.cat.default(" in wrapper) == native
    assert ("T.device_assert(" in wrapper) != native
    assert ("tl_gather_concat_" in wrapper) != native
