"""Reuse a single input tile for the two Cube loads in a Gram matrix."""

import ast

import pytest
import torch
from test_bmm import gram
from test_matmul import CpuCube
from test_matmul_epilogue import offline_codegen as offline_codegen
from test_matmul_epilogue import wrapper_kernels


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("rows,same", [(32, True), (32, False), (64, True)])
def test_2d_gram_requires_identical_input_tiles(offline_codegen, rows, same, bias):
    def fn(x, y, c):
        rhs = x.t() if same else y.t()
        return torch.addmm(c, x, rhs) if bias else torch.mm(x, rhs)

    x = torch.empty(rows, 240)
    args = (x, torch.empty_like(x), torch.empty(rows))
    (source,) = wrapper_kernels(offline_codegen(fn, args, "ascend")).values()
    shared = same and rows == 32
    assert source.count("T.alloc_l1(") == (1 if shared else 2)
    assert ("b_l1" not in source) == shared
    assert ("T.copy(a_l1, b_l0)" in source) == shared
    if shared:
        assert "for step in T.Pipelined(15, num_stages=8)" in source
        assert "T.annotate_buffer_versions({a_l1: 8, a_l0: 8, b_l0: 8})" in source


@pytest.mark.parametrize(
    "rows,k,dtype", [(5, 13, torch.float32), (16, 513, torch.bfloat16)]
)
def test_gram_shared_l1_k_tail_dataflow(offline_codegen, rows, k, dtype):
    # Unused K columns contain NaNs or, in the three-step case, old data.
    rng = torch.Generator().manual_seed(87)
    x = (torch.randint(-17, 19, (3, rows, k), generator=rng) / 32).to(dtype)
    wrapper = offline_codegen(gram, (x,), "ascend")
    ((_, source),) = wrapper_kernels(wrapper).items()
    assert source.count("T.alloc_l1(") == source.count("T.copy(A[") == 1
    assert "T.copy(B[" not in source and "b_l1" not in source
    assert "T.copy(a_l1, a_l0)" in source
    assert "T.copy(a_l1, b_l0)" in source
    if rows < 16:
        assert f"T.fill(a_l1[{rows}:16, :], 0)" in source

    out = torch.full((3, rows, rows), float("nan"), dtype=dtype)
    runtime = CpuCube(out)
    runtime.set_hf32_mode = lambda mode: None
    runtime.fill = torch.Tensor.fill_
    tree = ast.parse(source)
    tree.body.pop(0)
    namespace = {"T": runtime}
    exec(compile(tree, "<generated Gram CPU check>", "exec"), namespace)
    for block in range(x.size(0)):
        runtime.block = block
        namespace["main"](x, x, out)
    torch.testing.assert_close(out, gram(x.float()).to(x.dtype), rtol=0, atol=0)


@pytest.mark.parametrize(
    "case", ["distinct", "dense", "reshaped", "multiple-tiles", "offset"]
)
def test_bmm_requires_identical_input_tiles(offline_codegen, case):
    rows = 48 if case == "multiple-tiles" else 16
    x = torch.empty(3, rows, 16)

    def fn(a, b):
        if case == "distinct":
            return torch.bmm(a, b.transpose(1, 2))
        if case == "dense":
            return torch.bmm(a, a)
        if case == "reshaped":
            # Same storage and aligned tile size, different batch strides.
            rhs = a.flatten()[: 3 * 7 * 16].view(3, 7, 16)
            return torch.bmm(a, rhs.transpose(1, 2))
        if case == "offset":
            return torch.bmm(a[:-1], a[1:].transpose(1, 2))
        return gram(a)

    wrapper = offline_codegen(fn, (x, torch.empty_like(x)), "pto")
    if case == "offset":
        assert not wrapper_kernels(wrapper)
        assert "torch.ops.aten.bmm.default(" in wrapper
        return
    ((_, source),) = wrapper_kernels(wrapper).items()
    assert source.count("T.alloc_l1(") == 2
    assert "T.copy(B[" in source and "T.copy(b_l1, b_l0)" in source
