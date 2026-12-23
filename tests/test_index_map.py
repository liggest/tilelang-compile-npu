"""Functional read maps keep masks around loads and all writes dense."""

import ast

import pytest
import torch
from test_matmul_epilogue import offline_codegen as offline_codegen
from test_matmul_epilogue import wrapper_kernels
from torch._inductor import config
from torch._inductor.utils import run_and_get_code

import tilelang_compile_npu as tlcn
from tilelang_compile_npu.codegen.index_map import IndexMapKernel
from tilelang_compile_npu.codegen.integer import Value


def replace_columns(x, part):
    return torch.slice_scatter(x, part, dim=1, start=2, end=16)


def replace_row(x, row):
    return torch.select_scatter(x, row, dim=0, index=3)


def resize(x):
    return torch.nn.functional.interpolate(x, size=(13, 21), mode="nearest")


def test_masked_read_is_inside_the_branch(offline_codegen):
    args = (torch.empty(9, 65), torch.empty(9, 14))
    (source,) = wrapper_kernels(
        offline_codegen(replace_columns, args, "ascend")
    ).values()
    # The first and last columns map outside the source. A select after an
    # unconditional load would issue an invalid address on those lanes.
    tree = ast.parse(source)
    (read,) = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id == "in_ptr0_flat"
    ]
    guards = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If) and read in ast.walk(node)
    ]
    assert len(guards) == 2  # grid tail and the slice bounds
    assert "T.alloc_var(" in source


def test_checked_indirection_and_nonexclusive_stores_are_rejected():
    kernel = IndexMapKernel(None, max_blocks=1)
    index = Value("idx", torch.int64)
    with pytest.raises(NotImplementedError, match="unchecked"):
        kernel.indirect_indexing(index, 8, check=True)
    address = kernel.indirect_indexing(index, 8, check=False)
    code = kernel.compute.getvalue()
    assert "idx < 0" in code
    assert 'T.Cast("int32", T.if_then_else(' in code
    with pytest.raises(NotImplementedError, match="unconditional writes"):
        kernel.store("output", address, index)


@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_general_scatter_add_is_not_a_read_map(offline_codegen, target):
    x = torch.empty(3, 11)
    ids = torch.empty(3, 5, dtype=torch.int64)
    with pytest.raises(NotImplementedError):
        offline_codegen(
            lambda a, i, b: a.scatter_add(1, i, b), (x, ids, ids.float()), target
        )


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    "fn,shapes",
    [
        (replace_columns, ((9, 65), (9, 14))),
        (replace_row, ((9, 65), (65,))),
        (resize, ((2, 4, 7, 9),)),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_index_maps_match_eager(fn, shapes, dtype, target):
    tlcn.install()
    inputs = tuple(torch.randn(s, dtype=dtype, device="npu") for s in shapes)
    compiled = torch.compile(
        fn,
        fullgraph=True,
        dynamic=False,
        options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
    )
    with config.patch(force_disable_caches=True), torch.inference_mode():
        actual, (wrapper,) = run_and_get_code(compiled, *inputs)
        (source,) = wrapper_kernels(wrapper).values()
        assert "T.SimtVF(" in source
        assert "torch.ops.aten." not in wrapper
        torch.testing.assert_close(actual.cpu(), fn(*inputs).cpu(), atol=0, rtol=0)
