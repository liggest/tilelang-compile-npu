"""Functional read maps keep masks around loads and all writes dense."""

import pytest
import torch
from test_matmul_epilogue import offline_codegen as offline_codegen
from test_matmul_epilogue import wrapper_kernels
from torch._inductor import config
from torch._inductor.utils import run_and_get_code

import tilelang_compile_npu as tlcn


def replace_columns(x, part):
    return torch.slice_scatter(x, part, dim=1, start=2, end=16)


def replace_row(x, row):
    return torch.select_scatter(x, row, dim=0, index=3)


def resize(x):
    return torch.nn.functional.interpolate(x, size=(13, 21), mode="nearest")


@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_masked_contiguous_rows_use_guarded_dma(offline_codegen, target):
    args = (torch.empty(9, 65), torch.empty(9, 14))
    (source,) = wrapper_kernels(
        offline_codegen(lambda x, y: replace_columns(x, y).relu(), args, target)
    ).values()
    assert "T.SimdVF(" in source and "T.SimtVF(" not in source
    assert "T.simd.vrelu(" in source
    assert "T.simd.vsel(" in source
    assert "if 0 <=" in source and "T.min(valid," in source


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
        assert "T.SimdVF(" in source
        assert ("T.SimtVF(" in source) == (fn is resize)
        assert "torch.ops.aten." not in wrapper
        torch.testing.assert_close(actual.cpu(), fn(*inputs).cpu(), atol=0, rtol=0)


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_bilinear_stages_computed_indices(target):
    def model(x):
        return torch.nn.functional.interpolate(
            x, size=(16, 16), mode="bilinear", align_corners=False
        )

    tlcn.install()
    x = torch.randn(2, 4, 8, 8, device="npu")
    compiled = torch.compile(
        model,
        fullgraph=True,
        dynamic=False,
        options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
    )
    with torch.inference_mode(), config.patch(force_disable_caches=True):
        actual, (wrapper,) = run_and_get_code(compiled, x)
        (source,) = wrapper_kernels(wrapper).values()
        assert source.count("T.SimdVF(") == 2
        assert "T.SimtVF(" in source
        torch.testing.assert_close(actual, model(x), rtol=1e-5, atol=1e-6)
