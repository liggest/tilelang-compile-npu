"""Source coverage for row-bias addmm tiling and the Cube-to-Vector handoff."""

import pytest
import torch
from test_matmul_epilogue import offline_codegen as offline_codegen
from test_matmul_epilogue import wrapper_kernels


def row_bias_addmm(a, b, bias):
    return torch.addmm(bias, a, b)


def check_tile(source, tile_m, tile_n, tile_k, steps, blocks, stages, *, tail=False):
    assert f"T.MixedKernel({blocks})" in source
    assert f"a_l0 = T.alloc_l0a(({tile_m}, {tile_k})," in source
    assert f"b_l0 = T.alloc_l0b(({tile_n}, {tile_k})," in source
    if stages == 1:
        assert f"for step in T.serial({steps}):" in source
    else:
        assert f"for step in T.Pipelined({steps}, num_stages={stages}):" in source
        assert "acc: " not in source
    width = "valid_n" if tail else str(tile_n)
    if tile_n > 64:
        width = f"T.min(64, {width} - segment_col)"
    assert f"mask = T.simd.update_mask({width}, 32)" in source


@pytest.mark.parametrize("m,n", [(512, 512), (256, 512)])
def test_wide_addmm_shared_frontend(m, n, offline_codegen):
    args = (
        torch.empty((m, 512), dtype=torch.bfloat16),
        torch.empty((512, n), dtype=torch.bfloat16),
        torch.empty(n, dtype=torch.bfloat16),
    )
    sources = []
    for target in ("ascend", "pto"):
        wrapper = offline_codegen(row_bias_addmm, args, target)
        (source,) = wrapper_kernels(wrapper).values()
        check_tile(source, 64, 64, 512, 1, 28, stages=1)
        assert "T.dual_copy(acc[:64, :], acc_ub[:32, :])" in source
        assert "T.copy(bias[col:col + 64], bias_ub[:64])" in source
        sources.append(source)
    assert sources[0] == sources[1]


@pytest.mark.parametrize(
    "m,n,k,layout,case,tile_m,tile_n,tile_k,blocks",
    [
        (512, 512, 496, "row", "addmm", 32, 32, 16, 28),
        (512, 512, 1024, "row", "addmm", 64, 80, 128, 28),
        (32, 32, 512, "row", "addmm", 32, 32, 256, 1),
        (192, 512, 512, "row", "addmm", 32, 32, 256, 28),
        (496, 512, 512, "row", "addmm", 48, 128, 128, 28),
        (512, 512, 512, "column", "addmm", 64, 64, 128, 28),
        (512, 512, 512, "row", "fp16", 64, 64, 128, 28),
        (512, 512, 512, "row", "no-bias", 64, 64, 128, 28),
        (512, 512, 512, "row", "epilogue", 64, 64, 128, 28),
    ],
)
def test_addmm_outside_single_mad_fast_path(
    m, n, k, layout, case, tile_m, tile_n, tile_k, blocks, offline_codegen
):
    dtype = torch.float16 if case == "fp16" else torch.bfloat16
    a = torch.empty((m, k), dtype=dtype)
    b = (
        torch.empty((k, n), dtype=dtype)
        if layout == "row"
        else torch.empty((n, k), dtype=dtype).t()
    )
    bias = torch.empty(n, dtype=dtype)

    def graph(a, b, bias):
        if case == "no-bias":
            return torch.addmm(bias, a, b, beta=0)
        out = row_bias_addmm(a, b, bias)
        return out.relu() if case == "epilogue" else out

    wrapper = offline_codegen(graph, (a, b, bias), "ascend")
    (source,) = wrapper_kernels(wrapper).values()
    check_tile(
        source,
        tile_m,
        tile_n,
        tile_k,
        k // tile_k,
        blocks,
        4 if tile_k == 16 else 2,
        tail=n % tile_n != 0,
    )
    if case == "epilogue":
        assert "T.simd.vrelu(" in source


@pytest.mark.parametrize(
    "m,n,k,tm,tn",
    [(33, 64, 96, 48, 32), (50, 768, 768, 64, 32), (68, 768, 768, 48, 64)],
)
def test_addmm_m_tail_handoff(offline_codegen, m, n, k, tm, tn):
    args = (torch.empty(m, k), torch.empty(n, k).t(), torch.empty(n))
    sources = []
    for target in ("ascend", "pto"):
        (source,) = wrapper_kernels(
            offline_codegen(row_bias_addmm, args, target)
        ).values()
        sources.append(source)
        assert f"acc = T.alloc_l0c(({tm}, {tn})," in source
        assert "T.dual_copy(acc" in source
        if m > tm:
            assert "if valid_rows > 0:" in source
            assert "padded_m" not in source
    assert sources[0] == sources[1]
