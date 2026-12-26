"""Check row state, result identity, and scratch accounting on CPU scheduler nodes."""

import pytest
import torch
from test_fusion import tilelang_graph
from torch._inductor import config, lowering

from tilelang_compile_npu.codegen.resources import UBBudgetExceeded
from tilelang_compile_npu.codegen.row import TileLangRowKernel
from tilelang_compile_npu.codegen.row_reduction import REDUCTIONS

aten = torch.ops.aten


def build(fn, *inputs, capacity=None):
    # Use the same paired IR as the device lowering while keeping the
    # scheduler and tensors independent of torch_npu.
    overrides = {
        aten.max.dim: lowering.reduce_argmax_with_value,
        aten.min.dim: lowering.reduce_argmin_with_value,
    }
    with (
        config.patch(unroll_reductions_threshold=0, split_reductions=False),
        tilelang_graph(fn, inputs, fuse=False, lowering_overrides=overrides) as (
            _,
            sch,
        ),
    ):
        kernel = TileLangRowKernel(sch.nodes, max_blocks=56, ub_capacity_bytes=capacity)
        return kernel.plan(), kernel.codegen()


@pytest.mark.parametrize("kind", ["max", "min"])
def test_paired_scan_has_two_typed_results_and_stores_one_index(kind):
    plan, source = build(lambda x: getattr(x, kind)(-1), torch.empty(96, 65))
    (phase,) = plan.phases
    assert phase.spec is REDUCTIONS[f"arg{kind}_with_value"]
    assert [slot.dtype for slot in phase.spec.slots] == [torch.float32, torch.int32]
    assert {t.buffer.dtype for t in plan.output_tiles} == {torch.float32, torch.int64}
    assert all(r.last_use == 1 for r in phase.results)
    assert plan.has_shared_row_input(1) and not phase.unroll
    assert source.count("for chunk in") == source.count("T.copy(in_ptr") == 1
    assert 'T.simd.vci(column, "int32")' in source
    assert "T.simd.vintlv(first, zero)" in source
    assert "two = T.simd.update_mask(2, 32)" in source


def test_paired_projection_needs_the_same_operation_and_source():
    x, y = torch.empty(3, 65), torch.empty(3, 65)
    plan, _ = build(lambda x, y: (x.max(-1)[0], y.max(-1)[1], x.min(-1)[1]), x, y)
    assert len(plan.phases) == 3
    assert all(len(p.results) == 1 for p in plan.phases)
    assert len(plan.input_tiles) == 2


@pytest.mark.parametrize("kind", ["any", "argmax", "max"])
def test_segment_state_fits_exactly_one_register_and_finishes_once(kind):
    def fn(x):
        return getattr(x, kind)(-1)

    x = torch.empty(2, 4097)
    plan, _ = build(fn, x, capacity=4096)
    (phase,) = plan.phases
    assert plan.segments.passes == ((0,),)
    carries, scratch = phase.carry
    assert len(carries) == len(scratch) == (1 if kind == "any" else 2)
    assert all(t.elements == 64 for t in scratch)
    minimum = plan.ub.total_bytes - 4 * (plan.segments.width - 64)
    small, source = build(fn, x, capacity=minimum)
    assert small.segments.width == 64 and small.ub.total_bytes == minimum
    assert source.count("for segment in") == source.count("out_mask =") == 1
    if kind != "any":
        assert "column = segment * 64 + offset" in source
    with pytest.raises(UBBudgetExceeded):
        build(fn, x, capacity=minimum - 32)


@pytest.mark.parametrize("width", [7, 8, 31, 64, 65, 128, 129, 257, 4097])
def test_product_preserves_order_with_changing_row_extent(width):
    plan, source = build(lambda x: x.prod(-1), torch.empty(3, width))
    assert "T.simd.vdup(1.0," in source
    assert "T.simd.vselr(" in source and "T.simd.vxor(" in source
    assert (plan.product is not None) == (width > 128)
    if plan.product:
        assert plan.product.scratch() in plan.ub.allocations
        assert plan.product.scratch().bytes == 256 * ((width + 63) // 64)
        assert source.count("for pair in") == ((width - 1) // 64).bit_length()


def test_real_suffix_any_flattens_only_the_reduced_domain():
    plan, source = build(
        lambda x: x.any(dim=(-2, -1), keepdim=True), torch.empty(5, 7, 11)
    )
    assert (plan.rows, plan.width) == (5, 77)
    assert plan.output_tiles[0].buffer.shape == (5, 1, 1)
    assert 'bits, out_mask, "PK4_B32"' in source
