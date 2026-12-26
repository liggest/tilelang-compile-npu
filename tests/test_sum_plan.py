"""Check eager FP32 sum partitions independently of the device runtime."""

from types import SimpleNamespace

import pytest
import torch
from test_fusion import native_graph

from tilelang_compile_npu.codegen import row
from tilelang_compile_npu.codegen.resources import UBBudgetExceeded
from tilelang_compile_npu.codegen.row_tree import GroupedSum, SumTree
from tilelang_compile_npu.lowering import row_sum
from tilelang_compile_npu.sum_plan import SumPartition, plan_sum


@pytest.mark.parametrize(
    "rows,width,parts,span,per_core",
    [
        (128, 16, 1, 16, 1),
        (128, 127, 1, 127, 1),
        (6721, 127, 2, 120, 2),
        (6721, 122, 3, 56, 3),
        (128, 1024, 8, 144, 1),
        (144, 1024, 1, 1024, 1),
        (256, 1024, 4, 336, 1),
        (281, 409, 7, 64, 1),
        (128, 4096, 8, 512, 1),
        (512, 1000, 5, 248, 2),
        (512, 4096, 16, 256, 4),
        (8, 2048, 1, 2048, 1),
        (979, 1326, 19, 72, 3),
        (7097, 3599, 65, 56, 65),
    ],
)
def test_sum_partitions(rows, width, parts, span, per_core):
    # Default FP32 AR partitions measured with opbase 9.2 on Ascend 950.
    plan = plan_sum(rows, width, cores=56, ub_bytes=253952)
    assert plan == SumPartition(parts, span, per_core)
    assert SumTree(width, plan).slots <= 64


def test_sum_partition_uses_device_resources():
    whole = SumPartition(1, 1024, 1)
    assert plan_sum(128, 1024, cores=64, ub_bytes=253952) == whole
    assert plan_sum(128, 1024, cores=56, ub_bytes=512 * 1024) == whole
    assert plan_sum(128, 1024, cores=0, ub_bytes=253952) is None
    assert plan_sum(128, 1024, cores=56, ub_bytes=16384) is None


@pytest.fixture
def device_props(monkeypatch):
    props = SimpleNamespace(name="Ascend950PR", vector_core_num=56)
    monkeypatch.setattr(torch.npu, "get_device_properties", lambda _: props)
    monkeypatch.setattr(row_sum, "vector_ub_capacity", lambda _: 253952)
    return props


def test_sum_tree_tracks_device_and_rejects_unavailable_plans(
    device_props, monkeypatch
):
    device = torch.device("npu:0")
    assert row_sum.sum_tree((1, 128, 1024), device) == SumTree(
        1024, SumPartition(8, 144, 1)
    )
    assert row_sum.sum_tree((512, 4096), device).slots == 8
    assert row_sum.sum_tree((8, 2048), device).slots == 1
    assert row_sum.sum_tree((128, 8192), device) is None
    device_props.name = "Ascend950DT"
    device_props.vector_core_num = 32
    assert row_sum.sum_tree((1, 128, 1024), device) == SumTree(
        1024, SumPartition(1, 1024, 1)
    )
    device_props.name = "Ascend910"
    assert row_sum.sum_tree((128, 1024), device) is None
    device_props.name = "Ascend950DT"
    monkeypatch.setattr(row_sum, "vector_ub_capacity", lambda _: None)
    assert row_sum.sum_tree((128, 1024), device) is None


def test_only_ordered_sums_use_the_tree_and_account_for_padding(device_props):
    def fn(x):
        return x.amax(-1), x.sum(-1)

    with native_graph(
        fn,
        [torch.randn(128, 1024)],
        realize=False,
        lowering_overrides={torch.ops.aten.sum.dim_IntList: row_sum.ordered_sum},
    ) as (_, scheduler):
        reductions = [n.node.data for n in scheduler.nodes if n.is_reduction()]
        assert len(reductions) == 2
        assert sum(isinstance(r, GroupedSum) for r in reductions) == 1

        def kernel(capacity):
            return row.TileLangRowKernel(
                scheduler.nodes, max_blocks=8, ub_capacity_bytes=capacity
            )

        # Input, two scalar tiles, padded staging area and one vector of sums.
        budget = (1024 + 2 * 64 + 1216 + 64) * 4
        fused = kernel(budget)
        plan = fused.plan()
        assert plan.ub.total_bytes == budget
        assert plan.tile_rows == 1 and plan.segments is None
        source = fused.codegen()
        assert source.count("T.simd.vsts(tree_data[offset]") == 1
        assert source.count("accumulator = identity") == 1
        assert "for z in T.serial(3):" in source
        assert (
            "T.simd.vsts(tree_data[1024 + z * 64], zero, zero_mask, extent=64)"
            in source
        )
        with pytest.raises(UBBudgetExceeded):
            kernel(budget - 1).plan()
