"""Check phase boundaries and writeback decisions on CPU SchedulerNodes."""

import pytest
import torch
from test_fusion import tilelang_graph
from test_row_fusion import builtin_log_softmax, rmsnorm_and_inverse, softmax_and_exp
from test_row_plan import row_kernels
from torch._inductor import config

from tilelang_compile_npu.codegen.fusion import private_buffers
from tilelang_compile_npu.codegen.row import TileLangRowKernel


@pytest.mark.parametrize("width", [2, 63, 64, 65, 129, 256, 257, 4096])
def test_softmax_keeps_exp_through_writeback(width):
    x = torch.empty(1, width)
    with (
        config.patch(unroll_reductions_threshold=0),
        tilelang_graph(softmax_and_exp, [x]) as (graph, scheduler),
    ):
        graph.scheduler = scheduler
        (group,) = scheduler.nodes
        kernel = TileLangRowKernel(
            group.get_nodes(), max_blocks=8, eliminated_buffers=private_buffers(group)
        )
        plan = kernel.plan()
        maximum, exp, total, normalize = plan.phases
        assert maximum.reduction_kind == "max" and total.reduction_kind == "sum"
        assert [p.wait_for for p in plan.phases] == [(), (0,), (1,), (1, 2)]
        assert [p.last_use for p in plan.phases] == [1, 4, 3, 4]
        assert plan.output_tiles == (exp.output, normalize.output)
        source = kernel.codegen()
        assert (
            source.index("T.simd.vcmax(")
            < source.index("T.simd.vexp(")
            < source.index("T.simd.vcadd(")
            < source.index("T.simd.vdiv(")
            < source.index(f"T.copy({exp.output.name}[")
        )


def test_log_softmax_keeps_the_first_max_for_both_consumers():
    with row_kernels(builtin_log_softmax) as (_, make_kernel):
        plan = make_kernel().plan()
        assert [p.domain for p in plan.phases] == [
            "reduction",
            "reduction",
            "scalar",
            "broadcast",
        ]
        assert [p.wait_for for p in plan.phases] == [(), (0,), (1,), (0, 2)]
        assert [p.last_use for p in plan.phases] == [3, 2, 3, 4]
        assert plan.output_tiles == (plan.phases[-1].output,)


def test_exported_inverse_is_broadcast_then_written_back():
    with row_kernels(lambda x: rmsnorm_and_inverse(x)) as (_, make_kernel):
        plan = make_kernel().plan()
        total, inverse, normalize = plan.phases
        assert total.reduction_kind == "sum" and total.last_use == 1
        assert inverse.domain == "scalar" and inverse.wait_for == (0,)
        assert normalize.domain == "broadcast" and normalize.wait_for == (1,)
        assert plan.output_tiles == (inverse.output, normalize.output)


def test_independent_reductions_only_share_the_input():
    with row_kernels(lambda x: (x.sum(-1), x.amax(-1))) as (_, make_kernel):
        plan = make_kernel().plan()
        assert all(not p.wait_for and p.last_use == 2 for p in plan.phases)
        assert len(plan.input_tiles) == 1


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("realize", [False, True])
def test_low_precision_add_rounds_before_accumulation(dtype, realize):
    def model(x):
        return (x + x).float().sum(-1)

    with (
        config.patch(emulate_precision_casts=True),
        row_kernels(model, dtype=dtype, realize=realize) as (_, make_kernel),
    ):
        kernel = make_kernel()
        plan = kernel.plan()
        if realize:
            add, cast, total = plan.phases
            assert add.domain == "pointwise" and add.output.buffer.dtype == dtype
            assert cast.wait_for == (0,) and total.wait_for == (1,)
        else:
            (total,) = plan.phases
        assert total.reduction_kind == "sum"
        ((name, storage_type),) = (item for p in plan.phases for item in p.rounding)
        assert storage_type == dtype
        source = kernel.codegen()
        # The addition rounds once even when it is inlined into the reduction.
        rounded = f'"{str(dtype).removeprefix("torch.")}", mask=mask, sat=False'
        assert source.count(rounded) == 1
        assert f"{name} = T.simd.vcvt(" in source
        assert source.index("T.simd.vadd(") < source.index(rounded)
        assert source.index(rounded) < source.index("T.simd.vcadd(")
