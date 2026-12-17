"""Exercise the scheduling and emission paths with explicit Vector limits."""

from types import SimpleNamespace
from unittest.mock import call, patch

import cann_cann
import pytest
import torch
from test_fusion import inputs, tilelang_graph
from torch._inductor.scheduler import FusedSchedulerNode

from tilelang_compile_npu.codegen.resources import UBBudgetExceeded, vector_ub_capacity
from tilelang_compile_npu.scheduling import TileLangScheduling


def test_vertical_check_visits_all_reads_of_one_intermediate():
    def model(x, y):
        t = x + y
        return t + t.T

    with tilelang_graph(model, inputs()[:2], fuse=False, realize=True) as (
        _,
        scheduler,
    ):
        producer, consumer = scheduler.nodes
        (name,) = producer.get_buffer_names()
        assert len(consumer._body.get_all_read_expr(name)) == 2
        backend = scheduler.get_backend(producer.get_device())
        assert not backend.can_fuse_vertical(producer, consumer)


def test_ub_capacity_does_not_probe_the_current_device():
    with patch.object(cann_cann, "ub_size") as query:
        assert vector_ub_capacity("") is None
        query.assert_not_called()


@pytest.mark.parametrize(
    "result",
    [
        cann_cann.CANNNotFoundError(),
        cann_cann.PlatformConfigError(),
        OSError(),
        ValueError(),
        0,
        -1,
    ],
)
def test_ub_capacity_unknown_when_config_is_missing_or_invalid(result):
    with patch.object(cann_cann, "ub_size", side_effect=[result]):
        assert vector_ub_capacity("Ascend950PR_957b") is None


def test_limits_are_per_device_and_per_compile():
    with (
        patch("tilelang_compile_npu.scheduling.config", tilelang_options={}),
        patch.object(torch, "npu", create=True) as npu,
        patch.object(cann_cann, "ub_size") as capacity,
    ):
        npu.get_device_properties.side_effect = [
            SimpleNamespace(name="Ascend950PR_957b", vector_core_num=16),
            SimpleNamespace(name="Ascend950DT_9582", vector_core_num=32),
            SimpleNamespace(name="Ascend950PR_957b", vector_core_num=24),
        ]
        capacity.side_effect = [253952, cann_cann.PlatformConfigNotFoundError(), 253952]
        backend = TileLangScheduling(None)
        for _ in range(2):
            assert backend._vector_limits(torch.device("cpu:0")) == (16, 253952)
            assert backend._vector_limits(torch.device("cpu:1")) == (32, None)
        other = TileLangScheduling(None)
        assert other._vector_limits(torch.device("cpu:0")) == (24, 253952)
        assert npu.get_device_properties.call_args_list == [call(0), call(1), call(0)]
        assert capacity.call_args_list == [
            call(npu_name="Ascend950PR_957b"),
            call(npu_name="Ascend950DT_9582"),
            call(npu_name="Ascend950PR_957b"),
        ]


@pytest.mark.parametrize(
    "fn, shape, required",
    [
        pytest.param(lambda x, y, z: (x + y) * z, (64,), 1024, id="pointwise"),
        pytest.param(lambda x, y, z: (x * x).sum(-1), (13, 65), 1280, id="row"),
    ],
)
def test_vertical_candidate_and_emission_use_the_same_budget(fn, shape, required):
    with tilelang_graph(fn, inputs(shape), fuse=False, realize=True) as (
        graph,
        scheduler,
    ):
        graph.scheduler = scheduler
        a, b = scheduler.nodes
        backend = scheduler.get_backend(a.get_device())
        group = FusedSchedulerNode.fuse(a, b)
        with patch.object(backend, "_vector_limits", return_value=(32, required - 1)):
            assert not backend.can_fuse_vertical(a, b)
            with pytest.raises(UBBudgetExceeded):
                backend._vector_kernel(group).codegen()
            # Both original kernels must still be viable after the rejected probe.
            for node in (a, b):
                assert backend._vector_kernel(node).codegen()
        assert not graph.removed_buffers and not graph.wrapper_code.lines
        with patch.object(backend, "_vector_limits", return_value=(32, required)):
            assert backend.can_fuse_vertical(a, b)
            kernel = backend._vector_kernel(group)
            plan = kernel.plan()
            assert plan.ub.total_bytes == required
            assert set(plan.local_values) == a.get_buffer_names()
            assert kernel.codegen()
            assert kernel.removed_buffers == set(plan.local_values)
            assert not graph.removed_buffers and not graph.wrapper_code.lines
