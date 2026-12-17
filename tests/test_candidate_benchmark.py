"""Standalone candidate timings and Inductor's optional fusion decision."""

import json
import math
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch._inductor import config
from torch._inductor.codecache import PyCodeCache
from torch._subclasses.fake_tensor import unset_fake_temporarily

import tilelang_compile_npu as tlcn
from tilelang_compile_npu import benchmark
from tilelang_compile_npu.scheduling import TileLangScheduling


def candidate():
    module = ModuleType("candidate")
    module.__file__ = "candidate.py"
    module.get_args = Mock()
    return module


@pytest.mark.parametrize(
    "failure", [RuntimeError("device busy"), math.inf, math.nan, 0.0, -1.0]
)
def test_failed_timings_are_rejected_and_retried(failure):
    module = candidate()
    with patch.object(benchmark, "_measure", side_effect=[failure, 0.012]) as timer:
        assert benchmark.benchmark_codegened_module(module) == (
            math.inf,
            "candidate.py",
        )
        for _ in range(2):
            assert benchmark.benchmark_codegened_module(module) == (
                0.012,
                "candidate.py",
            )
        assert timer.call_count == 2


def test_missing_benchmark_arguments_and_deterministic_mode_skip_launch():
    module = candidate()
    with patch.object(benchmark, "_measure") as timer:
        with config.patch(deterministic=True):
            assert benchmark.benchmark_codegened_module(module) == (
                math.inf,
                "candidate.py",
            )
        del module.get_args
        assert benchmark.benchmark_codegened_module(module) == (
            math.inf,
            "candidate.py",
        )
        timer.assert_not_called()


def test_node_benchmark_uses_cached_module_and_keeps_failed_source(tmp_path):
    with patch("tilelang_compile_npu.scheduling.config", tilelang_options={}):
        backend = TileLangScheduling(None)
    source = f"label = {str(tmp_path)!r}\ndef get_args(): return ()\n"
    broken = source + "raise RuntimeError('compilation failed')\n"
    with (
        patch.object(
            backend,
            "generate_kernel_code_from_nodes",
            side_effect=[
                NotImplementedError(),
                broken,
                source,
                source,
                source + "target = 'pto'\n",
            ],
        ) as generate,
        patch.object(benchmark, "_measure", side_effect=[0.001, 0.002]) as timer,
    ):
        nodes = [object()]
        assert backend.benchmark_fused_nodes(nodes) == (math.inf, "")
        ms, path = backend.benchmark_fused_nodes(nodes)
        assert ms == math.inf and Path(path).read_text() == broken
        first = backend.benchmark_fused_nodes(nodes)
        assert first == (0.001, PyCodeCache.load(source).__file__)
        assert backend.benchmark_fused_nodes(nodes) == first
        assert backend.benchmark_codegened_module(PyCodeCache.load(source)) == first
        ms, path = backend.benchmark_fused_nodes(nodes)
        assert ms == 0.002 and path != first[1]
        assert timer.call_count == 2
        generate.assert_called_with(nodes, benchmark_kernel=True)


def scheduler_fixture(patched):
    scheduler = Mock()
    scheduler.fuse_nodes_once.__module__ = (
        "torch_npu._inductor.scheduler" if patched else "torch._inductor.scheduler"
    )
    scheduler.get_backend.return_value = Mock(spec=TileLangScheduling)
    scheduler._any_atomic_add.return_value = False
    native = scheduler.speedup_by_fusion
    benchmark.install_fusion_benchmark(scheduler)
    left, right = Mock(), Mock()
    for node in (left, right):
        node.get_device.return_value = SimpleNamespace(type="npu")
        node.is_template.return_value = node.is_foreach.return_value = False
        node.get_nodes.return_value = [node]
    return scheduler, native, left, right


@pytest.mark.parametrize("patched", [False, True])
@pytest.mark.parametrize(
    "fused, expected", [(2.9, True), (3.0, False), (3.1, False), (math.inf, False)]
)
def test_inductor_compares_fused_and_separate_timings(patched, fused, expected):
    scheduler, native, left, right = scheduler_fixture(patched)
    scheduler.benchmark_fused_nodes.side_effect = [
        (1.0, "a"),
        (2.0, "b"),
        (fused, "ab"),
    ]
    with config.patch(benchmark_fusion=True):
        result = scheduler.speedup_by_fusion(left, right)
    assert (result if patched else result.should_fuse) is expected
    native.assert_not_called()


def test_timing_only_applies_to_ordinary_opted_in_tilelang_nodes():
    scheduler, native, left, right = scheduler_fixture(False)
    with config.patch(benchmark_fusion=False):
        assert scheduler.speedup_by_fusion(left, right) is native.return_value
    with config.patch(benchmark_fusion=True):
        with config.patch(deterministic=True):
            assert scheduler.speedup_by_fusion(left, right).should_fuse
        right.is_template.return_value = True
        assert scheduler.speedup_by_fusion(left, right).should_fuse
        left.get_device.return_value = torch.device("cpu")
        assert scheduler.speedup_by_fusion(left, right) is native.return_value
        left.get_device.return_value = SimpleNamespace(type="npu")
        scheduler.get_backend.return_value = object()
        assert scheduler.speedup_by_fusion(left, right) is native.return_value
    scheduler.benchmark_fused_nodes.assert_not_called()


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_real_candidate_timing_and_fusion_decision(target, tmp_path):
    tlcn.install()
    timings = []
    groups = []

    def siblings(x, y, z):
        return x + y, x * z

    def capture(nodes):
        scheduler = nodes[0].scheduler
        measure = scheduler.benchmark_fused_nodes

        def record(group):
            device = group[0].get_device()
            with unset_fake_temporarily():
                stream = torch.npu.current_stream(device)
                state = torch.npu.get_rng_state(device)
            ms, path = measure(group)
            assert 0 < ms < math.inf and Path(path).is_file()
            future, module = scheduler.compile_kernel(group)
            assert future is None
            assert scheduler.benchmark_codegened_module(module, device) == (ms, path)
            with unset_fake_temporarily():
                assert torch.equal(state, torch.npu.get_rng_state(device))
                assert torch.npu.current_stream(device) == stream
            timings.append((ms, path))
            return ms, path

        scheduler.benchmark_fused_nodes = record
        return nodes

    def observe(nodes):
        groups.append(len(nodes))
        return nodes

    with (
        config.patch(
            benchmark_fusion=True,
            _pre_fusion_custom_pass=capture,
            _post_fusion_custom_pass=observe,
            force_disable_caches=True,
            inplace_buffers=False,
        ),
        torch.inference_mode(),
        torch.npu.stream(torch.npu.Stream()),
    ):
        args = tuple(torch.randn(16384, device="npu") for _ in range(3))
        compiled = torch.compile(
            siblings,
            backend="inductor",
            fullgraph=True,
            dynamic=False,
            options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
        )
        torch.testing.assert_close(compiled(*args), siblings(*args))
    (tmp_path / "timings.json").write_text(json.dumps(timings, indent=2))
    assert len({path for _, path in timings}) == 3
    first, second, fused = (ms for ms, _ in timings)
    assert groups == [1 if fused < first + second else 2]
