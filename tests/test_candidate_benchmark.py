"""Standalone candidate timings and Inductor's optional fusion decision."""

import json
import math
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from test_fusion import tilelang_graph
from test_row_fusion import rmsnorm_and_inverse
from torch._inductor import config
from torch._inductor.codecache import PyCodeCache
from torch._inductor.scheduler import SchedulerNode
from torch._subclasses.fake_tensor import unset_fake_temporarily

import tilelang_compile_npu as tlcn
from tilelang_compile_npu import benchmark, compiler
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


def test_node_benchmark_uses_cached_module_and_preserves_compile_errors(tmp_path):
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
        with pytest.raises(RuntimeError, match="compilation failed"):
            backend.benchmark_fused_nodes(nodes)
        first = backend.benchmark_fused_nodes(nodes)
        assert first == (0.001, PyCodeCache.load(source).__file__)
        assert backend.benchmark_fused_nodes(nodes) == first
        assert backend.benchmark_codegened_module(PyCodeCache.load(source)) == first
        ms, path = backend.benchmark_fused_nodes(nodes)
        assert ms == 0.002 and path != first[1]
        assert timer.call_count == 2
        generate.assert_called_with(nodes, benchmark_kernel=True)


VF_OVERFLOW = (
    "Ascend device compilation failed.\nCompiler output:\n"
    "fatal error: error in backend: The total stack object size (8192) "
    "exceeded vf stack size (6144). The spilled objects are:"
)


def test_vf_overflow_retries_only_the_candidate_and_reuses_the_choice():
    with (
        tilelang_graph(lambda x: rmsnorm_and_inverse(x), [torch.empty(8, 129)]) as (
            graph,
            scheduler,
        ),
        patch.object(PyCodeCache, "modules_no_attr", {}),
        patch.object(
            compiler,
            "compile_kernel",
            side_effect=[RuntimeError(VF_OVERFLOW), object()],
        ) as compile_kernel,
        patch.object(benchmark, "_measure", return_value=0.01) as timer,
        patch.object(SchedulerNode, "mark_run") as mark,
        patch.object(scheduler, "free_buffers") as free,
    ):
        graph.scheduler = scheduler
        (group,) = scheduler.nodes
        backend = scheduler.get_backend(group.get_device())
        leaves = group.get_nodes()
        assert backend.can_fuse_vertical(leaves[0], leaves[1])
        compile_kernel.assert_not_called()
        ms, path = backend.benchmark_fused_nodes(leaves)
        assert ms == 0.01 and Path(path).is_file()
        original, serial = (args.args[0] for args in compile_kernel.call_args_list)
        assert "for chunk in T.unroll(3)" in original
        assert "for chunk in T.serial(3)" in serial
        assert "for chunk in T.unroll(1)" in serial
        assert backend.benchmark_fused_nodes([group]) == (ms, path)
        assert compile_kernel.call_count == 2 and timer.call_count == 1
        assert backend._vector_kernel(leaves[0]).plan().phases[0].unroll
        mark.assert_not_called()
        free.assert_not_called()
        assert not graph.removed_buffers and not graph.wrapper_code.lines

        with patch.object(
            graph.wrapper_code, "generate_tilelang_call", create=True
        ) as emit:
            backend.codegen_node(group)
        assert emit.call_args.args[0] == serial


@pytest.mark.parametrize(
    "fn,width,attempts",
    [
        (lambda x: x.sum(-1), 129, 2),
        (lambda x: x.sum(-1), 64, 1),
        (lambda x: x.sum(-1), 768, 1),
        (lambda x: x + 1, 129, 1),
    ],
)
def test_persistent_vf_overflow_rejects_without_publishing_a_choice(
    fn, width, attempts
):
    with (
        tilelang_graph(fn, [torch.empty(8, width)]) as (graph, scheduler),
        patch.object(PyCodeCache, "modules_no_attr", {}),
        patch.object(
            compiler, "compile_kernel", side_effect=RuntimeError(VF_OVERFLOW)
        ) as compile_kernel,
        patch.object(benchmark, "_measure") as timer,
    ):
        graph.scheduler = scheduler
        (group,) = scheduler.nodes
        backend = scheduler.get_backend(group.get_device())
        original = backend.generate_kernel_code_from_nodes([group], True)
        ms, path = backend.benchmark_fused_nodes([group])
        assert ms == math.inf and Path(path).is_file()
        assert compile_kernel.call_count == attempts
        assert backend.generate_kernel_code_from_nodes([group], True) == original
        assert not graph.removed_buffers and not graph.wrapper_code.lines
        timer.assert_not_called()


def test_other_compile_error_during_vf_retry_is_propagated():
    with (
        tilelang_graph(lambda x: x.sum(-1), [torch.empty(8, 129)]) as (
            graph,
            scheduler,
        ),
        patch.object(PyCodeCache, "modules_no_attr", {}),
        patch.object(
            compiler,
            "compile_kernel",
            side_effect=[
                RuntimeError(VF_OVERFLOW),
                RuntimeError("invalid instruction"),
            ],
        ),
    ):
        graph.scheduler = scheduler
        (group,) = scheduler.nodes
        backend = scheduler.get_backend(group.get_device())
        with pytest.raises(RuntimeError, match="invalid instruction"):
            backend.benchmark_fused_nodes([group])
        assert backend._vector_kernel(group).plan().phases[0].unroll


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
