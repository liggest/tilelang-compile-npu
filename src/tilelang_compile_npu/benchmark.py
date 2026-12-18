"""Time standalone TileLang candidates with Inductor's device-event benchmarker."""

import math
import re
from types import ModuleType

import torch
from torch._inductor import config
from torch._inductor.codecache import PyCodeCache
from torch._inductor.runtime.benchmarking import InductorBenchmarker
from torch._inductor.scheduler import FusionResult, WhyNoFuse
from torch._subclasses.fake_tensor import unset_fake_temporarily

from .candidate import candidate_group

_VF_OVERFLOW = re.compile(
    r"The total stack object size \(\d+\) exceeded vf stack size \(\d+\)"
)


def _measure(module: ModuleType) -> float:
    device = module.device
    with (
        unset_fake_temporarily(),
        torch.npu.device(device),
        torch.inference_mode(),
        torch.random.fork_rng(devices=[torch.npu.current_device()], device_type="npu"),
    ):
        args = module.get_args()
        # The generic benchmark() dispatcher in 2.14 does not forward the
        # inferred NPU type. Select its event implementation explicitly, which
        # warms up the lazy TileLang launch before recording any samples.
        return InductorBenchmarker().benchmark_gpu(
            lambda: module.call(*args), device_type=device
        )


def benchmark_codegened_module(module: ModuleType) -> tuple[float, str]:
    """Return milliseconds and source path. Inductor rejects infinite timings."""
    path = module.__file__
    if not path:
        raise ValueError("TileLang benchmarking requires a loaded candidate module")
    if config.deterministic or not hasattr(module, "get_args"):
        return math.inf, path

    # PyCodeCache reuses the module for identical code, options and device.
    # Keep results local to its lifetime and retry transient failures.
    cached = getattr(module, "_tilelang_benchmark_ms", None)
    if cached is not None:
        return cached, path
    try:
        ms = _measure(module)
    except RuntimeError:
        return math.inf, path
    if not math.isfinite(ms) or ms <= 0:
        return math.inf, path
    module._tilelang_benchmark_ms = ms
    return ms, path


def _compile_candidate(source):
    key, path = PyCodeCache.write(source)
    try:
        return PyCodeCache.load_by_key_path(key, path), path
    except RuntimeError as error:
        if not _VF_OVERFLOW.search(str(error)):
            raise
        return None, path


def benchmark_fused_nodes(backend, nodes) -> tuple[float, str]:
    """Use the same module and timing path as Scheduler.compile_kernel."""
    try:
        source = backend.generate_kernel_code_from_nodes(nodes, benchmark_kernel=True)
    except NotImplementedError:
        return math.inf, ""
    module, path = _compile_candidate(source)
    if module is None:
        group = candidate_group(nodes)
        if group.is_template() or not group.is_reduction():
            return math.inf, path
        # Replan once. A serial VF or a single chunk yields the same source
        # and cannot reduce spilling by changing the loop.
        serial = backend._candidate_source(group, True, force_serial=True)
        if serial == source:
            return math.inf, path
        module, path = _compile_candidate(serial)
        if module is None:
            return math.inf, path
        backend._serial_rows.add(tuple(group.get_nodes()))
    return backend.benchmark_codegened_module(module)


def _is_faster(scheduler, first, second) -> bool:
    left, right = first.get_nodes(), second.get_nodes()
    combined = [*left, *right]
    if scheduler._any_atomic_add(combined):
        return True
    timings = []
    for role, nodes in (("first", left), ("second", right), ("fused", combined)):
        ms, path = scheduler.benchmark_fused_nodes(nodes)
        if not math.isfinite(ms):
            WhyNoFuse(first, second)(
                "TileLang could not time the %s candidate (%s)",
                role,
                path or "no source",
            )
            return False
        timings.append(ms)
    separate1, separate2, fused = timings
    # Experimental benchmark_fusion policy for ordinary Vector pairs. We compare
    # the chosen tilings on synthetic inputs with no margin for timing noise.
    # A lower device time here does not guarantee an end-to-end speedup.
    if fused < separate1 + separate2:
        return True
    WhyNoFuse(first, second)(
        "TileLang fused %.6f ms vs separate %.6f + %.6f ms", fused, separate1, separate2
    )
    return False


def install_fusion_benchmark(scheduler) -> None:
    """Route opt-in TileLang timing on this scheduler without importing Triton."""
    from .scheduling import TileLangScheduling

    native = scheduler.speedup_by_fusion
    # In 2.14, torch_npu replaces both fusion methods when Triton is installed.
    # Its consumer expects bool and its producer assumes CATLASS/Triton kernels.
    expects_bool = (
        scheduler.fuse_nodes_once.__module__ == "torch_npu._inductor.scheduler"
    )

    def check(first, second):
        device = first.get_device()
        if (
            not config.benchmark_fusion
            or device is None
            or device.type != "npu"
            or not isinstance(scheduler.get_backend(device), TileLangScheduling)
        ):
            return native(first, second)

        # Static legality has already been checked. Keep the existing policy
        # for templates, foreach and deterministic graphs.
        allowed = (
            config.deterministic
            or any(n.is_template() or n.is_foreach() for n in (first, second))
            or _is_faster(scheduler, first, second)
        )
        return allowed if expects_bool else FusionResult.fuse(allowed)

    scheduler.speedup_by_fusion = check
