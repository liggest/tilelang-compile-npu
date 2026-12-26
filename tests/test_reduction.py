"""Check row reduction dataflow and dispatch through Inductor."""

import ast

import pytest
import torch
from test_codegen import CpuTileLang
from test_fusion import upstream_cpu_lowering
from torch._inductor import config
from torch._inductor.debug import DebugContext
from torch._inductor.decomposition import select_decomp_table
from torch._inductor.graph import GraphLowering
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.utils import run_and_get_code
from torch._inductor.virtualized import V
from torch.fx.experimental.proxy_tensor import make_fx

import tilelang_compile_npu as tlcn
from tilelang_compile_npu.codegen.row import TileLangRowKernel


def emit(fn, x, *, max_blocks=8, capacity=None):
    gm = make_fx(fn, tracing_mode="fake", decomposition_table=select_decomp_table())(x)
    graph = GraphLowering(gm, [x], is_inference=True)
    with (
        upstream_cpu_lowering(),
        DebugContext(),
        V.set_graph_handler(graph),
        config.patch(split_reductions=False),
    ):
        graph.run(x)
        graph._update_scheduler()
        (node,) = graph.scheduler.nodes
        assert isinstance(node, SchedulerNode)
        kernel = TileLangRowKernel(
            [node], max_blocks=max_blocks, ub_capacity_bytes=capacity
        )
        return kernel.codegen(), kernel.call_args, graph


class CpuReduction(CpuTileLang):
    """Execute the emitted source with poisoned unread UB lanes."""

    def __init__(self):
        super().__init__()
        self.simd.pset = lambda bits: self.simd.update_mask(64, bits)
        self.simd.alloc_var = lambda _: None
        self.simd.vsel = lambda src, zero, mask: torch.where(mask, src, zero)
        self.simd.vabs = lambda value, mask: torch.where(mask, value.abs(), 0.0)
        self.simd.vmax = lambda a, b, mask: torch.where(mask, torch.maximum(a, b), 0.0)
        self.simd.vmin = lambda a, b, mask: torch.where(mask, torch.minimum(a, b), 0.0)
        self.simd.vcadd = self.horizontal_sum
        self.simd.vcmax = self.horizontal_max
        self.simd.vcmin = self.horizontal_min

    @staticmethod
    def horizontal_sum(value, mask):
        result = torch.full_like(value, torch.nan)
        result[0] = value[mask].sum()
        return result

    @staticmethod
    def horizontal_max(value, mask):
        result = torch.full_like(value, torch.nan)
        result[0] = value[mask].amax()
        return result

    @staticmethod
    def horizontal_min(value, mask):
        result = torch.full_like(value, torch.nan)
        result[0] = value[mask].amin()
        return result

    unroll = staticmethod(range)
    float32 = staticmethod(float)


def execute(source, x, output_shape):
    tree = ast.parse(source)
    tree.body.pop(0)  # Use the CPU dataflow fixture in place of TileLang.
    runtime = CpuReduction()
    namespace = {"T": runtime}
    exec(compile(tree, "<generated row reduction CPU check>", "exec"), namespace)
    guarded = torch.full((output_shape.numel() + 2,), 12345.0)
    result = guarded[1:-1].view(output_shape)
    result.fill_(torch.nan)
    namespace["main"](x, result)
    for block in range(1, runtime.grid):
        runtime.block = block
        namespace["main"](x, result)
    assert guarded[0] == guarded[-1] == 12345.0
    return result


def sum_rows(x):
    return x.sum(-1)


def square_sum_keepdim(x):
    return x.square().sum(-1, keepdim=True)


@pytest.mark.parametrize("width", [63, 64, 65, 128, 257])
def test_packed_sum_replays_padded_rows_and_partial_batch(width):
    x = (torch.arange(227 * width, dtype=torch.float32) % 37 - 19).view(227, width)
    source, _, _ = emit(sum_rows, x, max_blocks=56, capacity=128 * 1024)
    assert '"ONEPT_B32"' in source and "valid_rows = T.min(" in source
    assert ("T.view(" in source) == (width % 64 != 0)
    expected = sum_rows(x)
    torch.testing.assert_close(
        execute(source, x, expected.shape), expected, rtol=0, atol=0
    )


@pytest.mark.parametrize("rows", [1, 13])
@pytest.mark.parametrize("width", [63, 64, 65, 128, 129, 256, 257, 768, 4096])
@pytest.mark.parametrize("fn", [sum_rows, square_sum_keepdim])
def test_row_sum_replays_reduction_and_has_no_tail_or_row_overrun(rows, width, fn):
    x = (torch.arange(rows * width, dtype=torch.float32) % 37 - 19).view(rows, width)
    source, args, graph = emit(fn, x)
    assert args == [graph.graph_input_names[0], graph.get_output_names()[0]]
    assert f"T.Kernel({min(rows, 8)})" in source
    assert ("T.simd.vmul" in source) == (fn is square_sum_keepdim)
    assert "T.simd.vcadd" in source and "T.simd.vsts" in source
    loop = "unroll" if width <= 256 else "serial"
    assert f"for chunk in T.{loop}({(width + 63) // 64}):" in source
    expected = fn(x)
    torch.testing.assert_close(
        execute(source, x, expected.shape), expected, rtol=0, atol=0
    )


@pytest.mark.parametrize("width", [31, 64, 65])
@pytest.mark.parametrize(
    "fn, finish, identity",
    [
        (sum_rows, "vcadd", "0.0"),
        (lambda x: x.amax(-1), "vcmax", 'float("-inf")'),
        (lambda x: x.amin(-1), "vcmin", 'float("inf")'),
    ],
)
def test_row_reduction_masks_only_the_current_input(width, fn, finish, identity):
    # Poison the unread UB suffix in CpuReduction. A zero-filled suffix
    # would hide errors for sums and for extrema of the wrong sign.
    x = torch.ones(7, width)
    x[1::2].neg_()
    source, _, _ = emit(fn, x)
    if width <= 64:
        assert f"T.simd.{finish}(" in source
        assert ", mask)" in source.split(f"T.simd.{finish}(", 1)[1].splitlines()[0]
        assert "accumulator" not in source and "identity" not in source
    else:
        assert f"identity = T.simd.vdup({identity}," in source
        assert ", identity, mask)" in source
        assert f"T.simd.{finish}(accumulator, full_mask)" in source
    expected = fn(x)
    torch.testing.assert_close(
        execute(source, x, expected.shape), expected, rtol=0, atol=0
    )


@pytest.mark.parametrize("width", [2, 65, 129, 256, 257, 1025])
def test_amin_ignores_inactive_lanes_and_keeps_the_last_value(width):
    x = torch.arange(1, 7 * width + 1, dtype=torch.float32).view(7, width)
    x[0, -1] = torch.nan
    x[1, -1] = -torch.inf
    x[2].fill_(torch.inf)
    x[3, -1] = 0.125
    # Keep short reductions as Loop IR reductions when testing the row template.
    with config.patch(unroll_reductions_threshold=0):
        source, _, _ = emit(lambda t: t.amin(-1), x)
    expected = x.amin(-1)
    torch.testing.assert_close(
        execute(source, x, expected.shape), expected, rtol=0, atol=0, equal_nan=True
    )


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16, torch.bool]
)
def test_row_view_at_int32_bit_count_boundary(dtype):
    from torch._inductor.codecache import PyCodeCache
    from torch._subclasses.fake_tensor import FakeTensorMode

    # Exactly 256 MiB. Parsing the generated PrimFunc used to overflow even
    # though the element offsets fit int32. No large CPU allocation is needed.
    with FakeTensorMode():
        x = torch.empty((2**28 // (4096 * dtype.itemsize), 4096), dtype=dtype)
    source, _, _ = emit(lambda t: t.float().sum(-1), x)
    assert PyCodeCache.load(source).main is not None


@pytest.mark.parametrize("input_shape", [(1, 13, 2, 32), (1, 13, 64)])
def test_rank_four_abs_amax_replays_contiguous_rows(input_shape):
    def abs_amax(x):
        return x.view(1, 13, 2, 32).abs().amax(-1, keepdim=True)

    x = -torch.arange(1, 833, dtype=torch.float32).view(input_shape)
    source, _, _ = emit(abs_amax, x)
    assert 'T.Tensor((832,), "float32", in_ptr0.data)' in source
    assert "T.simd.vabs" in source and "T.simd.vcmax" in source
    expected = abs_amax(x)
    assert expected.shape == (1, 13, 2, 1)
    torch.testing.assert_close(
        execute(source, x, expected.shape), expected, rtol=0, atol=0
    )


@pytest.mark.parametrize(
    ("fn", "x", "message"),
    [
        (sum_rows, torch.empty((129, 13)).T, "requires contiguous buffers"),
        (sum_rows, torch.empty((14, 129))[1:], "zero storage offset"),
        (lambda x: x.sum(0), torch.empty((13, 129)), "same-row dense accesses"),
        (
            lambda x: x.prod(-1),
            torch.empty((13, 129), dtype=torch.float16),
            "requires an FP32 sum",
        ),
        (sum_rows, torch.empty((13, 129), dtype=torch.float16), "requires an FP32 sum"),
        (
            lambda x: x.float().sum(-1),
            torch.empty((13, 4097), dtype=torch.float16),
            "single dense FP32 row",
        ),
    ],
)
def test_unsupported_reduction_layout_or_kind_is_rejected(fn, x, message):
    with pytest.raises(NotImplementedError, match=message):
        emit(fn, x)


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("fn", [sum_rows, square_sum_keepdim])
def test_real_row_sum_lowers_without_device_compilation(
    target, fn, tmp_path, monkeypatch
):
    from tilelang.engine.lower import lower
    from torch._inductor.codecache import PyCodeCache

    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    for rows, width in ((1, 64), (13, 129)):
        source, _, _ = emit(fn, torch.empty(rows, width))
        artifact = lower(
            PyCodeCache.load(source).main,
            target=target,
            enable_host_codegen=False,
            enable_device_compile=False,
        )
        assert "vcadd" in artifact.kernel_source
        assert ("vmul" in artifact.kernel_source) == (fn is square_sum_keepdim)


@pytest.mark.npu
@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("fn", [sum_rows, square_sum_keepdim])
@pytest.mark.parametrize(
    "shape", [(1, 64), (13, 63), (13, 65), (13, 129), (57, 257), (3, 4096)]
)
def test_compiled_row_sum_launches_one_kernel(target, fn, shape, tmp_path, monkeypatch):
    tlcn.install()
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    values = torch.arange(shape[0] * shape[1], dtype=torch.float32)
    x = (values.remainder(37) - 17).view(shape) / 8
    with config.patch(force_disable_caches=True), torch.inference_mode():
        compiled = torch.compile(
            fn,
            backend="inductor",
            fullgraph=True,
            dynamic=False,
            options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
        )
        output, (wrapper,) = run_and_get_code(compiled, x.npu())

    (tmp_path / "wrapper.py").write_text(wrapper)
    torch.testing.assert_close(output.cpu(), fn(x), rtol=0, atol=0)
    assert wrapper.count(" = _tlcn_compile_kernel(") == 1
    assert "T.simd.vcadd" in wrapper
    assert ("T.simd.vmul" in wrapper) == (fn is square_sum_keepdim)
