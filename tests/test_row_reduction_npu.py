"""Exercise typed reductions through torch.compile and compare with device eager."""

import pytest
import torch
from torch._inductor import config
from torch._inductor.utils import run_and_get_code
from torch.utils._pytree import tree_leaves

import tilelang_compile_npu as tlcn

pytestmark = pytest.mark.npu


def check(fn, x, *params, kernels=1, native=None, exact=True, reference=None):
    tlcn.install()
    with config.patch(force_disable_caches=True), torch.inference_mode():
        for target in ("ascend", "pto"):
            compiled = torch.compile(
                fn,
                fullgraph=True,
                dynamic=False,
                options={
                    "npu_backend": "tilelang",
                    "tilelang_options": {"target": target},
                },
            )
            for i, data in enumerate((x, x.flip(-1))):
                args = tuple(
                    t.npu() if t is not None else None for t in (data, *params)
                )
                expected = (reference or fn)(*args)
                if i == 0:
                    actual, (wrapper,) = run_and_get_code(compiled, *args)
                    assert wrapper.count(" = _tlcn_compile_kernel(") == kernels
                    if native:
                        assert f"torch.ops.aten.{native}(" in wrapper
                    else:
                        assert "torch.ops.aten." not in wrapper
                else:
                    with torch._dynamo.config.patch(error_on_recompile=True):
                        actual = compiled(*args)
                for a, b in zip(
                    tree_leaves(actual), tree_leaves(expected), strict=True
                ):
                    a, b = a.cpu(), b.cpu()
                    tol = {"rtol": 0, "atol": 0} if exact else {}
                    torch.testing.assert_close(a, b, equal_nan=True, **tol)
                    if exact and a.dtype.is_floating_point:
                        zeros = b == 0
                        assert torch.equal(a[zeros].signbit(), b[zeros].signbit())


@pytest.mark.parametrize(
    "kind,width",
    [
        ("max", 1),
        ("max", 3),
        ("min", 7),
        ("max", 65),
        ("min", 4097),
        ("argmax", 129),
        ("argmin", 4097),
    ],
)
def test_ordered_extrema(kind, width, monkeypatch):
    if width > 4096:
        monkeypatch.setattr(
            "tilelang_compile_npu.scheduling.vector_ub_capacity", lambda _: 4096
        )
    x = torch.full((96, width), -1.0)
    x[0].fill_(-torch.inf)
    x[1].fill_(torch.nan)
    x[2, -1] = torch.inf
    for i, start in enumerate((0, 1, 63, 64, 127, 128, 4095)):
        if start < width - 1:
            x[i + 3, [start, -1]] = torch.tensor([-0.0, 0.0])
            x[i + 10, [start, -1]] = torch.nan
            x[i + 17, [start, -1]] = 9.0
    if "min" in kind:
        x = -x
    check(lambda t: getattr(t, kind)(-1, True), x, kernels=2 if width == 1 else 1)


@pytest.mark.parametrize("dtype", [torch.bool, torch.float16, torch.bfloat16])
def test_wide_any_tail_and_false_rows(dtype):
    x = torch.zeros(3, 65537, dtype=dtype)
    x[0, -1] = True
    x[1, 0] = True
    check(lambda t: t.any(-1), x)


def test_any_real_suffix_and_inlined_predicate():
    x = torch.zeros(3, 5, 13)
    x[1, -1, -1] = torch.inf
    x[2, 0, 0] = torch.nan
    check(lambda t: (t > 0).any((-2, -1), True), x)


@pytest.mark.parametrize("width", [31, 129, 4097])
def test_product_exceptional_intermediate_results(width, monkeypatch):
    if width > 4096:
        monkeypatch.setattr(
            "tilelang_compile_npu.scheduling.vector_ub_capacity", lambda _: 18432
        )
    x = torch.ones(8, width)
    x[0, 0] = -0.0
    x[1, [0, -1]] = torch.tensor([0.0, torch.inf])
    x[2, 0] = torch.nan
    a, b = 2.0**100, 2.0**-100
    for i, cols in enumerate(
        (
            [0, 1, 2, 3],
            [0, 1, width - 2, width - 1],
            [0, width // 4, width // 2, width - 1],
        )
    ):
        x[i + 3, cols] = torch.tensor([a, b, a, b])
    x[6] = torch.linspace(0.99, 1.01, width)
    x[7, -1] = -1.0
    check(lambda t: t.prod(-1), x)


@pytest.mark.parametrize(
    "groups,gamma,beta",
    [(1, False, False), (4, True, False), (8, False, True), (2, True, True)],
)
def test_group_norm_centered_variance_preserves_all_outputs(groups, gamma, beta):
    shape = (2, 4, 8, 8) if groups == 2 else (2, 8, 5, 7)
    n, c, h, w = shape

    def model(x, weight, bias):
        return torch.ops.aten.native_group_norm(
            x, weight, bias, n, c, h * w, groups, 1e-5
        )

    x = 1024 + torch.randn(shape, generator=torch.Generator().manual_seed(9)) * 0.1
    x[0].fill_(1024)
    weight = torch.arange(1, c + 1, dtype=torch.float32) / c if gamma else None
    bias = torch.arange(c, dtype=torch.float32) / c if beta else None
    # At G=C a channel parameter is a row scalar and fuses into normalization.
    kernels = 2 if (gamma or beta) and groups != c else 1
    check(model, x, weight, bias, kernels=kernels, exact=False)


def test_index_consumers_keep_the_native_integer_sum():
    check(lambda x: x.argmax(-1).sum(-1), torch.randn(4, 65), native="sum.dim_IntList")


@pytest.mark.parametrize("kind", ["max", "min"])
def test_group_reduce_keeps_the_winning_partition_zero_sign(kind):
    x = torch.full((5, 4097), -1.0)
    x[3, [4008, 4060]] = torch.tensor([-0.0, 0.0])
    x[4, [3979, 4049]] = torch.tensor([-0.0, 0.0])
    if kind == "min":
        x = -x
    check(lambda t: getattr(t, kind)(-1), x, kernels=0, native=f"{kind}.dim")


@pytest.mark.parametrize(
    "fn",
    [
        lambda x: (x > 0).any(-1),
        lambda x: x.bool().any(-1),
        lambda x: x.float().argmax(-1),
        lambda x: x.float().prod(-1),
    ],
)
def test_integer_pointwise_producers_split_before_row(fn):
    x = torch.randint(-2, 2, (7, 33), dtype=torch.int32)
    check(fn, x, kernels=2)


@pytest.mark.parametrize("shape", [(1, 7, 1), (1, 1, 33)])
def test_multi_axis_repeated_slice_splits_before_row(shape):
    check(
        lambda x, y: (x > y).any((-2, -1)),
        torch.randn(5, 7, 33),
        torch.randn(shape),
        kernels=2,
    )


def test_consumers_of_index_and_bool_results():
    x = torch.randn(7, 33)
    check(lambda x: (x.argmax(-1) > 0).any(), x, kernels=3)
    check(lambda x: x.any(-1).sum(), x, native="sum.default")


@pytest.mark.parametrize("native", [True, False])
def test_arg_keepdim_matches_aten_metadata(native):
    def fn(x):
        return x.argmax(None, True), x.argmin(None, True)

    def reference(x):
        return x.argmax().reshape(1, 1), x.argmin().reshape(1, 1)

    check(
        fn,
        torch.randint(-4, 5, (7, 33), dtype=torch.int32 if native else torch.float16),
        kernels=0 if native else 1,
        native="argmax.default" if native else None,
        reference=reference,
    )


def test_group_norm_checks_inlined_reads_before_grouping():
    def normalize(x):
        return torch.ops.aten.native_group_norm(x, None, None, 2, 8, 35, 4, 1e-5)

    x = torch.randn(2, 8, 35)
    check(
        lambda x, y: normalize(x + y), x, torch.randn(1, 8, 1), kernels=2, exact=False
    )
    check(lambda x: normalize(x.float()), x.int(), kernels=2, exact=False)


@pytest.mark.parametrize("kind", ["any", "max", "min", "argmin", "prod", "amax"])
def test_compact_result_tail_keeps_rows_independent(kind):
    x = torch.randn((225, 256), generator=torch.Generator().manual_seed(813))
    if kind == "prod":
        x = 1 + x / 100
        x[1, [0, 128, 1, 129]] = torch.tensor([2.0**90, 2.0**90, 2.0**-90, 2.0**-90])
        x[2, -1] = -0.0
    else:
        x[::3] = 0
        x[1::5, -1] = torch.nan
        x[2::7, [0, -1]] = torch.inf
    x[-1] = 0
    x[-1, -1] = 1
    check(lambda t: getattr(t, kind)(-1), x)


@pytest.mark.parametrize("dtype", [torch.bool, torch.float16, torch.bfloat16])
def test_any_permuted_suffix_and_tail_batch(dtype):
    x = torch.zeros((225, 7, 11), dtype=dtype)
    x[1::3, 0, 0] = True
    x[-1, -1, -1] = True
    check(lambda t: t.any((-1, 1), keepdim=True), x)


@pytest.mark.parametrize("kind,width", [("any", 65), ("max", 129), ("prod", 257)])
def test_padded_input_does_not_read_neighbouring_rows(kind, width):
    x = torch.ones(225, width) if kind == "prod" else torch.zeros(225, width)
    x[1::3, 0] = -1.0
    x[2::3, -1] = 9.0
    x[4::7, -1] = torch.nan
    x[-1, -1] = 2.0
    check(lambda t: getattr(t, kind)(-1), x)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("width", [65, 65537])
def test_low_precision_index_only_extrema(dtype, width):
    x = torch.zeros(3 if width > 4096 else 225, width, dtype=dtype)
    x[::3, -1] = torch.finfo(dtype).tiny / 4
    x[1::3, [1, -1]] = torch.nan
    x[2::3, [2, -1]] = torch.inf
    x[2::3, [0, 1]] = -torch.inf
    check(lambda t: t.argmax(-1), x)
    check(lambda t: t.argmin(-1), x)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_index_extremum_observes_inlined_input_precision(dtype):
    x = torch.zeros(225, 65, dtype=dtype)
    x[:, -1] = torch.finfo(dtype).eps / 4
    check(lambda t: (t + 1).argmax(-1), x)


@pytest.mark.parametrize("rows,width", [(96, 8193), (224, 12288)])
def test_single_partition_product_beyond_8192(rows, width):
    x = (
        1
        + torch.randn((rows, width), generator=torch.Generator().manual_seed(89)) / 1024
    )
    x[0, [0, 64, 128, -1]] = torch.tensor([2.0**90, 2.0**90, 2.0**-90, 2.0**-90])
    x[1, -1] = -0.0
    x[2, [1, -1]] = torch.tensor([0.0, torch.inf])
    check(lambda t: t.prod(-1), x)
