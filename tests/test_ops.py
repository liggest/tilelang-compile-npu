"""CPU dataflow checks for real Inductor lowering and the fp32 ops handler.

These execute emitted SIMD calls on CPU. They do not establish NPU predicate,
compiler, or I/O behavior; device validation belongs to the kernel suite.
"""

from types import SimpleNamespace

import pytest
import sympy
import torch
from torch._inductor import ir, lowering, virtualized
from torch._inductor.codegen.common import OpOverrides
from torch._inductor.graph import GraphLowering
from torch._inductor.loop_body import LoopBody
from torch._inductor.utils import IndentedBuffer
from torch._inductor.virtualized import V

from tilelang_compile_npu.codegen.ops import TileLangOpsHandler


class OpsHarness:
    """Supply only the agreed buffer, register allocator, and register I/O."""

    def __init__(self):
        self.compute = IndentedBuffer()
        self.num_registers = 0
        self.output = None
        self.loaded = []
        self.ops = TileLangOpsHandler(emit=self.emit, load=self.load, store=self.store)

    def _new_register(self):
        name = f"reg{self.num_registers}"
        self.num_registers += 1
        return name

    def emit(self, expression):
        register = self._new_register()
        assert isinstance(expression, str)
        self.compute.writeline(f"{register} = {expression}")
        return register

    def load(self, name, index):
        self.loaded.append(name)
        return self.emit(f"inputs[{name!r}]")

    def store(self, name, index, value, mode=None):
        assert name == "result" and mode is None
        self.output = value


@pytest.mark.parametrize(
    "dtype, count",
    [
        (torch.float32, 1),
        (torch.bfloat16, 1),
        (torch.bool, 1),
        (torch.int32, 1),
        (torch.int64, 2),
    ],
)
def test_vector_store_reports_the_registers_read_after_packing(dtype, count):
    harness = OpsHarness()
    value = harness.ops.load_vector("src[offset]", dtype)
    statement, reads = harness.ops.render_vector_store("dst[offset]", value)
    assert len(reads) == count
    for line, register in zip(statement.splitlines(), reads, strict=True):
        assert line.split(", ")[1].removesuffix(")") == register
    if dtype == torch.bool:
        assert f"{reads[0]} = T.simd.vdup(" in harness.compute.getvalue()
    elif dtype == torch.int64:
        assert len(set(reads)) == 2
        assert "T.simd.vintlv(" in harness.compute.getvalue()


class CpuSimd:
    """Strict vector operands prevent CPU implicit scalar broadcast hiding bugs."""

    def __init__(self, mask):
        self.mask = mask
        self.broadcasts = []
        self.vector_ops = 0

    @staticmethod
    def vector(value):
        assert isinstance(value, torch.Tensor)
        assert value.shape == (64,) and value.dtype == torch.float32

    def active(self, mask):
        assert mask.shape == self.mask.shape and mask.dtype == torch.bool
        assert not torch.any(mask & ~self.mask)

    def vdup(self, value, dtype, mask):
        self.active(mask)
        assert dtype == "float32" and type(value) in (float, int)
        self.broadcasts.append(value)
        result = torch.full((64,), value, dtype=torch.float32)
        return torch.where(mask, result, 0.0)

    def binary(self, fn, left, right, mask):
        self.active(mask)
        self.vector(left)
        self.vector(right)
        self.vector_ops += 1
        return torch.where(mask, fn(left, right), 0.0)

    def vadd(self, left, right, mask):
        return self.binary(torch.add, left, right, mask)

    def vadds(self, vector, scalar, mask):
        return self.scalar_binary(torch.add, vector, scalar, mask)

    def vsub(self, left, right, mask):
        return self.binary(torch.sub, left, right, mask)

    def vmul(self, left, right, mask):
        return self.binary(torch.mul, left, right, mask)

    def fma(self, x, y, z, mask):
        self.active(mask)
        for value in (x, y, z):
            self.vector(value)
        return torch.where(mask, (x.double() * y + z).float(), 0.0)

    def vmuls(self, vector, scalar, mask):
        return self.scalar_binary(torch.mul, vector, scalar, mask)

    def scalar_binary(self, fn, vector, scalar, mask):
        self.active(mask)
        self.vector(vector)
        assert type(scalar) is float
        self.vector_ops += 1
        return torch.where(mask, fn(vector, scalar), 0.0)

    def vdiv(self, left, right, mask, *, precision=None):
        assert precision in (None, "exact", "ftz_true")
        if precision == "ftz_true":
            tiny = torch.finfo(torch.float32).tiny
            assert torch.all(right[mask].abs() >= tiny)
            left = torch.where(left.abs() < tiny, 0.0, left)
        return self.binary(torch.div, left, right, mask)

    def vcvt(self, value, dtype, mask, *, round=None):
        self.active(mask)
        if dtype == "int32":
            self.vector(value)
            fn = {
                "ROUND_R": torch.round,
                "ROUND_Z": torch.trunc,
                "ROUND_C": torch.ceil,
                "ROUND_F": torch.floor,
            }[round]
            converted = fn(value).int()
        else:
            assert dtype == "float32" and value.dtype == torch.int32 and round is None
            converted = value.float()
        return torch.where(mask, converted, 0)

    def vabs(self, value, mask):
        self.active(mask)
        self.vector(value)
        return torch.where(mask, value.abs(), 0.0)

    def vcmp(self, left, right, mask, *, op):
        self.active(mask)
        self.vector(left)
        self.vector(right)
        return getattr(torch, op)(left, right) & mask

    def vsel(self, left, right, condition):
        self.active(condition)
        self.vector(left)
        self.vector(right)
        return torch.where(condition, left, right)

    def vneg(self, value, mask):
        self.active(mask)
        self.vector(value)
        return torch.where(mask, -value, 0.0)

    def vln(self, value, mask, *, precision):
        self.active(mask)
        self.vector(value)
        assert precision == "ftz_true"
        return torch.where(mask, torch.log(value), 0.0)

    def vexp(self, value, mask, *, precision):
        self.active(mask)
        self.vector(value)
        assert precision == "ftz_true"
        result = torch.exp(value)
        result = torch.where(result < torch.finfo(value.dtype).tiny, 0.0, result)
        return torch.where(mask, result, 0.0)

    def vsqrt(self, value, mask, *, precision):
        self.active(mask)
        self.vector(value)
        assert precision in ("ftz_false", "ftz_true")
        if precision == "ftz_true":
            value = torch.where(
                value.abs() < torch.finfo(value.dtype).tiny, value * 0, value
            )
        return torch.where(mask, torch.sqrt(value), 0.0)

    def vmax(self, left, right, mask):
        return self.binary(torch.maximum, left, right, mask)

    def vmin(self, left, right, mask):
        return self.binary(torch.minimum, left, right, mask)

    def vrelu(self, value, mask):
        self.active(mask)
        self.vector(value)
        return torch.where(mask, eager_npu_relu(value), 0.0)


def execute(emitter, inputs, *, result=None, valid=64):
    mask = torch.arange(64) < valid
    runtime = CpuSimd(mask)
    namespace = {
        "fma": runtime.fma,
        "T": SimpleNamespace(simd=runtime),
        "mask": mask,
        "inputs": inputs,
    }
    exec(compile(emitter.compute.getvalue(), "<SIMD CPU dataflow>", "exec"), namespace)
    name = emitter.output if result is None else result
    assert isinstance(name, str)
    return namespace[name], runtime


def lower_expression(expression):
    """Use real ATen lowering functions, then native ComputedBuffer LoopBody."""
    graph = GraphLowering(
        torch.fx.symbolic_trace(lambda left, right: left + right), is_inference=True
    )
    graph.graph_inputs = {
        name: ir.InputBuffer(
            name=name,
            layout=ir.FixedLayout(torch.device("cpu"), torch.float32, [64]),
        )
        for name in ("left", "right")
    }
    emitter = OpsHarness()
    with V.set_graph_handler(graph):
        inputs = {
            name: ir.TensorBox.create(buffer)
            for name, buffer in graph.graph_inputs.items()
        }
        result = expression(inputs["left"], inputs["right"])
        output = ir.ComputedBuffer(
            name="result",
            layout=ir.FixedLayout(torch.device("cpu"), torch.float32, [64]),
            data=result.data.data,
        )
        graph.name_to_buffer["result"] = output
        _, body, _ = output.get_default_sizes_body()
        assert isinstance(body, LoopBody)
        with V.set_ops_handler(emitter.ops):
            body([sympy.Symbol("index", integer=True, nonnegative=True)], [])
    return emitter


def assert_fp32_equal(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    # assert_close treats +/-0 alike. Compare bits for every non-NaN lane.
    finite_or_inf = ~torch.isnan(expected)
    torch.testing.assert_close(
        actual.view(torch.int32)[finite_or_inf],
        expected.view(torch.int32)[finite_or_inf],
        rtol=0,
        atol=0,
    )


def eager_npu_relu(values):
    result = torch.relu(values)
    return torch.where(values == 0, torch.zeros_like(result), result)


@pytest.mark.parametrize("operation", ["add", "sub", "mul", "div"])
def test_real_lowering_uses_actual_input_values(operation):
    emitter = lower_expression(getattr(lowering, operation))
    left = torch.linspace(-7, 9, 64)
    right = torch.linspace(5, -3, 64)
    actual, _ = execute(emitter, {"left": left, "right": right})
    assert emitter.loaded == ["left", "right"]
    assert_fp32_equal(actual, getattr(torch, operation)(left, right))


@pytest.mark.parametrize("operation", ["add", "sub", "mul"])
@pytest.mark.parametrize("scalar_left", [False, True])
def test_real_scalar_lowering_preserves_operand_order(operation, scalar_left):
    fn = getattr(lowering, operation)
    emitter = lower_expression(
        lambda left, right: fn(-2.5, left) if scalar_left else fn(left, -2.5)
    )
    values = torch.linspace(-5, 7, 64)
    actual, runtime = execute(emitter, {"left": values})
    eager = getattr(torch, operation)
    scalar = torch.full_like(values, -2.5)
    expected = eager(scalar, values) if scalar_left else eager(values, scalar)
    if operation == "sub":
        assert runtime.broadcasts == [-2.5]
    else:
        assert f"T.simd.v{operation}s(" in emitter.compute.getvalue()
        assert not runtime.broadcasts
    assert emitter.loaded == ["left"]
    assert_fp32_equal(actual, expected)


def test_real_lowered_chain_keeps_intermediate_dataflow_and_rounding():
    emitter = lower_expression(
        lambda left, right: lowering.relu(
            lowering.sub(lowering.mul(lowering.add(left, right), -3), 1)
        )
    )
    left = torch.linspace(-9, 6, 64)
    right = torch.linspace(2, -4, 64)
    actual, runtime = execute(emitter, {"left": left, "right": right})
    assert runtime.vector_ops == 3
    assert_fp32_equal(actual, torch.relu((left + right) * -3 - 1))


@pytest.mark.parametrize("valid", [1, 7, 63, 64])
def test_relu_real_lowering_and_native_override_preserve_special_values(valid):
    values = torch.tensor(
        [float("nan"), -0.0, 0.0, -float("inf"), float("inf"), -1.0, 1.0, 2.0]
    ).repeat(8)
    emitter = lower_expression(lambda left, right: lowering.relu(left))
    actual, _ = execute(emitter, {"left": values}, valid=valid)
    assert_fp32_equal(actual[:valid], eager_npu_relu(values)[:valid])

    # Native OpOverrides.relu expands to maximum(x, constant(0, int32)).
    override = OpsHarness()
    register = override.load("left", 0)
    with V.set_ops_handler(override.ops):
        virtualized.ops.store("result", 0, OpOverrides.relu(register))
    actual, _ = execute(override, {"left": values}, valid=valid)
    assert_fp32_equal(actual[:valid], eager_npu_relu(values)[:valid])


@pytest.mark.parametrize("operation", ["add", "sub", "mul", "div"])
def test_special_values_on_both_operands_match_eager(operation):
    limit = torch.finfo(torch.float32).max
    values = torch.tensor(
        [float("nan"), -float("inf"), -limit, -0.0, 0.0, 1.0, limit, float("inf")]
    )
    left = values.repeat_interleave(8)
    right = values.repeat(8)
    emitter = lower_expression(getattr(lowering, operation))
    actual, _ = execute(emitter, {"left": left, "right": right})
    assert_fp32_equal(actual, getattr(torch, operation)(left, right))


@pytest.mark.parametrize("scalar", [float("nan"), float("inf"), -float("inf"), -0.0])
@pytest.mark.parametrize("operation", ["add", "sub", "mul"])
def test_nonfinite_and_signed_zero_constants_are_executable_literals(scalar, operation):
    emitter = OpsHarness()
    register = emitter.load("left", 0)
    constant = emitter.ops.constant(scalar)
    assert type(constant) is float
    result = getattr(emitter.ops, operation)(register, constant)
    values = torch.tensor([float("nan"), -0.0, 0.0, -1.0, 1.0, -2.0, 2.0, 3.0]).repeat(
        8
    )
    actual, runtime = execute(emitter, {"left": values}, result=result)
    if operation != "sub" and scalar == 0:
        assert f"T.simd.v{operation}s({register}, -0.0, mask)" in (
            emitter.compute.getvalue()
        )
        assert not runtime.broadcasts
    else:
        assert runtime.broadcasts
    assert_fp32_equal(
        actual, getattr(torch, operation)(values, torch.full_like(values, scalar))
    )


@pytest.mark.parametrize("scalar_left", [False, True])
def test_positive_zero_maximum_uses_npu_relu_semantics(scalar_left):
    emitter = OpsHarness()
    value = emitter.load("left", 0)
    result = (
        emitter.ops.maximum(0.0, value)
        if scalar_left
        else emitter.ops.maximum(value, 0.0)
    )
    inputs = torch.tensor([float("nan"), -0.0, 0.0, -1.0, 1.0, -2.0, 2.0, 3.0]).repeat(
        8
    )
    actual, _ = execute(emitter, {"left": inputs}, result=result)
    assert_fp32_equal(actual, eager_npu_relu(inputs))


def test_true_maximum_propagates_nan_and_compares_valid_lanes():
    left = torch.tensor(
        [-3.0, 5.0, float("nan"), 3.0, float("nan"), -0.0, 0.0, float("-inf")]
    ).repeat(8)
    right = torch.tensor(
        [2.0, -5.0, 1.0, float("nan"), float("nan"), 0.0, -0.0, float("inf")]
    ).repeat(8)
    emitter = lower_expression(lowering.maximum)
    actual, _ = execute(emitter, {"left": left, "right": right}, valid=9)
    torch.testing.assert_close(
        actual[:9], torch.maximum(left, right)[:9], rtol=0, atol=0, equal_nan=True
    )
    assert "T.simd.vmax(" in emitter.compute.getvalue()


def test_minimum_propagates_nan_and_preserves_the_active_lanes():
    left = torch.tensor([-3.0, 5.0, float("nan"), 3.0, -0.0, 0.0]).repeat(11)[:64]
    right = torch.tensor([2.0, -5.0, 1.0, float("nan"), 0.0, -0.0]).repeat(11)[:64]
    emitter = lower_expression(lowering.minimum)
    actual, _ = execute(emitter, {"left": left, "right": right}, valid=59)
    expected = torch.minimum(left, right)
    torch.testing.assert_close(
        actual[:59], expected[:59], rtol=0, atol=0, equal_nan=True
    )
    assert "T.simd.vmin(" in emitter.compute.getvalue()


@pytest.mark.parametrize("other", [-0.0, -2.0, float("nan")])
def test_maximum_with_non_relu_literal(other):
    emitter = OpsHarness()
    result = emitter.ops.maximum(emitter.load("left", 0), other)
    values = torch.linspace(-4, 4, 64)
    actual, _ = execute(emitter, {"left": values}, result=result)
    assert_fp32_equal(actual, torch.maximum(values, torch.full_like(values, other)))


@pytest.mark.parametrize(
    "operation, intrinsics",
    [
        ("neg", ("vneg",)),
        ("exp", ("vexp",)),
        ("log", ("vln",)),
        ("sqrt", ("vsqrt",)),
        ("rsqrt", ("vsqrt", "vdiv")),
        ("reciprocal", ("vdiv",)),
    ],
)
def test_native_unary_math_lowering_with_tail(operation, intrinsics):
    lower = lowering.lowerings[getattr(torch.ops.aten, operation).default]
    emitter = lower_expression(lambda left, right: lower(left))
    inputs = torch.tensor(
        [3.0, 0.125, 2.0, -1.0, -0.0, 0.0, float("inf"), float("nan"), -90.0]
    ).repeat(8)[:64]
    actual, _ = execute(emitter, {"left": inputs}, valid=9)
    expected = getattr(torch, operation)(inputs)
    if operation == "exp":
        # NPU eager flushes exp(-90) even though it is representable in FP32.
        expected[8] = 0.0
    torch.testing.assert_close(
        actual[:9], expected[:9], rtol=2e-7, atol=0, equal_nan=True
    )
    for intrinsic in intrinsics:
        assert f"T.simd.{intrinsic}(" in emitter.compute.getvalue()
    if operation == "sqrt":
        assert "precision='ftz_false'" in emitter.compute.getvalue()
    elif operation == "rsqrt":
        assert "precision='ftz_true'" in emitter.compute.getvalue()
        assert 'precision="exact"' in emitter.compute.getvalue()
    assert torch.all(actual[9:] == 0)


@pytest.mark.parametrize("scalar", [3.5e38, -3.5e38])
def test_fp32_overflow_constants_become_infinity_literals(scalar):
    emitter = OpsHarness()
    register = emitter.load("left", 0)
    result = emitter.ops.add(register, emitter.ops.constant(scalar))
    values = torch.ones(64)
    actual, _ = execute(emitter, {"left": values}, result=result)
    assert_fp32_equal(actual, values + scalar)
    assert (
        "float('inf')" in emitter.compute.getvalue()
        or "float('-inf')" in emitter.compute.getvalue()
    )


def test_scalar_instruction_uses_canonical_fp32_literal():
    emitter = lower_expression(lambda left, right: lowering.mul(left, 0.1))
    values = torch.linspace(-7, 9, 64)
    actual, runtime = execute(emitter, {"left": values}, valid=13)
    assert "T.simd.vmuls(reg0, 0.10000000149011612, mask)" in (
        emitter.compute.getvalue()
    )
    assert not runtime.broadcasts
    assert_fp32_equal(actual[:13], (values * 0.1)[:13])


def test_constants_are_literals_until_an_operation_needs_a_register():
    emitter = OpsHarness()
    left = emitter.ops.constant(2)
    right = emitter.ops.constant(-3)
    assert left == 2.0 and right == -3.0
    assert emitter.compute.getvalue() == ""
    result = emitter.ops.mul(left, right)
    actual, runtime = execute(emitter, {}, result=result)
    assert runtime.broadcasts == [2.0, -3.0]
    assert_fp32_equal(actual, torch.full((64,), -6.0))


@pytest.mark.parametrize("dtype", [torch.float64, torch.int16, torch.bool])
def test_unsupported_constant_dtypes_are_rejected(dtype):
    with pytest.raises(NotImplementedError, match="constants"):
        OpsHarness().ops.constant(1, dtype)


@pytest.mark.parametrize(
    "operation, args",
    [
        ("sin", ("input",)),
        ("masked", ("mask", lambda: None, 0.0)),
        ("index_expr", (sympy.Symbol("i"), torch.int64)),
        ("floordiv", ("input", "other")),
        ("to_dtype", ("input", torch.float64)),
        ("to_dtype", ("input", torch.float32, torch.int16)),
        ("pow", ("input", "other")),
    ],
)
def test_unimplemented_ops_fail_with_the_actual_op_name(operation, args):
    with pytest.raises(NotImplementedError, match=f"ops.{operation}"):
        getattr(OpsHarness().ops, operation)(*args)


def test_predicates_stay_distinct_from_floating_registers():
    emitter = OpsHarness()
    ops = emitter.ops
    cond = ops.gt("x", 0.0)
    with pytest.raises(NotImplementedError, match="ops.where"):
        ops.where("x", 1.0, 0.0)
    with pytest.raises(NotImplementedError, match="broadcast"):
        ops.as_fp32(cond)
    converted = ops.to_dtype(cond, torch.float32, src_dtype=torch.bool)
    assert isinstance(converted, str)
    assert f'T.simd.vdup(1.0, "float32", {cond.name})' in emitter.compute.getvalue()
    assert "PK4_B32" not in emitter.compute.getvalue()


@pytest.mark.parametrize("op", ["and", "or", "xor", "not"])
def test_bitwise_rejects_non_predicate_operands(op):
    method = getattr(OpsHarness().ops, "bitwise_" + op)
    with pytest.raises(NotImplementedError, match="boolean operands"):
        method(*((1,) if op == "not" else (1, 2)))
