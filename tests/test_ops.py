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
        self.compute.writeline(f"{register} = {expression}")
        return register

    def load(self, name, index):
        self.loaded.append(name)
        return self.emit(f"inputs[{name!r}]")

    def store(self, name, index, value, mode=None):
        assert name == "result" and mode is None
        self.output = value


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

    def vsub(self, left, right, mask):
        return self.binary(torch.sub, left, right, mask)

    def vmul(self, left, right, mask):
        return self.binary(torch.mul, left, right, mask)

    def vrelu(self, value, mask):
        self.active(mask)
        self.vector(value)
        return torch.where(mask, eager_npu_relu(value), 0.0)


def execute(emitter, inputs, *, result=None, valid=64):
    mask = torch.arange(64) < valid
    runtime = CpuSimd(mask)
    namespace = {"T": SimpleNamespace(simd=runtime), "mask": mask, "inputs": inputs}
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


@pytest.mark.parametrize("operation", ["add", "sub", "mul"])
def test_real_lowering_uses_actual_input_values(operation):
    emitter = lower_expression(getattr(lowering, operation))
    left = torch.linspace(-7, 9, 64)
    right = torch.linspace(5, -3, 64)
    actual, _ = execute(emitter, {"left": left, "right": right})
    assert emitter.loaded == ["left", "right"]
    assert_fp32_equal(actual, getattr(torch, operation)(left, right))


@pytest.mark.parametrize("operation", ["add", "sub", "mul"])
@pytest.mark.parametrize("scalar_left", [False, True])
def test_real_scalar_lowering_broadcasts_without_changing_operand_order(
    operation, scalar_left
):
    fn = getattr(lowering, operation)
    emitter = lower_expression(
        lambda left, right: fn(-2.5, left) if scalar_left else fn(left, -2.5)
    )
    values = torch.linspace(-5, 7, 64)
    actual, runtime = execute(emitter, {"left": values})
    eager = getattr(torch, operation)
    scalar = torch.full_like(values, -2.5)
    expected = eager(scalar, values) if scalar_left else eager(values, scalar)
    assert runtime.broadcasts.count(-2.5) == 1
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


@pytest.mark.parametrize("operation", ["add", "sub", "mul"])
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


@pytest.mark.parametrize("other", ["other", -0.0, -2.0, float("nan")])
def test_maximum_outside_relu_is_rejected(other):
    with pytest.raises(NotImplementedError, match="maximum"):
        OpsHarness().ops.maximum("input", other)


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


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float64, torch.int64, torch.bool]
)
def test_unsupported_constant_dtypes_are_rejected(dtype):
    with pytest.raises(NotImplementedError, match="constants"):
        OpsHarness().ops.constant(1, dtype)


@pytest.mark.parametrize(
    "operation, args",
    [
        ("sin", ("input",)),
        ("minimum", ("input", "other")),
        ("truediv", ("input", "other")),
        ("to_dtype", ("input", torch.float16)),
        ("where", ("condition", "input", "other")),
    ],
)
def test_unimplemented_ops_fail_with_the_actual_op_name(operation, args):
    with pytest.raises(NotImplementedError, match=f"ops.{operation}"):
        getattr(OpsHarness().ops, operation)(*args)
