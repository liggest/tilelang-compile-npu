"""FP32 pointwise and fusion workloads from the stage 1 comparison."""

from benchmarks.cases import Case, Suite, normal_inputs

TOLERANCE = (1e-5, 1e-6)


def add(a, b):
    return a + b


def add_relu(a, b):
    return (a + b).relu()


def sub(a, b):
    return a - b


def mul(a, b):
    return a * b


def relu(x):
    return x.relu()


def chain(a, b):
    return ((a + b) * 0.5).relu()


def fusion(a, bias, multiplier):
    return ((a + bias) * multiplier).relu()


def fusion_outputs(a, bias, multiplier):
    intermediate = a + bias
    return intermediate, (intermediate * multiplier).relu()


SUITE = Suite(
    name="pointwise",
    cases={
        **{
            f"{name}_n{length}": Case(
                model, normal_inputs(*((length,),) * arity), TOLERANCE
            )
            for name, model, arity in (
                ("add", add, 2),
                ("sub", sub, 2),
                ("mul", mul, 2),
                ("relu", relu, 1),
                ("chain", chain, 2),
            )
            for length in (1024, 1025, 1048576)
        },
        "add_relu_n1024": Case(add_relu, normal_inputs((1024,), (1024,)), TOLERANCE),
        "bias_chain_2x3x65": Case(chain, normal_inputs((2, 3, 65), (65,)), TOLERANCE),
        "fusion_bias_2x3x65": Case(
            fusion, normal_inputs((2, 3, 65), (65,), ()), TOLERANCE
        ),
        "fusion_n1048576": Case(
            fusion, normal_inputs((1048576,), (1048576,), ()), TOLERANCE
        ),
        "fusion_outputs_n1025": Case(
            fusion_outputs, normal_inputs((1025,), (1025,), ()), TOLERANCE
        ),
    },
)
