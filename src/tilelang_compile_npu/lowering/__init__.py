"""Register TileLang lowering functions for Inductor's NPU device dispatch."""

from .matmul import register_matmul_lowerings
from .vector import register_vector_lowerings


def register_lowerings():
    register_matmul_lowerings()
    register_vector_lowerings()
