"""Register TileLang lowering functions for Inductor's NPU device dispatch."""

from .attention import register_attention_lowering
from .concat import register_concat_lowering
from .embedding_bag import register_embedding_bag_lowering
from .group_norm import register_group_norm_lowering
from .indexing import register_index_lowerings
from .layer_norm import register_layer_norm_lowering
from .matmul import register_matmul_lowerings
from .reads import register_read_lowerings
from .vector import register_vector_lowerings


def register_lowerings():
    register_attention_lowering()
    register_concat_lowering()
    register_embedding_bag_lowering()
    register_index_lowerings()
    register_read_lowerings()
    register_matmul_lowerings()
    register_layer_norm_lowering()
    register_group_norm_lowering()
    register_vector_lowerings()
