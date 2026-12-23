"""Names and numeric formatting shared by the two operator reports."""

LABELS = {
    "eager": "Eager",
    "npugraph_ex": "npugraph_ex",
    "triton": "Triton",
    "ascend": "Ascend",
    "pto": "PTO",
}

OP_NAMES = {
    "linear": "Linear",
    "sigmoid": "Sigmoid",
    "relu": "ReLU",
    "embedding_bag": "EmbeddingBag",
}


def op_name(node):
    return OP_NAMES.get(node["target"], node["target"])


def fmt(value, *, delta=False):
    if value is None:
        return "N/A"
    return f"{value:+.3f}" if delta and abs(value) >= 0.0005 else f"{value:z.3f}"
