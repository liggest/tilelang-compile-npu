"""Use the synchronous mask path for native attention during graph capture."""

from functools import wraps

import torch
from torch._inductor import config
from torch._inductor.virtualized import V

from ..attention import attention_capture_args


def register_attention_lowering():
    from torch._inductor import lowering

    op = torch.ops.npu.npu_fusion_attention.default
    native = lowering.fallback_handler(op, add_to_fallback_set=False)

    @wraps(native)
    def lower_attention(*args, **kwargs):
        if config.triton.cudagraphs and V.graph.is_inference:
            args, kwargs = attention_capture_args(args, kwargs)
        return native(*args, **kwargs)

    lowering.lowerings[op] = lower_attention
