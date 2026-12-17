"""Use the synchronous mask path for native attention during graph capture."""

from functools import wraps

import torch
from torch._inductor import config
from torch._inductor.virtualized import V


def register_attention_lowering():
    from torch._inductor import lowering

    op = torch.ops.npu.npu_fusion_attention.default
    native = lowering.fallback_handler(op, add_to_fallback_set=False)
    names = [arg.name for arg in op._schema.arguments]
    keep_prob = names.index("keep_prob")
    sync = names.index("sync")

    @wraps(native)
    def lower_attention(*args, **kwargs):
        # Even with dropout disabled, sync=False leaves a side stream unjoined
        # at capture_end on Ascend 950PR (CANN 9.2, error 107025).
        if config.triton.cudagraphs and V.graph.is_inference:
            prob = (
                args[keep_prob]
                if len(args) > keep_prob
                else kwargs.get("keep_prob", 1.0)
            )
            if prob == 1.0:
                if len(args) > sync:
                    args = (*args[:sync], True, *args[sync + 1 :])
                else:
                    kwargs["sync"] = True
        return native(*args, **kwargs)

    lowering.lowerings[op] = lower_attention
