"""NPU attention fusion, layout and graph capture helpers."""

import operator

import torch
from torch._inductor.custom_graph_pass import CustomGraphModulePass, get_hash_for_files


def attention_capture_args(args, kwargs):
    # On 950PR with CANN 9.2, async attention leaves a side stream unjoined
    # at capture_end (107025), even when dropout is disabled.
    op = torch.ops.npu.npu_fusion_attention.default
    names = [arg.name for arg in op._schema.arguments]
    keep_prob = names.index("keep_prob")
    sync = names.index("sync")
    prob = args[keep_prob] if len(args) > keep_prob else kwargs.get("keep_prob", 1.0)
    if not isinstance(prob, (int, float)) or prob != 1.0:
        return args, kwargs
    if len(args) > sync:
        return (*args[:sync], True, *args[sync + 1 :]), kwargs
    return args, {**kwargs, "sync": True}


def _swap_heads(node):
    return (
        node is not None
        and node.target == torch.ops.aten.permute.default
        and tuple(node.args[1]) == (0, 2, 1, 3)
    )


def _only_user(node):
    return next(iter(node.users)) if len(node.users) == 1 else None


class AttentionLayoutPass(CustomGraphModulePass):
    """Fuse per-head normalization and remove redundant attention transposes."""

    def uuid(self):
        from .codegen import rmsnorm_rope as codegen
        from .lowering import rmsnorm_rope as lowering

        return get_hash_for_files((__file__, lowering.__file__, codegen.__file__))

    def __call__(self, gm):
        graph = gm.graph
        if graph.find_nodes(
            op="call_function", target=torch.ops.npu.npu_rotary_mul.default
        ):
            from .lowering.rmsnorm_rope import rmsnorm_rope_patterns

            rmsnorm_rope_patterns().apply(gm)

        op = torch.ops.npu.npu_fusion_attention.default
        for attention in graph.find_nodes(op="call_function", target=op):
            args = attention.args
            # Plain inference with an optional attention mask. Leave positional
            # encodings, padding, dropout, sparse and variable-length calls alone.
            if (
                len(args) < 5
                or args[4] != "BNSD"
                or any(x is not None for x in args[5:7])
                or (len(args) > 9 and args[9] != 1.0)
                or len(args) > 13
                or attention.kwargs
                or not all(_swap_heads(x) for x in args[:3])
            ):
                continue
            inputs = [x.args[0] for x in args[:3]]
            if not all(_contiguous_npu(x) for x in inputs):
                continue
            score = _only_user(attention)
            if score is None or score.target != operator.getitem or score.args[1] != 0:
                continue
            permute = _only_user(score)
            if not _swap_heads(permute):
                continue
            clone = _only_user(permute)
            if (
                clone is None
                or clone.target != torch.ops.aten.clone.default
                or clone.kwargs.get("memory_format") != torch.contiguous_format
                or not _contiguous_npu(clone)
            ):
                continue
            # The score and its views are private. The BSND result is already
            # the fresh contiguous tensor requested by the clone.
            attention.args = (*inputs, args[3], "BSND", *args[5:])
            # Inductor constrains native calls to their recorded input
            # strides. The old BNSD strides no longer describe this call.
            if "eager_input_vals" in attention.meta:
                attention.meta["eager_input_vals"] = (
                    torch.fx.map_arg(attention.args, lambda node: node.meta["val"]),
                    {},
                )
            score.meta["val"] = clone.meta["val"]
            if "tensor_meta" in clone.meta:
                score.meta["tensor_meta"] = clone.meta["tensor_meta"]
            attention.meta["val"] = (score.meta["val"], *attention.meta["val"][1:])
            clone.replace_all_uses_with(score)
            graph.erase_node(clone)
            graph.erase_node(permute)
            for view in dict.fromkeys(args[:3]):
                if not view.users:
                    graph.erase_node(view)


def _contiguous_npu(node):
    val = node.meta.get("val")
    return (
        isinstance(val, torch.Tensor)
        and val.device.type == "npu"
        and val.ndim == 4
        and all(isinstance(size, int) for size in val.shape)
        and val.is_contiguous()
    )
