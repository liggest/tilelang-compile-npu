"""Write eligible producers into concat storage, with a native fallback."""

import torch
from torch._inductor import config, ir
from torch._inductor.virtualized import V

from ..codegen.indexing import FLOAT_DTYPES, static_sizes
from .indexing import try_gather_concat


def _can_write_concat_slices(inputs, dim):
    if (
        len(inputs) < 2
        or dim not in (1, -1)
        or not V.graph.is_inference
        or config.comprehensive_padding
    ):
        return False
    dtype = inputs[0].get_dtype()
    if dtype not in FLOAT_DTYPES:
        return False
    current_node = V.graph.current_node
    if current_node is None or current_node.target is not torch.ops.aten.cat.default:
        return False
    fx_inputs = (
        current_node.args[0]
        if current_node.args
        else current_node.kwargs.get("tensors")
    )
    if not isinstance(fx_inputs, (tuple, list)) or len(fx_inputs) != len(inputs):
        return False

    producers = set()
    output_width = 0
    for value, node in zip(inputs, fx_inputs, strict=True):
        if (
            not isinstance(value, ir.TensorBox)
            or not isinstance(value.data, ir.StorageBox)
            or value.get_dtype() != dtype
            or value.get_device() != inputs[0].get_device()
            or not isinstance(node, torch.fx.Node)
        ):
            return False
        # An FX view may have one user while other names still share storage.
        schema = getattr(node.target, "_schema", None)
        if (
            len(node.users) != 1
            or schema is None
            or len(schema.returns) != 1
            or schema.returns[0].alias_info is not None
        ):
            return False
        try:
            shape = static_sizes(value.get_size())
        except NotImplementedError:
            return False
        if len(shape) != 2 or min(shape) < 1 or shape[0] != inputs[0].get_size()[0]:
            return False
        output_width += shape[1]
        producer = value.data.data
        if id(producer) in producers:
            return False
        producers.add(id(producer))
        direct = isinstance(producer, ir.Pointwise) or (
            isinstance(producer, ir.ComputedBuffer)
            and isinstance(producer.get_layout(), ir.FlexibleLayout)
            and isinstance(producer.data, ir.Pointwise)
        )
        if not direct:
            return False
    return shape[0] * output_width <= torch.iinfo(torch.int32).max


def register_concat_lowering():
    from torch._inductor import lowering
    from torch_npu._inductor.lowering_patch import install_device_lowering_dispatch

    cat = torch.ops.aten.cat.default
    native = lowering.fallback_handler(cat, add_to_fallback_set=False)

    def lower_cat(inputs, dim=0):
        gather_concat = try_gather_concat(inputs, dim)
        if gather_concat is not None:
            return gather_concat
        if _can_write_concat_slices(inputs, dim):
            return ir.TensorBox(ir.ConcatKernel.create(inputs, 1))
        return native(inputs, dim)

    lowering.lowerings[cat] = lower_cat
    install_device_lowering_dispatch((cat,))
