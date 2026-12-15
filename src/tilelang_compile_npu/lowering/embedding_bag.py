"""Lower unweighted sum and mean for dense inference embedding bags."""

import operator
from functools import partial

import torch
from torch._inductor import ir
from torch._inductor.virtualized import V

from ..codegen.embedding_bag import embedding_bag_source
from ..codegen.indexing import FLOAT_DTYPES
from .indexing import _contiguous_shape, _storage_buffer

_BAG_OPS = (
    torch.ops.aten._embedding_bag.default,
    torch.ops.aten._embedding_bag_forward_only.default,
)


class EmbeddingBagBuffer(ir.ExternKernelOut):
    def __init__(
        self, weight, indices, offsets, shape, count, bags, include_last_offset, mode
    ):
        self.table_shape = shape
        self.count = count
        self.bags = bags
        self.include_last_offset = include_last_offset
        self.mode = mode
        super().__init__(
            ir.FixedLayout(weight.get_device(), weight.get_dtype(), [bags, shape[1]]),
            [weight, indices, offsets],
        )

    def codegen(self, wrapper):
        device = self.get_device()
        backend = V.graph.scheduler.get_backend(device)
        cores = torch.npu.get_device_properties(device.index).vector_core_num
        index_dtype = "int64" if self.inputs[1].get_dtype() == torch.int64 else "int32"
        source = embedding_bag_source(
            self.table_shape,
            self.count,
            self.bags,
            index_dtype,
            self.include_last_offset,
            cores,
            dtype=FLOAT_DTYPES[self.get_dtype()],
            mode=self.mode,
        )
        args = [tensor.codegen_reference() for tensor in self.inputs]
        wrapper.generate_tilelang_call(
            source,
            backend.compile_options,
            self,
            ("embedding_bag",),
            [*args, self.get_name()],
        )


def _try_embedding_bag(
    weight,
    indices,
    offsets,
    scale_grad_by_freq=False,
    mode=0,
    sparse=False,
    per_sample_weights=None,
    include_last_offset=False,
    padding_idx=-1,
):
    if (
        mode not in (0, 1)
        or scale_grad_by_freq
        or sparse
        or per_sample_weights is not None
        or padding_idx != -1
        or weight.get_dtype() not in FLOAT_DTYPES
        or indices.get_dtype() not in (torch.int32, torch.int64)
        or indices.get_dtype() != offsets.get_dtype()
        or not weight.get_device() == indices.get_device() == offsets.get_device()
        or not V.graph.is_inference
    ):
        return None
    # The auxiliary ATen results have backend-specific semantics. Leave the
    # entire op native unless every consumer reads only the pooled embeddings.
    node = V.graph.current_node
    if (
        node is None
        or node.target not in _BAG_OPS
        or not node.users
        or any(
            user.target is not operator.getitem or user.args[1] != 0
            for user in node.users
        )
    ):
        return None
    inputs = tuple(map(_storage_buffer, (weight, indices, offsets)))
    shape, index_shape, offset_shape = map(_contiguous_shape, inputs)
    if (
        shape is None
        or len(shape) != 2
        or index_shape is None
        or len(index_shape) != 1
        or offset_shape is None
        or len(offset_shape) != 1
    ):
        return None
    rows, width = shape
    (count,) = index_shape
    bags = offset_shape[0] - int(include_last_offset)
    # Guard flattened addresses and the padded last tile before narrowing.
    if (
        bags < 1
        or max(rows * width, bags * width, count) > torch.iinfo(torch.int32).max // 2
    ):
        return None
    # Preserve the checked dense strides when comprehensive padding is enabled.
    for tensor in inputs:
        layout = tensor.get_layout()
        if isinstance(layout, ir.FlexibleLayout):
            tensor.freeze_layout_with_exact_strides(layout.stride)
    output = EmbeddingBagBuffer(*inputs, shape, count, bags, include_last_offset, mode)
    return ir.TensorBox.create(output), None, None, None


def _is_bag_offsets_iota(_args, kwargs, device_type):
    # The 2-D frontend constructs offsets with arange. Even a native bag
    # needs that integer producer, which TileLang cannot yet materialize.
    if getattr(kwargs.get("device"), "type", None) != device_type:
        return False
    node = V.graph.current_node
    return (
        V.graph.is_inference
        and node is not None
        and any(
            user.target in _BAG_OPS
            and (user.args[2:3] == (node,) or user.kwargs.get("offsets") is node)
            for user in node.users
        )
    )


def register_embedding_bag_lowering():
    from torch._inductor import lowering
    from torch_npu._inductor.lowering_patch import install_device_lowering_dispatch

    def lower_embedding_bag(native, *args, **kwargs):
        result = _try_embedding_bag(*args, **kwargs)
        return native(*args, **kwargs) if result is None else result

    for op in _BAG_OPS:
        native = lowering.fallback_handler(op, add_to_fallback_set=False)
        lowering.lowerings[op] = partial(lower_embedding_bag, native)
    iota = torch.ops.prims.iota.default
    lowering.lowerings[iota] = lowering.fallback_handler(
        iota, add_to_fallback_set=False
    )
    install_device_lowering_dispatch(
        (*_BAG_OPS, iota), extra_device_predicates={iota: _is_bag_offsets_iota}
    )
