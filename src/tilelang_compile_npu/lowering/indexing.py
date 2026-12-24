"""Keep native indexing unless its sole concat consumer can absorb it."""

from math import prod

import torch
from torch._inductor import ir
from torch._inductor.virtualized import V
from torch._prims_common import check_contiguous_sizes_strides

from ..codegen.gather import gather_concat_source
from ..codegen.indexing import FLOAT_DTYPES, static_sizes


class GatherConcatBuffer(ir.ExternKernelOut):
    def __init__(self, leading, data, indices, shape, count, prefix_width):
        self.source_shape = shape
        self.count = count
        self.prefix_width = prefix_width
        super().__init__(
            ir.FixedLayout(
                data.get_device(), data.get_dtype(), [shape[0], prefix_width + count]
            ),
            [data, *indices, leading],
        )

    def codegen(self, wrapper):
        device = self.get_device()
        backend = V.graph.scheduler.get_backend(device)
        cores = torch.npu.get_device_properties(device.index).vector_core_num
        source = gather_concat_source(
            self.source_shape,
            self.count,
            self.prefix_width,
            FLOAT_DTYPES[self.get_dtype()],
            cores,
        )
        args = [tensor.codegen_reference() for tensor in self.inputs]
        wrapper.generate_tilelang_call(
            source,
            backend.compile_options,
            self,
            ("gather", "concat"),
            [*args, self.get_name()],
        )


def _storage_buffer(value):
    if isinstance(value, ir.TensorBox) and isinstance(value.data, ir.StorageBox):
        return value.data.data
    return value


def _contiguous_shape(buffer):
    if not isinstance(buffer, ir.Buffer):
        return None
    layout = buffer.get_layout()
    if (
        not isinstance(layout, (ir.FixedLayout, ir.FlexibleLayout))
        or layout.offset != 0
        or V.graph.graph_input_storage_offsets.get(buffer.get_name(), 0) != 0
    ):
        return None
    try:
        shape = static_sizes(layout.size)
        stride = static_sizes(layout.stride)
    except NotImplementedError:
        return None
    if shape and all(shape) and check_contiguous_sizes_strides(shape, stride):
        return shape
    return None


def _freeze_contiguous_layout(buffer):
    # These kernels address dense rows. freeze_layout() could still pad them.
    # Exact strides disable padding for this producer across all its users.
    # A later consumer requiring incompatible strides may need a copy, so
    # only freeze after all eligibility checks have passed.
    layout = buffer.get_layout()
    if isinstance(layout, ir.FlexibleLayout):
        buffer.freeze_layout_with_exact_strides(layout.stride)


def try_gather_concat(inputs, dim):
    if len(inputs) != 2 or dim not in (1, -1) or not V.graph.is_inference:
        return None
    leading, index = map(_storage_buffer, inputs)
    if (
        not isinstance(index, ir.FallbackKernel)
        or index.op_overload is not torch.ops.aten.index.Tensor
        or index.unbacked_bindings
    ):
        return None
    node = V.graph.current_node
    if node is None or node.target is not torch.ops.aten.cat.default:
        return None
    operands = node.args[0] if node.args else node.kwargs.get("tensors")
    if (
        not isinstance(operands, (list, tuple))
        or len(operands) != 2
        or not isinstance(operands[1], torch.fx.Node)
        or operands[1].target is not torch.ops.aten.index.Tensor
        or len(operands[1].users) != 1
    ):
        return None
    args, kwargs = index.unflatten_args(index.inputs, index.constant_args)
    if kwargs or len(args) != 2:
        return None
    data, indices = args
    if isinstance(leading, ir.Pointwise):
        # A lazy prefix has no layout yet. Inspect its shape without forcing
        # a buffer on a path that may still fall back to native concat.
        try:
            leading_shape = static_sizes(leading.get_size())
        except NotImplementedError:
            return None
    else:
        leading_shape = _contiguous_shape(leading)
    shape = _contiguous_shape(data)
    if (
        leading_shape is None
        or len(leading_shape) != 2
        or leading_shape[1] == 0
        or shape is None
        or len(shape) < 2
        or leading_shape[0] != shape[0]
        or leading.get_device() != data.get_device()
        or leading.get_dtype() != data.get_dtype()
        or data.get_dtype() not in FLOAT_DTYPES
        or len(indices) != len(shape)
        or indices[0] is not None
    ):
        return None
    index_shape = _contiguous_shape(indices[1])
    if index_shape is None or len(index_shape) != 1:
        return None
    for tensor in indices[1:]:
        if (
            _contiguous_shape(tensor) != index_shape
            or tensor.get_device() != data.get_device()
            or tensor.get_dtype() != torch.int64
        ):
            return None
    (count,) = index_shape
    rows, prefix_width = leading_shape
    # Keep the tiled lane arithmetic and the flattened input addresses in range.
    if (
        max(rows * (prefix_width + count), prod(shape))
        > torch.iinfo(torch.int32).max // 2
    ):
        return None
    if isinstance(leading, ir.Pointwise):
        inputs[0].realize()
        leading = _storage_buffer(inputs[0])
    for tensor in (leading, data, *indices[1:]):
        _freeze_contiguous_layout(tensor)
    return ir.TensorBox.create(
        GatherConcatBuffer(leading, data, indices[1:], shape, count, prefix_width)
    )


def register_index_lowerings():
    from torch._inductor import lowering
    from torch_npu._inductor.lowering_patch import install_device_lowering_dispatch

    # Both upstream lowerings introduce value-dependent addresses into
    # consumers. Keep the checked ATen reads as native NPU operations.
    ops = (torch.ops.aten.index.Tensor, torch.ops.aten.embedding.default)
    for op in ops:
        lowering.lowerings[op] = lowering.fallback_handler(
            op, add_to_fallback_set=False
        )
    install_device_lowering_dispatch(ops)
