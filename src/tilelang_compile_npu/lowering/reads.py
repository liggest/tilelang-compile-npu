"""Checked, read-only copies on static dense NPU tensors."""

from functools import partial
from math import isfinite, prod

import sympy
import torch
from torch._inductor import ir
from torch._inductor.virtualized import V

from ..codegen.indexing import FLOAT_DTYPES
from ..codegen.reads import read_source
from .indexing import _contiguous_shape, _storage_buffer


class ReadBuffer(ir.ExternKernelOut):
    def __init__(self, inputs, shape, output, **kwargs):
        self.source_shape = shape
        self.output_shape = output
        self.read_options = kwargs
        x = inputs[0]
        super().__init__(
            ir.FixedLayout(x.get_device(), x.get_dtype(), list(output)), inputs
        )

    def codegen(self, wrapper):
        device = self.get_device()
        backend = V.graph.scheduler.get_backend(device)
        cores = torch.npu.get_device_properties(device.index).vector_core_num
        source = read_source(
            self.source_shape,
            self.output_shape,
            FLOAT_DTYPES[self.get_dtype()],
            cores,
            **self.read_options,
        )
        name = "gather" if len(self.inputs) == 2 else "constant_pad_nd"
        args = [tensor.codegen_reference() for tensor in self.inputs]
        wrapper.generate_tilelang_call(
            source, backend.compile_options, self, (name,), [*args, self.get_name()]
        )


def _create(inputs, shape, output, **options):
    # Leave room for the rounded-up, grid-stride lane and address arithmetic.
    if (
        min(output) < 1
        or max(prod(shape), prod(output)) > torch.iinfo(torch.int32).max // 2
    ):
        return None
    for tensor in inputs:
        layout = tensor.get_layout()
        if isinstance(layout, ir.FlexibleLayout):
            tensor.freeze_layout_with_exact_strides(layout.stride)
    return ir.TensorBox.create(ReadBuffer(inputs, shape, output, **options))


def _gather(x, dim, index, *, sparse_grad=False):
    if (
        not V.graph.is_inference
        or x.get_dtype() not in FLOAT_DTYPES
        or index.get_dtype() not in (torch.int32, torch.int64)
        or index.get_device() != x.get_device()
    ):
        return None
    x.realize()
    index.realize()
    data, ids = map(_storage_buffer, (x, index))
    shape, output = map(_contiguous_shape, (data, ids))
    if (
        shape is None
        or output is None
        or len(output) != len(shape)
        or not -len(shape) <= dim < len(shape)
    ):
        return None
    dim %= len(shape)
    if any(n > shape[d] for d, n in enumerate(output) if d != dim):
        return None
    return _create(
        [data, ids],
        shape,
        output,
        axis=dim,
        index_dtype="int64" if ids.get_dtype() == torch.int64 else "int32",
    )


def _constant_pad_nd(x, pad, value=0):
    if (
        not V.graph.is_inference
        or x.get_dtype() not in FLOAT_DTYPES
        or not isinstance(value, (float, int))
        or not isfinite(value)
        or abs(value) > torch.finfo(x.get_dtype()).max
        or len(pad) % 2
    ):
        return None
    x.realize()
    data = _storage_buffer(x)
    shape = _contiguous_shape(data)
    if shape is None or len(pad) > 2 * len(shape):
        return None
    # Padding pairs start at the innermost dimension. A negative side crops.
    if not all(isinstance(p, (int, sympy.Integer)) for p in pad):
        return None
    sides = list(map(int, pad))
    left = [0] * len(shape)
    output = list(shape)
    for i, (low, high) in enumerate(zip(sides[::2], sides[1::2], strict=True), 1):
        if shape[-i] + min(low, 0) + min(high, 0) < 0:
            return None
        left[-i] = low
        output[-i] += low + high
    return _create([data], shape, tuple(output), offsets=left, fill=float(value))


def register_read_lowerings():
    from torch._inductor import lowering
    from torch_npu._inductor.lowering_patch import install_device_lowering_dispatch

    def lower(try_read, native, *args, **kwargs):
        result = try_read(*args, **kwargs)
        return native(*args, **kwargs) if result is None else result

    reads = {
        torch.ops.aten.gather.default: _gather,
        torch.ops.aten.constant_pad_nd.default: _constant_pad_nd,
    }
    for op, try_read in reads.items():
        native = lowering.fallback_handler(op, add_to_fallback_set=False)
        lowering.lowerings[op] = partial(lower, try_read, native)
    install_device_lowering_dispatch(reads)
