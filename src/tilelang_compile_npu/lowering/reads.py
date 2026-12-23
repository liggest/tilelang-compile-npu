"""Preserve Inductor pointwise reads and fall back for unsupported layouts."""

from functools import partial
from math import isfinite, prod

import sympy
import torch
from torch._inductor import ir
from torch._inductor.virtualized import V

from ..codegen.indexing import FLOAT_DTYPES
from .indexing import _contiguous_shape, _storage_buffer


def _gather(x, dim, index, *, sparse_grad=False):
    if (
        not V.graph.is_inference
        or x.get_dtype() not in FLOAT_DTYPES
        or index.get_dtype() not in (torch.int32, torch.int64)
        or index.get_device() != x.get_device()
    ):
        return None
    x.realize()
    data, ids = map(_storage_buffer, (x, index))
    # A single SIMD producer can feed the SIMT gather through UB. Nested
    # indirect dependencies would require another SIMT phase first.
    if isinstance(ids, ir.Pointwise) and not any(
        dep.is_indirect() for dep in ids.get_reads()
    ):
        output = ids.get_size()
        if not all(isinstance(n, (int, sympy.Integer)) and n > 0 for n in output):
            return None
    else:
        index.realize()
        ids = _storage_buffer(index)
        output = _contiguous_shape(ids)
    shape = _contiguous_shape(data)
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
    # Preserve the upstream Pointwise and its checked indirect_indexing.
    # The scheduler can inline subsequent operations into the same LoopBody.
    from torch._inductor import lowering

    if max(prod(shape), prod(output)) > torch.iinfo(torch.int32).max // 2:
        return None
    for tensor in (data, ids):
        if isinstance(tensor, ir.Pointwise):
            continue
        layout = tensor.get_layout()
        if isinstance(layout, ir.FlexibleLayout):
            tensor.freeze_layout_with_exact_strides(layout.stride)
    return lowering.gather(x, dim, index, sparse_grad=sparse_grad)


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
    from torch._inductor import lowering

    # Inline regular pointwise producers in the masked subblock. A checked
    # indirect read must run even where the pad crops its result.
    data = _storage_buffer(x)
    if isinstance(data, ir.Pointwise) and any(
        dep.is_indirect() for dep in data.get_reads()
    ):
        # Padding only the gathered last axis leaves every direct row
        # coordinate in bounds. A crop must still check the discarded indices.
        node = V.graph.current_node
        producer = node.args[0] if node is not None and node.args else None
        if not (
            isinstance(producer, torch.fx.Node)
            and producer.target is torch.ops.aten.gather.default
            and producer.args[1] in (-1, len(data.get_size()) - 1)
            and not any(pad[2:])
            and all(isinstance(p, (int, sympy.Integer)) and p >= 0 for p in pad)
        ):
            x.realize()
            data = _storage_buffer(x)
    if isinstance(data, ir.Pointwise):
        shape = data.get_size()
    else:
        shape = _contiguous_shape(data)
    if not shape or len(pad) > 2 * len(shape):
        return None
    if not all(isinstance(p, (int, sympy.Integer)) for p in (*shape, *pad)):
        return None
    output = list(map(int, shape))
    for i, (low, high) in enumerate(zip(pad[::2], pad[1::2], strict=True), 1):
        if output[-i] + min(low, 0) + min(high, 0) < 0:
            return None
        output[-i] += int(low + high)
    if min(output) < 1 or max(prod(shape), prod(output)) > 2**30 - 1:
        return None
    if not any(pad):
        return lowering.clone(x)
    # The default lowering rewrites right-only padding as a concatenation.
    # Use Inductor's masked boundary condition for every direction so a
    # producer and its consumers can stay in a single pointwise LoopBody.
    offsets = [0] * (len(shape) - len(pad) // 2) + list(reversed(pad[::2]))
    load = lowering.constant_boundary_condition(x, float(value), dim=len(pad) // 2)

    def padded(index):
        return load([i - offset for i, offset in zip(index, offsets, strict=True)])

    return ir.Pointwise.create(
        device=x.get_device(), dtype=x.get_dtype(), inner_fn=padded, ranges=output
    )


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
