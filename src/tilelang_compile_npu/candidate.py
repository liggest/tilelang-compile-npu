"""Emit a standalone TileLang module for Inductor's candidate compiler."""

import torch
from torch._inductor.scheduler import FusedSchedulerNode, SchedulerNode
from torch._inductor.utils import IndentedBuffer
from torch._inductor.virtualized import V

from .codegen import fusion
from .codegen.indexing import static_sizes
from .codegen.matmul import MatmulKernel
from .compiler import kernel_definition


def candidate_group(nodes):
    """Reconstruct the proposed group without replacing any scheduler nodes."""
    leaves = [part for node in nodes for part in node.get_nodes()]
    if not leaves:
        raise ValueError("TileLang requires at least one candidate node")
    first = leaves[0]
    if len(set(leaves)) != len(leaves) or any(
        not isinstance(node, SchedulerNode)
        or node.scheduler is not first.scheduler
        or node.get_device() != first.get_device()
        or node.has_side_effects()
        or node.has_aliasing_or_mutation()
        for node in leaves
    ):
        raise NotImplementedError(
            "TileLang requires distinct functional nodes from one scheduler and device"
        )
    pending = {node.get_name() for node in leaves}
    for node in leaves:
        if pending.intersection(node.ancestors):
            raise NotImplementedError("TileLang requires topologically ordered nodes")
        pending.remove(node.get_name())
    if len(leaves) == 1:
        return first
    group = FusedSchedulerNode(first.scheduler, leaves)
    # Inductor normally sends pre-checked groups. A direct caller can pass a
    # list that would incorrectly reuse a producer's current SIMD register.
    if (
        not group.is_template()
        and not group.is_reduction()
        and fusion._pointwise_accesses(leaves) is None
    ):
        raise NotImplementedError("TileLang requires same-index pointwise reuse")
    return group


def _argument_views(kernel):
    if isinstance(kernel, MatmulKernel):
        # The wrapper may bind a transposed operand or a flattened bias via
        # reinterpret_tensor. Keep the physical view without emitting wrapper IR.
        return [(name, layout) for name, _, _, layout in kernel.args.arguments.values()]
    return [(name, None) for name in kernel.call_args]


def _write_get_args(code, arguments):
    code.writeline("from torch._dynamo.testing import rand_strided")
    code.writeline("def get_args():")
    with code.indent():
        storage = {}
        values = []
        for name, view in arguments:
            if name not in storage:
                layout = V.graph.get_buffer(name).get_layout()
                if layout.offset != 0:
                    raise NotImplementedError("TileLang requires zero-offset arguments")
                storage[name] = f"arg{len(storage)}"
                code.writeline(
                    f"{storage[name]} = rand_strided({static_sizes(layout.size)!r}, "
                    f"{static_sizes(layout.stride)!r}, dtype={layout.dtype}, device=device)"
                )
            value = storage[name]
            if view is not None:
                value += (
                    f".as_strided({static_sizes(view.size)!r}, "
                    f"{static_sizes(view.stride)!r}, {int(view.offset)})"
                )
            values.append(value)
        code.writeline(f"return ({', '.join(values)},)")


def candidate_source(group, kernel, label, compile_options, benchmark_kernel):
    source = kernel.codegen()
    if source is None:
        raise NotImplementedError("TileLang empty domains have no kernel to measure")
    _, _, expression = kernel_definition(source, compile_options, label)
    arguments = _argument_views(kernel)
    names = tuple(name for name, _ in arguments)
    outputs = group.get_buffer_names()
    device = group.get_device()
    if device.type == "npu" and device.index is None:
        # Include the resolved device in PyCodeCache's source key.
        device = torch.device("npu", torch.npu.current_device())
    code = IndentedBuffer()
    code.writeline("import torch")
    code.writeline(
        "from tilelang_compile_npu.compiler import compile_kernel as _tlcn_compile_kernel"
    )
    code.writeline(f"device = torch.device({str(device)!r})")
    code.writeline(f"arg_names = {names!r}")
    code.writeline(f"output_names = {tuple(n for n in names if n in outputs)!r}")
    if device.type == "npu":
        code.writeline("with torch.npu.device(device):")
        with code.indent():
            code.writeline(f"call = {expression}")
    else:
        code.writeline(f"call = {expression}")
    if benchmark_kernel:
        _write_get_args(code, arguments)
    return code.getvalue()
