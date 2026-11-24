"""Conservative vertical fusion using Inductor's native scheduler objects.

The scheduler still owns global legality, ordering, and group construction.
These checks establish a common replay domain and same-iteration dataflow;
they do not imply that every operation in a LoopBody has a TileLang emitter.
"""

from __future__ import annotations

from math import prod

import sympy
from torch._inductor import dependencies, ir
from torch._inductor.scheduler import (
    BaseSchedulerNode,
    FusedSchedulerNode,
    SchedulerNode,
)

from .indexing import loop_indices


def _pointwise_domain(node: BaseSchedulerNode):
    if not isinstance(node, SchedulerNode):
        return None
    buffer = node.node
    if not isinstance(buffer, ir.ComputedBuffer) or not isinstance(
        buffer.data, ir.Pointwise
    ):
        return None
    if (
        node.is_reduction()
        or node.has_side_effects()
        or node.has_aliasing_or_mutation()
        or node.mutation_renames
    ):
        return None
    layout = buffer.get_layout()
    if (
        not isinstance(layout, (ir.FixedLayout, ir.FlexibleLayout))
        or not layout.is_contiguous()
        or layout.offset != 0
    ):
        return None
    # data.ranges survives scheduler loop collapsing: [8, 8] and [64] must
    # remain distinct even when both get_ranges() and group_fn return [64].
    shape = tuple(buffer.data.get_size())
    sizes, reduction_sizes = node.get_ranges()
    sizes = tuple(sizes)
    if reduction_sizes or tuple(buffer.get_size()) != shape:
        return None
    if any(
        not isinstance(size, (int, sympy.Integer)) or size <= 0
        for size in (*shape, *sizes)
    ):
        return None
    if prod(sizes) != prod(shape):
        return None
    body = node._body
    if (
        body is None
        or body.sizes != (sizes, ())
        or body.subblocks
        or body.indirect_var_ranges
    ):
        return None
    if any(
        not isinstance(dep, dependencies.MemoryDep) or dep.mode is not None
        for dep in node.read_writes.reads_and_writes()
    ):
        return None
    return shape


def _flat_read_writes(node: SchedulerNode, numel: int):
    sizes, _ = node.get_ranges()

    def replay(indices):
        return node._body(loop_indices(sizes, indices[0]), [])

    return dependencies.extract_read_writes(replay, [numel], normalize=False)


def can_fuse_vertical(node1: BaseSchedulerNode, node2: BaseSchedulerNode) -> bool:
    """Accept static, same-shape pointwise producer/consumer groups only.

    Compare accesses after replaying each node in a shared flat domain. Merely
    matching numel, or normalizing away a loop permutation, is insufficient
    for replacing a producer load with its current iteration's register.
    Native Scheduler.can_fuse_vertical retains its dependency/cycle checks.
    """
    if not isinstance(node1, (SchedulerNode, FusedSchedulerNode)) or not isinstance(
        node2, (SchedulerNode, FusedSchedulerNode)
    ):
        return False
    if node1 is node2 or node1.scheduler is not node2.scheduler:
        return False
    left, right = list(node1.get_nodes()), list(node2.get_nodes())
    nodes = [*left, *right]
    if not left or not right or len(set(nodes)) != len(nodes):
        return False
    domain = _pointwise_domain(nodes[0])
    if domain is None or any(_pointwise_domain(node) != domain for node in nodes):
        return False
    if any(node.get_device() != nodes[0].get_device() for node in nodes):
        return False

    # Unflatten the same index with each node's ranges, just as kernel replay
    # does. Do not independently normalize/reorder loops: a permutation must
    # remain visible when proving same-iteration register reuse.
    accesses = {node: _flat_read_writes(node, prod(domain)) for node in nodes}
    outputs = {name for node in nodes for name in node.get_buffer_names()}
    left_outputs = node1.get_buffer_names()
    if not any(
        dep.name in left_outputs for node in right for dep in accesses[node].reads
    ):
        return False  # No horizontal fusion, including independent siblings.
    writes = {}
    for node in nodes:
        rw = accesses[node]
        for read in rw.reads:
            if (
                read.name in outputs
                and writes.get(read.name) != read.simplify_with_ranges()
            ):
                return False
        for write in rw.writes:
            if (
                not isinstance(write, dependencies.MemoryDep)
                or write.mode is not None
                or write.name in writes
            ):
                return False
            writes[write.name] = write.simplify_with_ranges()

    return node1.scheduler.can_fuse_vertical(node1, node2)


def private_buffers(fused_node: BaseSchedulerNode) -> set[str]:
    """Find outputs whose real users are all inside a native fused group.

    OutputNode users, extern users, and alias/mutation visibility keep the
    buffer live. Native scheduler policy ignores ordering-only weak users.
    The result is a codegen candidate set: publish only buffers actually removed
    by replay to kernel.removed_buffers, then to V.graph.removed_buffers.
    """
    if not isinstance(fused_node, FusedSchedulerNode):
        return set()
    scheduler = fused_node.scheduler
    operation_names = fused_node.get_operation_names()
    result = set()
    for buffer in fused_node.get_outputs():
        name = buffer.get_name()
        if (
            scheduler.name_to_buf.get(name) is not buffer
            or buffer.get_aliases()
            or buffer.get_mutations()
            or buffer.defining_op is None
            or buffer.defining_op.has_side_effects()
            or not buffer.users
        ):
            continue
        if scheduler.can_buffer_be_removed_through_fusion(name, operation_names):
            result.add(name)
    return result
