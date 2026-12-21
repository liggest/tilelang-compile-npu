"""TileLang fusion constraints for Inductor's native scheduler nodes."""

from __future__ import annotations

from math import prod

import sympy
from torch._inductor import dependencies, ir
from torch._inductor.loop_body import MemoryUsageType
from torch._inductor.scheduler import (
    BaseSchedulerNode,
    FusedSchedulerNode,
    SchedulerNode,
    is_prologue_fusion,
)
from torch._inductor.virtualized import V

from .indexing import loop_indices


def _functional_node(node: BaseSchedulerNode) -> bool:
    return (
        isinstance(node, SchedulerNode)
        and isinstance(node.node, ir.ComputedBuffer)
        and not node.has_side_effects()
        and not node.has_aliasing_or_mutation()
        and not node.mutation_renames
    )


def is_independent_pair(node1: BaseSchedulerNode, node2: BaseSchedulerNode) -> bool:
    """Check both groups, including dependencies hidden by their fused names."""
    if node1.scheduler is not node2.scheduler:
        return False
    # Specialized fused nodes (foreach, nested reductions, ...) own their schedule.
    if any(
        type(group) not in (SchedulerNode, FusedSchedulerNode)
        for group in (node1, node2)
    ):
        return False
    nodes = [*node1.get_nodes(), *node2.get_nodes()]
    scheduler = node1.scheduler
    if len(set(nodes)) != len(nodes) or any(
        not _functional_node(node)
        or node.scheduler is not scheduler
        or node.get_device() != nodes[0].get_device()
        for node in nodes
    ):
        return False
    if len({scheduler.get_node_stream(node) for node in nodes}) != 1:
        return False
    return not (
        node1.get_operation_names() & node2.ancestors
        or node2.get_operation_names() & node1.ancestors
        or node1.get_buffer_names() & node2.used_buffer_names()
        or node2.get_buffer_names() & node1.used_buffer_names()
    )


def feeds_template_prologue(nodes) -> bool:
    """Check if a private result could stay inside its only consumer."""
    for node in nodes:
        for output in node.get_outputs():
            if len(output.users) != 1:
                continue
            user = output.users[0].node
            if (
                isinstance(user, SchedulerNode)
                and is_prologue_fusion(node, user)
                and output.get_name() in user.node.get_allowed_prologue_inps()
            ):
                return True
    return False


def _pointwise_domain(node: BaseSchedulerNode):
    if not _functional_node(node):
        return None
    buffer = node.node
    if not isinstance(buffer.data, ir.Pointwise) or node.is_reduction():
        return None
    layout = buffer.get_layout()
    if (
        not isinstance(layout, (ir.FixedLayout, ir.FlexibleLayout))
        or not layout.is_contiguous()
        or layout.offset != 0
    ):
        return None
    # Horizontal fusion still needs the original shape even when Inductor
    # collapses both [8, 8] and [64] to a single loop of length 64.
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


def _pointwise_accesses(nodes, *, require_same_shape=False):
    """Check every internal edge and return the buffers read by each node."""
    domain = _pointwise_domain(nodes[0])
    if domain is None:
        return None
    # A contiguous reshape preserves the flat iteration domain. Replay still
    # has to represent every external read using the first output's row width.
    numel = prod(domain)
    for node in nodes[1:]:
        shape = _pointwise_domain(node)
        if shape is None or prod(shape) != numel:
            return None
        if require_same_shape and shape != domain:
            return None
        if node.get_device() != nodes[0].get_device():
            return None

    # Substitute the same flat coordinate into LoopBody's original access
    # expressions. Normalized scheduler dependencies may hide a permutation.
    # This avoids interpreting the full body once here and again in plan().
    index = sympy.Symbol("tilelang_index", integer=True, nonnegative=True)
    ranges = {index: numel}
    simplify = V.graph.sizevars.simplify_with_ranges
    outputs = {name for node in nodes for name in node.get_buffer_names()}
    reads = {}
    writes = {}
    for node in nodes:
        body = node._body
        sizes, _ = node.get_ranges()
        expressions = body.indexing_from_args((loop_indices(sizes, index), []))
        reads[node] = set()
        for entry in body.memory_usage[MemoryUsageType.LOAD]:
            name = entry.buffer_name
            reads[node].add(name)
            if name in outputs:
                if name not in writes:
                    return None
                read, write = expressions[entry.index_name], writes[name]
                if read != write and simplify(read, ranges) != simplify(write, ranges):
                    return None
        for entry in body.memory_usage[MemoryUsageType.STORE]:
            name = entry.buffer_name
            if entry.mode is not None or name in writes:
                return None
            writes[name] = expressions[entry.index_name]
    return reads if writes.keys() == outputs else None


def can_fuse_vertical(node1: BaseSchedulerNode, node2: BaseSchedulerNode) -> bool:
    """Require a real producer/consumer edge between the two groups."""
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
    accesses = _pointwise_accesses(nodes)
    if accesses is None:
        return False
    left_outputs = node1.get_buffer_names()
    if not any(left_outputs & accesses[node] for node in right):
        return False

    return node1.scheduler.can_fuse_vertical(node1, node2)


def same_pointwise_domain(nodes) -> bool:
    """Existing groups may contain vertical edges. Recheck their original indices."""
    return _pointwise_accesses(nodes, require_same_shape=True) is not None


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
