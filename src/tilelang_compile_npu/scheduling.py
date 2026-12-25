"""Translate an Inductor node and connect its kernel to the Python wrapper."""

import torch
from torch._inductor import config, ir
from torch._inductor.codegen.common import BackendFeature
from torch._inductor.scheduler import BaseScheduling, FusedSchedulerNode, WhyNoFuse
from torch._inductor.utils import get_op_names, sympy_product
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet

from .candidate import candidate_group, candidate_source
from .codegen import fusion
from .codegen.kernel import TileLangKernel
from .codegen.matmul import MatmulKernel
from .codegen.pointwise_plan import PointwisePlan
from .codegen.resources import vector_ub_capacity
from .codegen.row import TileLangRowKernel
from .lowering.matmul import TileLangMatmulBuffer

_LOOP_BOOKKEEPING_OPS = {
    "constant",
    "index_expr",
    "load",
    "output",
    "store",
    "store_reduction",
}
_OP_LABELS = {"to_dtype": "cast", "truediv": "div"}


def _kernel_operations(nodes):
    for node in nodes:
        if isinstance(node.node, TileLangMatmulBuffer):
            if node.node.plan.batch is not None:
                yield "bmm"
            else:
                yield "mm" if node.node.addmm_scales is None else "addmm"
            continue

        # The LoopBody is replayed by TileLang. Its FX origins can also include
        # work that produced buffers read by this kernel.
        for operation in node._body.root_block.graph.find_nodes(op="call_method"):
            op = operation.target
            if op == "reduction":
                yield operation.args[-2]
            elif op not in _LOOP_BOOKKEEPING_OPS:
                yield _OP_LABELS.get(op, op)


class TileLangScheduling(BaseScheduling):
    def __init__(self, scheduler):
        super().__init__(scheduler)
        self.compile_options = {
            "target": "ascend",
            "execution_backend": "tvm_ffi",
            **config.tilelang_options,
        }
        self._device_limits = {}
        # Choices that compiled on the second attempt, local to this graph.
        self._serial_rows = set()

        if scheduler is not None and not any(
            isinstance(backend, TileLangScheduling)
            for backend in scheduler.backends.values()
        ):
            self._install_prologue_heuristic(scheduler)
            if config.benchmark_fusion:
                from .benchmark import install_fusion_benchmark

                install_fusion_benchmark(scheduler)
            if config.triton.cudagraphs and config.custom_should_partition_ops:
                self._partition_custom_outputs(scheduler)

    @staticmethod
    def _partition_custom_outputs(scheduler):
        # Inductor 2.14 checks custom_should_partition_ops only on the fallback
        # itself. Index its tuple outside capture too. NPUGraphTree requires
        # individual tensor inputs, not the producer's Python tuple.
        native_check = scheduler.should_partition
        excluded = set(config.custom_should_partition_ops)

        def check(node):
            if isinstance(node.node, ir.MultiOutput):
                producer = node.node.inputs[0]
                if isinstance(producer, ir.FallbackKernel):
                    op = producer.op_overload
                    if op is not None and excluded.intersection(get_op_names(op)):
                        return f"output of custom partition op: {op}"
            return native_check(node)

        scheduler.should_partition = check

    def _install_prologue_heuristic(self, scheduler):
        # Inductor 2.14 uses a Triton profitability heuristic that rejects
        # FP32 arithmetic for low-precision templates. Scope the exception to this
        # Scheduler and require a producer the backend can actually replay.
        native_check = scheduler.check_prologue_fusion_heuristics_fusable

        def check(producer, consumer, why):
            template = consumer.get_template_node()
            if isinstance(template, TileLangMatmulBuffer) and self._can_fuse_matmul(
                producer, consumer, why
            ):
                return True
            return native_check(producer, consumer, why)

        scheduler.check_prologue_fusion_heuristics_fusable = check

    def get_backend_features(self, device):
        return OrderedSet([BackendFeature.REDUCE_TO_SINGLE_ELEMENT])

    def group_fn(self, sizes):
        return tuple(sympy_product(group) for group in sizes)

    @staticmethod
    def _matmul_kernel(
        group, template_node, prologue_nodes, epilogue_nodes, *, dry_run_why=None
    ):
        template = template_node.node
        assert isinstance(template, TileLangMatmulBuffer)
        eliminated = fusion.private_buffers(group)
        # Construction replays the optional Vector stages into local buffers.
        # Only an exploratory replay may reject the candidate and continue.
        try:
            return MatmulKernel(
                template,
                prologue_nodes,
                epilogue_nodes,
                eliminated=eliminated,
            )
        except NotImplementedError as error:
            if dry_run_why is None:
                raise
            dry_run_why("TileLang matmul fusion dry run failed: %s", error)
            return None

    def _can_fuse_matmul(self, node1, node2, why):
        nodes = [*node1.get_nodes(), *node2.get_nodes()]
        if sum(node.is_template() for node in nodes) != 1:
            why("TileLang matmul fusion requires exactly one template")
            return False
        group = FusedSchedulerNode(node1.scheduler, nodes)
        prologue, template, epilogue = group.get_prologue_template_epilogue(nodes)
        return (
            self._matmul_kernel(group, template, prologue, epilogue, dry_run_why=why)
            is not None
        )

    def can_fuse_vertical(self, node1, node2):
        if not (node1.get_operation_names() & node2.ancestors):
            return False
        return self._can_fuse(node1, node2, vertical=True)

    def can_fuse_horizontal(self, node1, node2):
        return self._can_fuse(node1, node2, vertical=False)

    def _vector_limits(self, device):
        if device not in self._device_limits:
            props = torch.npu.get_device_properties(device.index)
            self._device_limits[device] = (
                props.vector_core_num,
                vector_ub_capacity(props.name),
            )
        return self._device_limits[device]

    def _vector_kernel(self, group, *, force_serial=False):
        # The final group can have different external users from a candidate.
        # Share the planner, but recompute visibility for each group.
        cores, capacity = self._vector_limits(group.get_device())
        options = dict(
            max_blocks=cores,
            ub_capacity_bytes=capacity,
            eliminated_buffers=fusion.private_buffers(group),
        )
        if group.is_reduction():
            nodes = group.get_nodes()
            return TileLangRowKernel(
                nodes,
                force_serial=force_serial or tuple(nodes) in self._serial_rows,
                **options,
            )
        return TileLangKernel(group, **options)

    def _can_fuse(self, node1, node2, *, vertical):
        nodes = [*node1.get_nodes(), *node2.get_nodes()]
        why = WhyNoFuse(node1, node2)
        if any(
            isinstance(node.node, ir.Buffer)
            and isinstance(node.node.get_layout(), ir.NonOwningLayout)
            for node in nodes
        ):
            why("TileLang concat slice writers are standalone")
            return False
        if node1.is_template() or node2.is_template():
            if not vertical or not any(
                isinstance(node.get_template_node(), TileLangMatmulBuffer)
                for node in (node1, node2)
            ):
                return False
            return self._can_fuse_matmul(node1, node2, why)
        row = node1.is_reduction() or node2.is_reduction()
        mixed = not vertical and row and any(not n.is_reduction() for n in nodes)
        if vertical:
            if not row and not fusion.can_fuse_vertical(node1, node2):
                return False
        else:
            if not fusion.is_independent_pair(node1, node2):
                return False
            if mixed and len(nodes) != 2:
                return False
            # Extending a group or adding a reduction can force a template
            # operand into GM without saving a launch. Keep existing pairs.
            if (mixed or len(nodes) > 2) and fusion.feeds_template_prologue(nodes):
                why("TileLang keeps a private template input for prologue fusion")
                return False
            if not row and not fusion.same_pointwise_domain(nodes):
                return False

        kernel = self._vector_kernel(FusedSchedulerNode.fuse(node1, node2))
        try:
            plan = kernel.plan()
            if vertical:
                return True
            if row and any(phase.wait_for for phase in plan.phases):
                return False
            split = len(node1.get_nodes())
            shared = (
                plan.has_shared_row_input(split, varying=mixed)
                if row
                else plan.has_shared_dense_input(split)
            )
            if not shared:
                why("TileLang siblings need a shared row or dense input")
                return False
            if mixed:
                pointwise = node2 if node1.is_reduction() else node1
                standalone = self._vector_kernel(pointwise).plan()
                # Flattening and packed bias loads let the standalone map span
                # multiple rows. A Row kernel would lose that reuse.
                if (
                    not isinstance(standalone, PointwisePlan)
                    or standalone.width != plan.width
                ):
                    why("TileLang row fusion would change the pointwise tiling")
                    return False
        except NotImplementedError as error:
            why("TileLang fusion planning failed: %s", error)
            return False
        return True

    def generate_kernel_code_from_nodes(
        self, nodes, benchmark_kernel=False, hint_override=None
    ):
        # hint_override only affects symbolic extents. TileLang plans static
        # shapes and uses their exact values for both codegen and benchmarks.
        return self._candidate_source(candidate_group(nodes), benchmark_kernel)

    def _candidate_source(self, group, benchmark_kernel, *, force_serial=False):
        nodes = list(group.get_nodes())
        if group.is_template():
            prologue, template, epilogue = group.get_prologue_template_epilogue(nodes)
            if not isinstance(template.node, TileLangMatmulBuffer) or any(
                node.is_template() for node in epilogue
            ):
                raise NotImplementedError("TileLang requires one matmul template")
            kernel = self._matmul_kernel(group, template, prologue, epilogue)
        else:
            kernel = self._vector_kernel(group, force_serial=force_serial)
        kind = "reduction" if group.is_reduction() else "pointwise"
        label = "_".join(_kernel_operations(nodes)) or kind
        return candidate_source(
            group, kernel, label, self.compile_options, benchmark_kernel
        )

    def benchmark_codegened_module(self, module):
        from .benchmark import benchmark_codegened_module

        return benchmark_codegened_module(module)

    def benchmark_fused_nodes(self, nodes):
        from .benchmark import benchmark_fused_nodes

        return benchmark_fused_nodes(self, nodes)

    def codegen_node(self, node):
        nodes = node.get_nodes()
        kind = "reduction" if node.is_reduction() else "pointwise"
        kernel = self._vector_kernel(node)
        source = kernel.codegen()
        wrapper = V.graph.wrapper_code
        V.graph.removed_buffers.update(kernel.removed_buffers)
        for subnode in nodes:
            subnode.mark_run()
        if source is not None:
            operations = tuple(_kernel_operations(nodes)) or (kind,)
            wrapper.generate_tilelang_call(
                source, self.compile_options, nodes, operations, kernel.call_args
            )
        self.free_buffers_in_scheduler()

    def codegen_template(self, template_node, epilogue_nodes, prologue_nodes):
        template = template_node.node
        # Wait for actual fusion. Lowering cannot tell whether a producer or
        # consumer will be absorbed. Without either, native addmm preserves the
        # bias order and avoids the extra K=1 MAD needed by the fused template.
        if template.plan.initialize_bias and not (prologue_nodes or epilogue_nodes):
            template_node.mark_run()
            a, b, bias = (arg.codegen_reference() for arg in template.inputs)
            # The template ABI stores W contiguously even for X @ W.T.
            if template.plan.rhs_transposed:
                b += ".t()"
            V.graph.wrapper_code.writeline(
                f"torch.ops.aten.addmm.out({bias}, {a}, {b}, out={template.get_name()})"
            )
            self.free_buffers_in_scheduler()
            return

        kernel = self._matmul_kernel(
            self.scheduler.current_node, template_node, prologue_nodes, epilogue_nodes
        )
        source = kernel.codegen()
        call_args = kernel.args.call_args()
        V.graph.removed_buffers.update(kernel.removed_buffers)
        nodes = [*prologue_nodes, template_node, *epilogue_nodes]
        for node in nodes:
            node.mark_run()
        wrapper = V.graph.wrapper_code
        wrapper.generate_tilelang_call(
            source,
            self.compile_options,
            nodes,
            tuple(_kernel_operations(nodes)),
            call_args,
        )
        self.free_buffers_in_scheduler()

    def codegen_sync(self):
        wrapper = V.graph.wrapper_code
        wrapper.generate_debug_sync(wrapper)

    def flush(self):
        pass
