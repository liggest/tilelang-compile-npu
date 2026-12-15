"""Translate an Inductor node and connect its kernel to the Python wrapper."""

import torch
from torch._inductor import config, ir
from torch._inductor.codegen.common import BackendFeature
from torch._inductor.scheduler import BaseScheduling, FusedSchedulerNode, WhyNoFuse
from torch._inductor.utils import sympy_product
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet

from .codegen.fusion import can_fuse_vertical, private_buffers
from .codegen.kernel import TileLangKernel
from .codegen.matmul import MatmulKernel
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

        if scheduler is not None and not any(
            isinstance(backend, TileLangScheduling)
            for backend in scheduler.backends.values()
        ):
            self._install_prologue_heuristic(scheduler)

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
        max_blocks = template.plan.blocks
        if prologue_nodes or epilogue_nodes or template.addmm_scales:
            device = template.get_device()
            max_blocks = torch.npu.get_device_properties(device.index).cube_core_num
        eliminated = private_buffers(group)
        # Construction replays the optional Vector stages into local buffers.
        # Only an exploratory replay may reject the candidate and continue.
        try:
            return MatmulKernel(
                template,
                prologue_nodes,
                epilogue_nodes,
                eliminated=eliminated,
                max_blocks=max_blocks,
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
        if any(
            isinstance(node.node, ir.Buffer)
            and isinstance(node.node.get_layout(), ir.NonOwningLayout)
            for node in (*node1.get_nodes(), *node2.get_nodes())
        ):
            WhyNoFuse(node1, node2)("TileLang concat slice writers are standalone")
            return False
        if any(
            isinstance(node.get_template_node(), TileLangMatmulBuffer)
            for node in (node1, node2)
        ):
            return self._can_fuse_matmul(node1, node2, WhyNoFuse(node1, node2))
        if node1.is_reduction() or node2.is_reduction():
            kernel = TileLangRowKernel(
                [*node1.get_nodes(), *node2.get_nodes()], max_blocks=1
            )
            try:
                kernel.replay()
            except NotImplementedError as error:
                WhyNoFuse(node1, node2)("TileLang row fusion dry run failed: %s", error)
                return False
            return True
        return can_fuse_vertical(node1, node2)

    def can_fuse_horizontal(self, node1, node2):
        return False

    def codegen_node(self, node):
        device = V.graph.get_current_device_or_throw()
        cores = torch.npu.get_device_properties(device.index).vector_core_num
        eliminated = private_buffers(node)
        nodes = node.get_nodes()
        if node.is_reduction():
            kind = "reduction"
            kernel = TileLangRowKernel(
                nodes, max_blocks=cores, eliminated_buffers=eliminated
            )
        else:
            kind = "pointwise"
            kernel = TileLangKernel(
                node, max_blocks=cores, eliminated_buffers=eliminated
            )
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
