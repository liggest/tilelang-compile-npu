"""Translate an Inductor node and connect its kernel to the Python wrapper."""

import torch
from torch._inductor import config, ir
from torch._inductor.codegen.common import BackendFeature, KernelArgs
from torch._inductor.scheduler import BaseScheduling
from torch._inductor.utils import sympy_product
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet

from .codegen.fusion import can_fuse_vertical, private_buffers
from .codegen.kernel import TileLangKernel
from .codegen.matmul import matmul_source
from .codegen.row import TileLangRowKernel
from .lowering.matmul import TileLangMatmulBuffer


class TileLangScheduling(BaseScheduling):
    def __init__(self, scheduler):
        super().__init__(scheduler)
        self.compile_options = {
            "target": "ascend",
            "execution_backend": "tvm_ffi",
            **config.tilelang_options,
        }

    def get_backend_features(self, device):
        return OrderedSet([BackendFeature.REDUCE_TO_SINGLE_ELEMENT])

    def group_fn(self, sizes):
        return tuple(sympy_product(group) for group in sizes)

    def can_fuse_vertical(self, node1, node2):
        if node1.is_reduction() or node2.is_reduction():
            kernel = TileLangRowKernel(
                [*node1.get_nodes(), *node2.get_nodes()], max_blocks=1
            )
            try:
                kernel.replay()
            except NotImplementedError:
                return False
            return True
        return can_fuse_vertical(node1, node2)

    def can_fuse_horizontal(self, node1, node2):
        return False

    def codegen_node(self, node):
        device = V.graph.get_current_device_or_throw()
        cores = torch.npu.get_device_properties(device.index).vector_core_num
        eliminated = private_buffers(node)
        if node.is_reduction():
            kernel = TileLangRowKernel(
                node.get_nodes(), max_blocks=cores, eliminated_buffers=eliminated
            )
        else:
            kernel = TileLangKernel(
                node, max_blocks=cores, eliminated_buffers=eliminated
            )
        source = kernel.codegen()
        wrapper = V.graph.wrapper_code
        V.graph.removed_buffers.update(kernel.removed_buffers)
        for subnode in node.get_nodes():
            subnode.mark_run()
        if source is not None:
            name = wrapper.define_tilelang_kernel(source, self.compile_options)
            wrapper.writeline(f"{name}({', '.join(kernel.call_args)})")
        self.free_buffers_in_scheduler()

    def codegen_template(self, template_node, epilogue_nodes, prologue_nodes):
        template = template_node.node
        assert isinstance(template, TileLangMatmulBuffer)
        assert not epilogue_nodes and not prologue_nodes
        wrapper = V.graph.wrapper_code

        args = KernelArgs()
        input_params = [args.input(value.get_name()) for value in template.inputs]
        output_param = args.output(template.get_name())
        arg_defs, names, _, _ = args.python_argdefs()
        bindings = {arg.name: name for arg, name in zip(arg_defs, names, strict=True)}
        # KernelArgs deduplicates storage names. Keep the original ABI slots
        # and apply each slot's physical view, including for x @ x.T.
        call_args = [
            ir.ReinterpretView(
                data=V.graph.get_buffer(bindings[param]), layout=value.get_layout()
            ).codegen_reference()
            for param, value in zip(input_params, template.inputs, strict=True)
        ]
        call_args.append(bindings[output_param])

        template_node.mark_run()
        source = matmul_source(template.plan)
        name = wrapper.define_tilelang_kernel(source, self.compile_options)
        wrapper.writeline(f"{name}({', '.join(call_args)})")
        self.free_buffers_in_scheduler()

    def codegen_sync(self):
        wrapper = V.graph.wrapper_code
        wrapper.generate_debug_sync(wrapper)

    def flush(self):
        pass
