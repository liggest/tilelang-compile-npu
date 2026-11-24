"""Translate an Inductor node and connect its kernel to the Python wrapper."""

import torch
from torch._inductor import config
from torch._inductor.scheduler import BaseScheduling
from torch._inductor.utils import sympy_product
from torch._inductor.virtualized import V

from .codegen.fusion import can_fuse_vertical, private_buffers
from .codegen.kernel import TileLangKernel


class TileLangScheduling(BaseScheduling):
    def __init__(self, scheduler):
        super().__init__(scheduler)
        self.compile_options = {
            "target": "ascend",
            "execution_backend": "tvm_ffi",
            **config.tilelang_options,
        }

    def group_fn(self, sizes):
        return tuple(sympy_product(group) for group in sizes)

    def can_fuse_vertical(self, node1, node2):
        return can_fuse_vertical(node1, node2)

    def can_fuse_horizontal(self, node1, node2):
        return False

    def codegen_node(self, node):
        device = V.graph.get_current_device_or_throw()
        cores = torch.npu.get_device_properties(device.index).vector_core_num
        kernel = TileLangKernel(
            node, max_blocks=cores, eliminated_buffers=private_buffers(node)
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

    def codegen_sync(self):
        wrapper = V.graph.wrapper_code
        wrapper.generate_debug_sync(wrapper)

    def flush(self):
        pass
