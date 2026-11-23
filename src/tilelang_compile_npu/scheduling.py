"""Translate an Inductor node and connect its kernel to the Python wrapper."""

from torch._inductor import config
from torch._inductor.scheduler import BaseScheduling
from torch._inductor.utils import sympy_product
from torch._inductor.virtualized import V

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
        return False

    def can_fuse_horizontal(self, node1, node2):
        return False

    def codegen_node(self, node):
        kernel = TileLangKernel(node)
        source = kernel.codegen()
        wrapper = V.graph.wrapper_code
        name = wrapper.define_tilelang_kernel(source, self.compile_options)
        for subnode in node.get_nodes():
            subnode.mark_run()
        wrapper.writeline(f"{name}({', '.join(kernel.call_args)})")
        self.free_buffers_in_scheduler()

    def codegen_sync(self):
        wrapper = V.graph.wrapper_code
        wrapper.generate_debug_sync(wrapper)

    def flush(self):
        pass
