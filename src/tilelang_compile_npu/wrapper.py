"""Define module-owned TileLang callables using Inductor's Python wrapper."""

from torch._inductor import config
from torch._inductor.utils import aggregate_origins
from torch._ops import OpOverload
from torch_npu._inductor.codegen.wrapper import (
    NPUPythonWrapperCodeGen,
    NPUSubgraphPythonWrapperCodegen,
)

from .compiler import kernel_definition


def _format_fx_origin(node):
    if isinstance(node.target, OpOverload):
        operator = node.target.overloadpacket
        name = operator.__name__
        if node.name != name and not node.name.startswith(f"{name}_"):
            return f"{node.name}={operator}"
    return node.name


class TileLangPartitionWrapperCodeGen(NPUSubgraphPythonWrapperCodegen):
    def generate_tilelang_call(self, *args, **kwargs):
        # The root module owns shared kernels. Only the call belongs here.
        self.get_root_graph().generate_tilelang_call(*args, writer=self, **kwargs)


class TileLangWrapperCodeGen(NPUPythonWrapperCodeGen):
    @classmethod
    def create(
        cls, is_subgraph, subgraph_name, parent_wrapper, partition_signatures=None
    ):
        # The upstream factory constructs NPUPythonWrapperCodeGen explicitly.
        if is_subgraph:
            if partition_signatures is None:
                raise NotImplementedError(
                    "TileLang only supports graph partition subgraphs"
                )
            return TileLangPartitionWrapperCodeGen(
                subgraph_name, parent_wrapper, partition_signatures
            )
        return cls()

    def generate_end(self, result):
        super().generate_end(result)
        dump_dir = config.tilelang_dump_dir
        if dump_dir:
            # Export from the loaded module so its actual compiled kernels are
            # available on both a fresh compile and a graph-cache reload.
            result.writeline(
                "from tilelang_compile_npu.debug import dump_sources as _tlcn_dump_sources"
            )
            result.writeline(f"_tlcn_dump_sources({dump_dir!r}, __file__, globals())")

    def generate_tilelang_call(
        self, source, compile_options, nodes, operations, args, *, writer=None
    ):
        if writer is None:
            writer = self
        name = self.define_tilelang_kernel(
            source, compile_options, "_".join(operations)
        )
        writer.writeline(f"# TileLang compute: {', '.join(operations)}")
        details = ", ".join(
            _format_fx_origin(node)
            for node in aggregate_origins(nodes)
            if node.op == "call_function"
        )
        if details:
            writer.writeline(f"# TileLang FX origins: {details}")
        writer.writeline(f"{name}({', '.join(args)})")

    def define_tilelang_kernel(self, source, compile_options, label):
        key, name, expression = kernel_definition(source, compile_options, label)
        if key not in self.src_to_kernel:
            self.src_to_kernel[key] = name
            self.add_import_once(
                "from tilelang_compile_npu.compiler import "
                "compile_kernel as _tlcn_compile_kernel"
            )
            self.define_kernel(name, expression)
        return self.src_to_kernel[key]
