"""Define module-owned TileLang callables using Inductor's Python wrapper."""

import hashlib
import re

from torch._inductor import config
from torch._inductor.utils import aggregate_origins
from torch._ops import OpOverload
from torch_npu._inductor.codegen.wrapper import NPUPythonWrapperCodeGen


def _format_fx_origin(node):
    if isinstance(node.target, OpOverload):
        operator = node.target.overloadpacket
        name = operator.__name__
        if node.name != name and not node.name.startswith(f"{name}_"):
            return f"{node.name}={operator}"
    return node.name


class TileLangWrapperCodeGen(NPUPythonWrapperCodeGen):
    @classmethod
    def create(
        cls, is_subgraph, subgraph_name, parent_wrapper, partition_signatures=None
    ):
        # The upstream factory constructs NPUPythonWrapperCodeGen explicitly.
        if is_subgraph:
            raise NotImplementedError(
                "TileLang demo does not support subgraph wrappers"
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

    def generate_tilelang_call(self, source, compile_options, nodes, operations, args):
        name = self.define_tilelang_kernel(
            source, compile_options, "_".join(operations)
        )
        self.writeline(f"# TileLang compute: {', '.join(operations)}")
        details = ", ".join(
            _format_fx_origin(node)
            for node in aggregate_origins(nodes)
            if node.op == "call_function"
        )
        if details:
            self.writeline(f"# TileLang FX origins: {details}")
        self.writeline(f"{name}({', '.join(args)})")

    def define_tilelang_kernel(self, source, compile_options, label):
        pass_configs = compile_options.get("pass_configs")
        if pass_configs is not None:
            from tilelang.transform.pass_config import PassConfigKey

            # Enum reprs are not Python expressions; normalization belongs to TileLang.
            compile_options = {
                **compile_options,
                "pass_configs": {
                    key.value if isinstance(key, PassConfigKey) else key: value
                    for key, value in pass_configs.items()
                },
            }
        key = (source, repr(dict(sorted(compile_options.items()))))
        if key not in self.src_to_kernel:
            digest = hashlib.sha256(repr(key).encode()).hexdigest()[:8]
            label = re.sub(r"[^A-Za-z0-9_]+", "_", label)[:40].strip("_")
            entry = f"tl_{label}_{digest}"
            # TileLang's device splitter appends _kernel to the host symbol.
            name = f"{entry}_kernel"
            self.src_to_kernel[key] = name
            self.imports.writeline(
                "from tilelang_compile_npu.compiler import "
                "compile_kernel as _tlcn_compile_kernel"
            )
            self.define_kernel(
                name,
                f"_tlcn_compile_kernel({source!r}, True, "
                f"kernel_symbol={entry!r}, **{compile_options!r})",
            )
        return self.src_to_kernel[key]
