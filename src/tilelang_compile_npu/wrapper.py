"""Define module-owned TileLang callables using Inductor's Python wrapper."""

from torch._inductor import config
from torch_npu._inductor.codegen.wrapper import NPUPythonWrapperCodeGen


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

    def define_tilelang_kernel(self, source, compile_options):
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
        key = (source, repr(compile_options))
        if key not in self.src_to_kernel:
            name = f"tilelang_{self.next_kernel_suffix()}"
            self.src_to_kernel[key] = name
            self.imports.writeline(
                "from tilelang_compile_npu.compiler import "
                "compile_kernel as _tlcn_compile_kernel"
            )
            self.define_kernel(
                name,
                f"_tlcn_compile_kernel({source!r}, True, **{compile_options!r})",
            )
        return self.src_to_kernel[key]
