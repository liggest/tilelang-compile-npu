"""Instrument the diagnostic Python wrapper only, before Inductor emits source."""

from contextlib import ExitStack, contextmanager
from functools import wraps
from unittest.mock import patch

import torch
from torch._inductor import ir
from torch._inductor.codegen.wrapper import WrapperLine
from torch._inductor.virtualized import V

CALL_OPS = {"call_function", "call_method", "call_module"}


def graph_nodes(gm):
    # fullgraph=True gives one graph per case. Node names distinguish repeated calls.
    for node in gm.graph.nodes:
        if node.op not in CALL_OPS:
            continue
        stack = node.meta.get("nn_module_stack", {})
        yield {
            "id": node.name,
            "op": node.op,
            "target": getattr(node.target, "__name__", str(node.target)),
            "modules": [path.removeprefix("L['self'].") for path, _ in stack.values()],
            "inputs": [n.name for n in node.all_input_nodes],
            "unused": not node.users,
            "source": node.meta.get("stack_trace", ""),
        }


def source_names(history):
    for origin in history:
        if origin.from_node:
            yield from source_names(origin.from_node)
        elif origin.name:
            yield origin.name


def compute_nodes(buffer):
    # Templates and external kernels consume materialized operands. Inductor
    # also puts origins of these *inputs* into buffer.origins.
    root = buffer.get_origin_node()
    if isinstance(buffer, ir.ComputedBuffer):
        # Slice writers implement cat by writing directly into its storage.
        # A pure copy has no loop origin of its own, but inherits all cat inputs.
        layout = buffer.get_layout()
        if isinstance(layout, ir.NonOwningLayout):
            dest = V.graph.get_buffer(layout.view.get_name())
            if isinstance(dest, ir.ConcatKernel):
                yield dest.get_origin_node()
                if root is None:
                    return
        yield from buffer.data.origins
    elif root is not None:
        yield root
        # This lowering replaces the single-use index input before scheduling.
        if type(buffer).__name__ == "GatherConcatBuffer":
            operands = root.args[0] if root.args else root.kwargs["tensors"]
            yield operands[1]
    elif len(buffer.origins) == 1:
        yield from buffer.origins


def call_metadata(members, nodes):
    lowered = {}
    unknown = []
    for member in members:
        origins = [
            fx
            for fx in compute_nodes(member.node)
            if fx is not None and fx.op in CALL_OPS
        ]
        if not origins:
            unknown.append(member.get_name())
        for fx in origins:
            sources = sorted(set(source_names(fx.meta.get("from_node", ()))))
            lowered[fx.name] = {"target": str(fx.target), "sources": sources}
            if not sources:
                unknown.append(fx.name)
    names = {s for item in lowered.values() for s in item["sources"]}
    sources = [n["id"] for n in nodes if n["id"] in names]
    unknown.extend(sorted(names.difference(sources)))
    return {"lowered": lowered, "sources": sources, "unknown_origins": unknown}


class Scope(WrapperLine):
    def __init__(self, site=None):
        self.site = site

    def codegen(self, code):
        if self.site is None:
            code.do_unindent()
        else:
            code.writeline(
                f"with torch.profiler.record_function('benchmark.site:{self.site}'):"
            )
            code.do_indent()


def instrument(method, sites, nodes):
    @wraps(method)
    def emit(wrapper, *args, **kwargs):
        members = V.graph.scheduler.current_node.get_nodes()
        site = str(len(sites))
        sites[site] = {"kind": method.__name__, **call_metadata(members, nodes)}
        wrapper.writeline(Scope(site))
        result = method(wrapper, *args, **kwargs)
        wrapper.writeline(Scope())
        return result

    return emit


@contextmanager
def marked_calls(backend, metadata):
    from torch_npu._inductor.codegen.wrapper import NPUPythonWrapperCodeGen

    with ExitStack() as stack:

        def mark(cls, name):
            wrapped = instrument(
                getattr(cls, name), metadata["sites"], metadata["nodes"]
            )
            stack.enter_context(patch.object(cls, name, wrapped))

        if backend != "triton":
            from tilelang_compile_npu.wrapper import TileLangWrapperCodeGen

            mark(TileLangWrapperCodeGen, "generate_tilelang_call")
        for name in (
            "generate_kernel_call",
            "generate_fallback_kernel",
            "generate_extern_kernel_alloc",
            "generate_extern_kernel_out",
            "generate_extern_kernel_multi_out",
        ):
            mark(NPUPythonWrapperCodeGen, name)
        yield


class ScopedInterpreter(torch.fx.Interpreter):
    def run_node(self, node):
        if node.op in CALL_OPS:
            with torch.profiler.record_function(f"benchmark.site:{node.name}"):
                return super().run_node(node)
        return super().run_node(node)


def diagnostic_model(model, backend, metadata, compile_options=None):
    from benchmarks.measure import inductor_options

    if backend != "eager":
        compiler = torch._TorchCompileInductorWrapper(
            None, inductor_options(backend, compile_options), False
        )

    def capture(gm, inputs):
        if "nodes" in metadata:
            raise RuntimeError("Expected a single Dynamo graph")
        metadata["nodes"] = list(graph_nodes(gm))
        metadata["sites"] = {}
        if backend == "eager":
            for node in metadata["nodes"]:
                name = node["id"]
                metadata["sites"][name] = {"kind": "eager", "sources": [name]}
            return ScopedInterpreter(gm).run
        with marked_calls(backend, metadata):
            return compiler(gm, inputs)

    return torch.compile(model, backend=capture, fullgraph=True, dynamic=False)
