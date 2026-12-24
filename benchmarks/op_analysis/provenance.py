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
    elif type(buffer).__name__ == "RMSNormRopeBuffer":
        # The replacement node alone carries only the original RoPE call.
        yield from buffer.fused_nodes
    elif type(buffer).__name__ == "EmbeddingBagBuffer":
        # A single launch can cover multiple independent FX calls.
        for table in buffer.live_tables():
            yield table.get_origin_node()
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
        writer = kwargs.get("writer", wrapper)
        writer.writeline(Scope(site))
        result = method(wrapper, *args, **kwargs)
        writer.writeline(Scope())
        return result

    return emit


@contextmanager
def marked_calls(backend, metadata):
    from torch_npu._inductor.codegen.wrapper import (
        NPUPythonWrapperCodeGen,
        NPUSubgraphPythonWrapperCodegen,
    )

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
            mark(NPUSubgraphPythonWrapperCodegen, name)
        yield


class ScopedInterpreter(torch.fx.Interpreter):
    def run_node(self, node):
        if node.op in CALL_OPS:
            with torch.profiler.record_function(f"benchmark.site:{node.name}"):
                return super().run_node(node)
        return super().run_node(node)


def mark_npugraph_forward(codegen, metadata):
    """Annotate the final npugraph_ex FX assignments, after vendor rewrites."""

    @wraps(codegen)
    def emit(graph, gm, *args, **kwargs):
        code = codegen(graph, gm, *args, **kwargs)
        nodes = {n.name: n for n in gm.graph.nodes if n.op in CALL_OPS}
        lines = []
        for line in code.splitlines(keepends=True):
            body = line.lstrip()
            name, sep, _ = body.partition(" = ")
            if sep and name in nodes:
                node = nodes[name]
                sources = sorted(set(source_names(node.meta.get("from_node", ()))))
                site = f"fx:{name}"
                metadata["sites"][site] = {"kind": "npugraph_ex", "sources": sources}
                indent = line[: len(line) - len(body)]
                lines.append(
                    f"{indent}with torch.profiler.record_function('benchmark.site:{site}'):\n"
                )
                line = "    " + line
            lines.append(line)
        return "".join(lines)

    return emit


@contextmanager
def graph_markers(backend, metadata):
    """Include graph input copies in device totals without assigning them to FX."""
    with ExitStack() as stack:
        if backend == "npugraph_ex":
            from npugraph_ex._acl_concrete_graph.acl_graph import AclGraph
            from npugraph_ex._acl_concrete_graph.fx2acl_converter import (
                AclConcreteGraph,
            )

            emit = mark_npugraph_forward(AclConcreteGraph._codegen_fx_forward, metadata)
            stack.enter_context(
                patch.object(AclConcreteGraph, "_codegen_fx_forward", emit)
            )
            cls, method = AclGraph, "process_input"
        else:
            from torch_npu.npu._graph_tree import NPUGraphNode

            cls, method = NPUGraphNode, "_copy_inputs_and_remove_from_src"
        copy = getattr(cls, method)

        @wraps(copy)
        def marked_copy(*args, **kwargs):
            with torch.profiler.record_function("benchmark.site:graph_input"):
                return copy(*args, **kwargs)

        stack.enter_context(patch.object(cls, method, marked_copy))
        yield


def diagnostic_model(model, backend, metadata, compile_options=None):
    from benchmarks.measure import inductor_options, npugraph_ex_options

    if backend == "npugraph_ex":
        compiler = torch._dynamo.lookup_backend(backend)
        options = npugraph_ex_options()
    elif backend != "eager":
        compiler = torch._TorchCompileInductorWrapper(
            None,
            inductor_options(
                backend, compile_options, aclgraph=metadata.get("aclgraph", False)
            ),
            False,
        )

    def capture(gm, inputs):
        if "nodes" in metadata:
            raise RuntimeError("Expected a single Dynamo graph")
        metadata["nodes"] = list(graph_nodes(gm))
        metadata["sites"] = {}
        if metadata.get("aclgraph"):
            metadata["sites"]["graph_input"] = {"kind": "graph_input", "sources": []}
        if backend == "npugraph_ex":
            return compiler(gm, inputs, options=options)
        if backend == "eager":
            for node in metadata["nodes"]:
                name = node["id"]
                metadata["sites"][name] = {"kind": "eager", "sources": [name]}
            return ScopedInterpreter(gm).run
        with marked_calls(backend, metadata):
            return compiler(gm, inputs)

    return torch.compile(model, backend=capture, fullgraph=True, dynamic=False)
