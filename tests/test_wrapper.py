"""Compiler options in generated Python must be valid and keep their meaning."""

import ast
import re
from functools import cache
from types import SimpleNamespace

import pytest
import torch
from torch._inductor.utils import IndentedBuffer

from tilelang_compile_npu.debug import dump_sources
from tilelang_compile_npu.wrapper import (
    TileLangWrapperCodeGen,
    _format_fx_origin,
)

SOURCE = "def main(): pass\n"


@pytest.fixture
def wrapper():
    definitions = []
    imports = IndentedBuffer()
    return SimpleNamespace(
        definitions=definitions,
        src_to_kernel={},
        imports=imports,
        add_import_once=cache(imports.writeline),
        define_kernel=lambda name, body: definitions.append((name, body)),
    )


def test_pass_config_enum_is_serializable_and_matches_string_key(wrapper):
    from tilelang.transform.pass_config import PassConfigKey

    definitions = wrapper.definitions
    requested = {"target": "ascend", "pass_configs": {PassConfigKey.TL_SIMPLIFY: {}}}
    first = TileLangWrapperCodeGen.define_tilelang_kernel(
        wrapper, SOURCE, requested, "add"
    )
    repeated = TileLangWrapperCodeGen.define_tilelang_kernel(
        wrapper,
        SOURCE,
        {"target": "ascend", "pass_configs": {"tl.Simplify": {}}},
        "add",
    )
    assert first == repeated
    assert len(definitions) == 1
    expression = ast.parse(definitions[0][1], mode="eval")
    submitted = {}

    def compile_kernel(source, fast_path, *, kernel_symbol, **options):
        assert fast_path is True
        assert source == SOURCE
        assert kernel_symbol == first.removesuffix("_kernel")
        submitted.update(options)

    eval(
        compile(expression, "<generated kernel definition>", "eval"),
        {
            "_tlcn_compile_kernel": compile_kernel,
        },
    )
    assert submitted["pass_configs"]["tl.Simplify"] == {}
    assert all(type(key) is str for key in submitted["pass_configs"])
    # Generation serializes a copy; the caller still owns its original dictionary.
    assert next(iter(requested["pass_configs"])) is PassConfigKey.TL_SIMPLIFY


def test_kernel_name_tracks_source_and_compile_options(wrapper):
    define = TileLangWrapperCodeGen.define_tilelang_kernel
    options = {"target": "ascend", "execution_backend": "tvm_ffi"}
    name = define(wrapper, SOURCE, options, "add")
    assert re.fullmatch(r"tl_add_[0-9a-f]{8}_kernel", name)
    assert name == define(wrapper, SOURCE, dict(reversed(options.items())), "add")
    different_source = define(wrapper, "def main(): return 1\n", options, "add")
    different_target = define(wrapper, SOURCE, {**options, "target": "pto"}, "add")
    assert len({name, different_source, different_target}) == 3
    assert wrapper.imports.getvalue().splitlines() == [
        "from tilelang_compile_npu.compiler import compile_kernel as _tlcn_compile_kernel"
    ]


def test_dump_records_the_kernel_symbol(wrapper, tmp_path):
    name = TileLangWrapperCodeGen.define_tilelang_kernel(
        wrapper, SOURCE, {"target": "ascend"}, "add"
    )
    wrapper_file = tmp_path / "wrapper.py"
    wrapper_file.write_text(f"{name} = {wrapper.definitions[0][1]}\n")
    device_source = f"void {name}() {{}}"
    namespace = {name: SimpleNamespace(get_kernel_source=lambda: device_source)}
    dump = tmp_path / "dump"

    dump_sources(dump, wrapper_file, namespace)

    (graph,) = dump.iterdir()
    frontend = (graph / f"{name}.py").read_text()
    assert frontend.startswith(SOURCE)
    assert f"with_attr('global_symbol', {name.removesuffix('_kernel')!r})" in frontend
    assert (graph / f"{name}_device.asc").read_text() == device_source


def test_fx_origin_adds_operator_for_an_alias():
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    relu = graph.call_function(torch.ops.aten.relu.default, (x,), name="relu_3")
    view = graph.call_function(
        torch.ops.aten.reshape.default, (relu, [-1]), name="view"
    )
    assert _format_fx_origin(relu) == "relu_3"
    assert _format_fx_origin(view) == "view=aten.reshape"


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({}, id="missing"),
        pytest.param({"pass_configs": None}, id="none"),
        pytest.param({"pass_configs": {}}, id="empty"),
        pytest.param(
            {"pass_configs": {"tl.emit_line_directives": True}}, id="boolean-value"
        ),
    ],
)
def test_wrapper_leaves_pass_config_defaults_and_values_to_compiler(
    wrapper, monkeypatch, options
):
    monkeypatch.setenv("TILELANG_EMIT_LINE_DIRECTIVES", "2")
    requested = {"target": "ascend", **options}
    TileLangWrapperCodeGen.define_tilelang_kernel(wrapper, SOURCE, requested, "add")

    def compile_kernel(source, fast_path, *, kernel_symbol, **options):
        return options

    submitted = eval(
        wrapper.definitions[0][1],
        {"_tlcn_compile_kernel": compile_kernel},
    )
    assert submitted == requested
    if requested.get("pass_configs"):
        assert submitted["pass_configs"]["tl.emit_line_directives"] is True


def test_partitions_share_module_kernel_but_emit_local_calls(monkeypatch):
    from torch._inductor.virtualized import V

    # Avoid generating the module's device-specific preamble in this CPU test.
    monkeypatch.setattr(TileLangWrapperCodeGen, "write_header", lambda self: None)
    monkeypatch.setattr(TileLangWrapperCodeGen, "write_prefix", lambda self: None)
    graph = SimpleNamespace(
        cpp_wrapper=False, aot_mode=False, is_dual_wrapper_mode=False, constant_reprs={}
    )
    with V.set_graph_handler(graph):
        root = TileLangWrapperCodeGen.create(False, None, None)
        for i in range(2):
            signature = object()
            partition = root.create(True, f"partition_{i}", root, signature)
            assert partition.partition_signatures is signature
            partition.generate_tilelang_call(
                SOURCE, {"target": "ascend"}, [], ["add"], [f"in{i}", f"out{i}"]
            )
            (name,) = root.src_to_kernel.values()
            assert partition.lines[-1] == f"{name}(in{i}, out{i})"
            assert "_tlcn_compile_kernel" not in partition.imports.getvalue()

    assert len(root.lines) == 1
    assert root.imports.getvalue().count("_tlcn_compile_kernel") == 1


def test_control_flow_subgraphs_remain_unsupported():
    with pytest.raises(NotImplementedError, match="graph partition"):
        TileLangWrapperCodeGen.create(True, "branch", None)
