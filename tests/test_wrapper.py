"""Compiler options in generated Python must be valid and keep their meaning."""

import ast
from itertools import count
from types import SimpleNamespace

import pytest
from torch._inductor.utils import IndentedBuffer

from tilelang_compile_npu.wrapper import TileLangWrapperCodeGen


@pytest.fixture
def wrapper():
    definitions = []
    return SimpleNamespace(
        definitions=definitions,
        src_to_kernel={},
        imports=IndentedBuffer(),
        next_kernel_suffix=count().__next__,
        define_kernel=lambda name, body: definitions.append((name, body)),
    )


def test_pass_config_enum_is_serializable_and_matches_string_key(wrapper):
    from tilelang.transform.pass_config import PassConfigKey

    definitions = wrapper.definitions
    requested = {"target": "ascend", "pass_configs": {PassConfigKey.TL_SIMPLIFY: {}}}
    first = TileLangWrapperCodeGen.define_tilelang_kernel(wrapper, "source", requested)
    repeated = TileLangWrapperCodeGen.define_tilelang_kernel(
        wrapper, "source", {"target": "ascend", "pass_configs": {"tl.Simplify": {}}}
    )
    assert first == repeated
    assert len(definitions) == 1
    expression = ast.parse(definitions[0][1], mode="eval")
    submitted = {}

    def compile_kernel(source, fast_path, **options):
        assert fast_path is True
        assert source == "source"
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
    TileLangWrapperCodeGen.define_tilelang_kernel(wrapper, "source", requested)
    submitted = eval(
        wrapper.definitions[0][1],
        {"_tlcn_compile_kernel": lambda source, fast_path, **options: options},
    )
    assert submitted == requested
    if requested.get("pass_configs"):
        assert submitted["pass_configs"]["tl.emit_line_directives"] is True
