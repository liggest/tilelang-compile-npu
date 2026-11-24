"""Compiler options in generated Python must be valid and keep their meaning."""

import ast
from itertools import count
from types import SimpleNamespace

from torch._inductor.utils import IndentedBuffer

from tilelang_compile_npu.wrapper import TileLangWrapperCodeGen


def test_pass_config_enum_is_serializable_and_matches_string_key():
    from tilelang.transform.pass_config import PassConfigKey

    definitions = []
    wrapper = SimpleNamespace(
        src_to_kernel={},
        imports=IndentedBuffer(),
        next_kernel_suffix=count().__next__,
        define_kernel=lambda name, body: definitions.append((name, body)),
    )
    requested = {"target": "ascend", "pass_configs": {PassConfigKey.TL_SIMPLIFY: {}}}
    first = TileLangWrapperCodeGen.define_tilelang_kernel(wrapper, "source", requested)
    repeated = TileLangWrapperCodeGen.define_tilelang_kernel(
        wrapper, "source", {"target": "ascend", "pass_configs": {"tl.Simplify": {}}}
    )
    assert first == repeated
    assert len(definitions) == 1
    expression = ast.parse(definitions[0][1], mode="eval")
    submitted = {}

    def compile_kernel(source, **options):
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
    # Generation normalizes a copy; the caller still owns its original dictionary.
    assert next(iter(requested["pass_configs"])) is PassConfigKey.TL_SIMPLIFY
