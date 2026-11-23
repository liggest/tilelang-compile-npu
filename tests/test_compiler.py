"""Generated frontends have real files and keep caller-owned outputs."""

import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tilelang_compile_npu.compiler import compile_kernel


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize("execution_backend", ["tvm_ffi", "cython"])
def test_frontend_is_inspectable_and_output_is_explicit(
    monkeypatch, target, execution_backend
):
    source = "def main(x, y, out):\n    out[0] = x[0] + y[0]\n"

    def compile_frontend(prim_func, **options):
        assert options == {
            "target": target,
            "out_idx": None,
            "execution_backend": execution_backend,
            "pass_configs": {"some.pass": True},
            "compile_flags": ["-O2"],
        }
        assert inspect.getsource(prim_func) == source
        assert Path(inspect.getsourcefile(prim_func)).is_file()
        return prim_func

    monkeypatch.setitem(
        sys.modules, "tilelang", SimpleNamespace(compile=compile_frontend)
    )
    kernel = compile_kernel(
        source,
        target=target,
        execution_backend=execution_backend,
        pass_configs={"some.pass": True},
        compile_flags=["-O2"],
    )
    output = [0]
    kernel([2], [3], output)
    assert output == [5]
