"""Generated frontends have real files and keep caller-owned outputs."""

import inspect
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tilelang_compile_npu.compiler import compile_kernel


@pytest.mark.parametrize(
    ("target", "execution_backend", "packed"),
    [
        ("ascend", "tvm_ffi", False),
        ("pto", "tvm_ffi", False),
        ("ascend", "cython", True),
        ("pto", "pto", True),
        ("ascend", "auto", True),
        ("pto", "auto", True),
    ],
)
def test_frontend_is_inspectable_and_output_is_explicit(
    monkeypatch, target, execution_backend, packed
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
        packed,
        target=target,
        execution_backend=execution_backend,
        pass_configs={"some.pass": True},
        compile_flags=["-O2"],
    )
    output = [0]
    kernel([2], [3], output)
    assert output == [5]


@pytest.mark.parametrize("profile", [False, True])
@pytest.mark.parametrize("entry_name", ["main", "tl_add_abcd1234"])
def test_generated_wrapper_reuses_the_tvm_ffi_entry(monkeypatch, profile, entry_name):
    from unittest.mock import Mock

    import tilelang
    from tilelang import tvm
    from tilelang.ascend import torch_exchange
    from tilelang.ascend.host_profile import maybe_wrap_host_profile

    monkeypatch.setenv("TILELANG_ASCEND_PROFILE", "1" if profile else "0")
    record = Mock(side_effect=lambda _: nullcontext())
    monkeypatch.setattr(torch.profiler, "record_function", record)
    install = Mock()
    monkeypatch.setattr(torch_exchange, "install_torch_npu_stream_exchange", install)
    entry = Mock()
    module = SimpleNamespace(**{entry_name: entry})
    executable = tvm.runtime.Executable(None)
    executable.jit = Mock(return_value=module)
    get_executable = Mock(return_value=executable)
    kernel = SimpleNamespace(
        adapter=SimpleNamespace(get_exportable_executable=get_executable),
        execution_backend_spec=SimpleNamespace(wrap_callable=maybe_wrap_host_profile),
        get_kernel_source=lambda: "generated device source",
    )

    def compile_frontend(prim_func, **options):
        assert str(prim_func.attrs["global_symbol"]) == entry_name
        kernel.prim_func = prim_func
        return kernel

    monkeypatch.setattr(tilelang, "compile", compile_frontend)
    frontend = (
        "import tilelang.ascend.language as T\n\n"
        "@T.prim_func\ndef main():\n    T.evaluate(0)\n"
    )
    symbol = None if entry_name == "main" else entry_name
    launch = compile_kernel(frontend, True, kernel_symbol=symbol)
    source, first, second = object(), object(), object()
    launch(source, first)
    launch(source, second)

    install.assert_called_once_with()
    get_executable.assert_called_once_with()
    executable.jit.assert_called_once_with()
    assert [call.args for call in entry.call_args_list] == [
        (source, first),
        (source, second),
    ]
    assert launch.get_kernel_source() == "generated device source"
    assert [call.args for call in record.call_args_list] == (
        [(f"tilelang::{entry_name}",)] * 2 if profile else []
    )
