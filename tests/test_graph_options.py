"""TileLang opt-in ACLGraph configuration, without needing a device."""

import pytest
import torch
from torch._inductor import config

import tilelang_compile_npu as tlcn


@pytest.fixture(autouse=True)
def install(monkeypatch):
    monkeypatch.delenv("TLCN_NPUGRAPH_EX", raising=False)
    monkeypatch.delenv("TORCHINDUCTOR_NPU_BACKEND", raising=False)
    tlcn.install()


def wrapper(**options):
    return torch._TorchCompileInductorWrapper(
        None, {"npu_backend": "tilelang", **options}, False
    )


def test_graph_option_is_a_per_compile_alias():
    original = config.triton.cudagraphs
    args = {"npu_backend": "tilelang", "tilelang_npugraph_ex": True}
    init = torch._TorchCompileInductorWrapper.__init__
    tlcn.install()
    assert torch._TorchCompileInductorWrapper.__init__ is init
    enabled = torch._TorchCompileInductorWrapper(None, args, False)
    assert args == {"npu_backend": "tilelang", "tilelang_npugraph_ex": True}
    assert enabled == wrapper(**{"triton.cudagraphs": True})
    assert enabled != wrapper(tilelang_npugraph_ex=False)
    assert enabled.config == {"npu_backend": "tilelang", "triton.cudagraphs": True}
    assert "triton.cudagraphs" not in wrapper().config
    with config.patch(enabled.config):
        assert config.triton.cudagraphs is True
        with config.patch(wrapper(tilelang_npugraph_ex=False).config):
            assert config.triton.cudagraphs is False
    assert config.triton.cudagraphs is original


def test_graph_alias_preserves_partition_and_rejects_conflicts():
    native = {"triton.cudagraphs": True}
    assert wrapper(tilelang_npugraph_ex=True, **native) == wrapper(**native)
    assert (
        wrapper(tilelang_npugraph_ex=True, graph_partition=False).config[
            "graph_partition"
        ]
        is False
    )
    with pytest.raises(ValueError, match="must agree"):
        wrapper(tilelang_npugraph_ex=False, **native)
    with pytest.raises(TypeError, match="tilelang_npugraph_ex must be a bool"):
        wrapper(tilelang_npugraph_ex=1)


def test_graph_env_default_is_scoped_to_tilelang(monkeypatch):
    monkeypatch.setenv("TLCN_NPUGRAPH_EX", "1")
    assert wrapper() == wrapper(tilelang_npugraph_ex=True)
    assert wrapper(tilelang_npugraph_ex=False).config["triton.cudagraphs"] is False
    assert wrapper(**{"triton.cudagraphs": False}).config["triton.cudagraphs"] is False
    for backend in ("default", "ascendc"):
        other = torch._TorchCompileInductorWrapper(
            None, {"npu_backend": backend}, False
        )
        assert "triton.cudagraphs" not in other.config

    monkeypatch.setenv("TLCN_NPUGRAPH_EX", "0")
    assert wrapper() == wrapper(tilelang_npugraph_ex=False)
    monkeypatch.setenv("TORCHINDUCTOR_NPU_BACKEND", "tilelang")
    implicit = torch._TorchCompileInductorWrapper("default", None, False)
    assert implicit.config["triton.cudagraphs"] is False
    explicit_mode = torch._TorchCompileInductorWrapper("reduce-overhead", None, False)
    assert explicit_mode.config["triton.cudagraphs"] is True


def test_invalid_graph_env_ignored_when_overridden(monkeypatch):
    monkeypatch.setenv("TLCN_NPUGRAPH_EX", "maybe")
    with pytest.raises(ValueError, match="TLCN_NPUGRAPH_EX"):
        wrapper()
    assert wrapper(tilelang_npugraph_ex=True).config["triton.cudagraphs"] is True
    assert torch._TorchCompileInductorWrapper(None, None, False).config == {}
