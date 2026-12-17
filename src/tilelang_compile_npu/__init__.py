"""TileLang device code generation for TorchInductor on NPU."""

__version__ = "0.1.0"


def install() -> None:
    """Declare the backend and its per-compile options; do not activate it."""
    import os

    import torch_npu
    from torch._inductor import config
    from torch.utils._config_module import Config, _ConfigEntry
    from torch_npu import _inductor as npu_inductor

    from .graph_options import install_graph_options
    from .loader import install_triton_reload_workaround, load_tilelang_backend

    # Use the same option mechanism as torch_npu's npu_backend entry.
    # Values are scoped by Inductor's config_patches, not stored in this package.
    config._config.setdefault(
        "tilelang_options",
        _ConfigEntry(Config(default={}), name="tilelang_options"),
    )
    # Include the environment default in Inductor's cache configuration so a
    # wrapper built without dumping cannot satisfy a request to dump sources.
    config._config.setdefault(
        "tilelang_dump_dir",
        _ConfigEntry(
            Config(default=os.environ.get("TLCN_DUMP_DIR", "")),
            name="tilelang_dump_dir",
        ),
    )
    npu_inductor._BACKEND_LOADERS["tilelang"] = load_tilelang_backend
    install_graph_options()
    if torch_npu.__version__.split(".", 2)[:2] == ["2", "14"]:
        install_triton_reload_workaround(npu_inductor)
