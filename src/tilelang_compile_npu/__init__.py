"""TileLang device code generation for TorchInductor on NPU."""

__version__ = "0.1.0"


def install() -> None:
    """Declare the backend and its per-compile options; do not activate it."""
    from torch._inductor import config
    from torch.utils._config_module import Config, _ConfigEntry
    from torch_npu._inductor import _BACKEND_LOADERS

    from .loader import load_tilelang_backend

    # Use the same option mechanism as torch_npu's npu_backend entry.
    # Values are scoped by Inductor's config_patches, not stored in this package.
    config._config.setdefault(
        "tilelang_options",
        _ConfigEntry(Config(default={}), name="tilelang_options"),
    )
    _BACKEND_LOADERS["tilelang"] = load_tilelang_backend
