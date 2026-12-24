"""TileLang device code generation for TorchInductor on NPU."""

__version__ = "0.1.0"


def install() -> None:
    """Declare the backend and its per-compile options; do not activate it."""
    from .loader import register_backends
    from .options import register_options

    register_backends()
    register_options()
