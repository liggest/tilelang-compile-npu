"""Resolve the TileLang ACLGraph shorthand before Inductor validates options."""

import os
from functools import wraps


def _graph_options(options):
    # Config(alias=...) entries are excluded from Inductor's get_config_copy(),
    # so torch.compile rejects them before loading the device code generator.
    from torch_npu.utils._dynamo import _resolve_npu_backend

    if _resolve_npu_backend(options.get("npu_backend")) != "tilelang":
        return options

    native = "triton.cudagraphs"
    if "npugraph_ex" in options:
        options = options.copy()
        enabled = options.pop("npugraph_ex")
        if not isinstance(enabled, bool):
            raise TypeError("npugraph_ex must be a bool")
        if native in options and options[native] is not enabled:
            raise ValueError("npugraph_ex and triton.cudagraphs must agree")
        options[native] = enabled
    elif native not in options and "TLCN_NPUGRAPH_EX" in os.environ:
        default = os.environ["TLCN_NPUGRAPH_EX"]
        if default not in ("0", "1"):
            raise ValueError("TLCN_NPUGRAPH_EX must be 0 or 1")
        options = {**options, native: default == "1"}
    return options


def install_graph_options():
    """Keep the native option in compiler identity, cache keys and config scopes."""
    from torch import _TorchCompileInductorWrapper

    init = _TorchCompileInductorWrapper.__init__
    if getattr(init, "_tlcn_graph_options", False):
        return

    @wraps(init)
    def init_with_graph_options(self, mode, options, *args, **kwargs):
        if mode in (None, "default") and (
            (options and "npugraph_ex" in options) or "TLCN_NPUGRAPH_EX" in os.environ
        ):
            options = _graph_options(options or {})
        init(self, mode, options, *args, **kwargs)

    init_with_graph_options._tlcn_graph_options = True
    _TorchCompileInductorWrapper.__init__ = init_with_graph_options
