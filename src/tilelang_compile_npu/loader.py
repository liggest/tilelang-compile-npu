"""Register TileLang and isolate torch_npu 2.14 compatibility workarounds."""


def _patch_view_folding() -> None:
    import sys
    from functools import wraps

    from torch._inductor import config
    from torch_npu._inductor import _get_backend

    # Triton installs this post-grad pass globally. In torch_npu 2.14 it
    # replaces pointwise nodes without copying low_precision_pointwise_barrier.
    # Leave absent, disabled and already wrapped passes alone.
    passes = sys.modules.get("torch_npu._inductor.fx_passes.ascend_custom_passes")
    if passes is None:
        return
    original = getattr(passes.ascend_graph_pass, "fold_sink_view", None)
    if original is None:
        return

    @wraps(original)
    def fold_with_precision(graph):
        if not config.emulate_precision_casts or _get_backend() != "tilelang":
            return original(graph)

        # FX reports the replacement by name. Track only nodes created by
        # this pass, including intermediate views moved through another view.
        module = graph.owning_module
        if module is None:
            return original(graph)
        created = {}

        def remember(node):
            created[node.name] = node

        def transfer(old, new, user):
            barrier = "low_precision_pointwise_barrier"
            if not old.meta.get(barrier):
                return
            device = getattr(old.meta.get("val"), "device", None)
            view = created.get(new)
            if device is None or device.type != "npu" or view is None:
                return
            # op(view(x), ...) -> view(op(x, ...)). Round the new op, not
            # the view. Its own FakeTensor describes the pre-view shape.
            if passes.ascend_graph_pass.check_view(view):
                pointwise = view.args[0]
                if pointwise.target == old.target:
                    pointwise.meta[barrier] = True

        module._register_create_node_hook(remember)
        try:
            with module._set_replace_hook(transfer):
                return original(graph)
        finally:
            module._unregister_create_node_hook(remember)

    for group in passes.ASCEND_CUSTOME_PASS_REGISTER[passes.PassType.POST].values():
        if original in group:
            group[group.index(original)] = fold_with_precision


def register_backends() -> None:
    import torch_npu
    from torch_npu import _inductor as npu_inductor

    loaders = npu_inductor._BACKEND_LOADERS
    loaders["tilelang"] = load_tilelang_backend
    # Leave custom loaders and newer torch_npu versions intact.
    if (
        torch_npu.__version__.split(".", 2)[:2] == ["2", "14"]
        and loaders.get("default") is npu_inductor._load_triton_backend
    ):
        from .triton_decomposition_compat import load_triton_backend

        loaders["default"] = load_triton_backend


def load_tilelang_backend() -> None:
    from importlib.util import find_spec

    import torch_npu
    from torch._inductor import scheduler
    from torch._inductor.codegen.common import register_backend_for_device
    from torch_npu._compat.inductor import patch_device_to_aten

    from .attention import AttentionLayoutPass
    from .lowering import register_lowerings
    from .scheduling import TileLangScheduling
    from .triton_decomposition_compat import register_tilelang_decompositions
    from .wrapper import TileLangWrapperCodeGen

    # torch_npu registers device interfaces/overrides during _inductor import.
    # Reuse its PyTorch 2.14 NPU -> PrivateUse1 mapping as well.
    patch_device_to_aten()
    if torch_npu.__version__.split(".", 2)[:2] == ["2", "14"]:
        _patch_view_folding()
    register_lowerings()

    # torch_npu adds NPU to GPU_TYPES. Scheduler.create_backend then requires
    # has_triton() even for a non-Triton scheduling backend (scheduler.py:9305).
    # Only the active TileLang backend bypasses this gate; other backends
    # still use the native Triton availability probe.
    scheduler.has_triton = _has_triton_or_tilelang
    if find_spec("torch_npu._inductor.compile_options") is None:
        register_backend_for_device(
            "npu",
            TileLangScheduling,
            TileLangWrapperCodeGen,
            device_custom_pass=AttentionLayoutPass(),
        )
    else:
        # The newer helper keeps the config owner for options such as npu.npu_backend.
        from torch_npu._inductor.compile_options import register_npu_backend

        register_npu_backend(TileLangScheduling, TileLangWrapperCodeGen)

    register_tilelang_decompositions()


def _has_triton_or_tilelang():
    from torch.utils._triton import has_triton
    from torch_npu._inductor import _get_backend

    return _get_backend() == "tilelang" or has_triton()
