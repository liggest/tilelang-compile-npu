"""Isolate Triton's Inductor decomposition overrides from TileLang.

torch_npu restores lowerings on backend switches, but its decomposition table
is shared across backends and devices. Only take ownership of known entries.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch._inductor import config, decomposition

aten = torch.ops.aten


def _layer_norm(input, normalized_shape, weight, bias, eps):
    # Keep the native boundary for the precision-preserving TileLang template.
    low_precision = input.dtype in (torch.float16, torch.bfloat16)
    if config.emulate_precision_casts and low_precision:
        return NotImplemented
    return decomposition._native_layer_norm(input, normalized_shape, weight, bias, eps)


def _keep_decimal_round(x, *, decimals=0):
    # Inductor registers int_noop(x) for the whole round packet. It cannot
    # accept decimals= and must not erase a native decimal round mid-graph.
    return False


def _protect_decimal_round():
    from torch._inductor.fx_passes import post_grad

    op = aten.round.decimals
    if post_grad.noop_registry.get(op) == (post_grad.int_noop, 0):
        post_grad.noop_registry[op] = (
            _TileLangDecomposition(_keep_decimal_round, post_grad.int_noop),
            0,
        )


def _tilelang_rules():
    from torch._decomp.decompositions import matmul

    return {
        aten.round.decimals: None,
        aten.gelu.default: decomposition.inductor_decompositions[aten.gelu.default],
        # Preserve the op for SIMD lowering. Triton's exp(x) - 1 loses small x.
        aten.expm1.default: None,
        aten.native_layer_norm.default: _layer_norm,
        aten.native_group_norm.default: None,
        aten.addmm.default: decomposition.addmm,
        aten.matmul.default: matmul,
    }


def _triton_owned(fn):
    if getattr(fn, "__module__", None) != "torch_npu._inductor.decomposition":
        return False
    name = getattr(fn, "__qualname__", "")
    return (
        name.startswith("_register_triton_decompositions.") or name == "_matmul_triton"
    )


@dataclass(frozen=True)
class _TileLangDecomposition:
    tilelang: Callable | None
    original: Callable | None

    def __call__(self, x, *args, **kwargs):
        from torch_npu._inductor import _get_backend

        # Leaving _NpuBackendScope restores the environment before the next
        # backend reload. A CPU trace or a cached table may still reach us.
        active = x.device.type == "npu" and _get_backend() == "tilelang"
        fn = self.tilelang if active else self.original
        return NotImplemented if fn is None else fn(x, *args, **kwargs)


def register_tilelang_decompositions():
    table = decomposition.decompositions
    for op, rule in _tilelang_rules().items():
        current = table.get(op)
        # Scaling before round changes half-way results and overflows FP16.
        if op is aten.round.decimals and current is decomposition.round_dec:
            _protect_decimal_round()
            table[op] = _TileLangDecomposition(rule, current)
            continue
        if current is rule:
            continue
        # Keep normalization boundaries until we know the device and layout.
        upstream_norm = (
            op is aten.native_layer_norm.default
            and current is decomposition._native_layer_norm
        ) or (
            op is aten.native_group_norm.default
            and current is torch._refs.native_group_norm
        )
        if current is None or upstream_norm or _triton_owned(current):
            table[op] = _TileLangDecomposition(rule, current)
    decomposition.fast_random_decomps.cache_clear()


def load_triton_backend():
    """Undo our own registrations before torch_npu 2.14 populates its table."""
    from torch_npu._inductor import _load_triton_backend

    table = decomposition.decompositions
    installed = {}
    for op in _tilelang_rules():
        current = table.get(op)
        if isinstance(current, _TileLangDecomposition):
            installed[op] = current
            if current.original is None:
                del table[op]
            else:
                table[op] = current.original

    # Triton replaces its other entries but re-registers erfc without
    # removing the previous overloads. Preserve custom entries.
    stale = {}
    for name in aten.erfc.overloads():
        op = getattr(aten.erfc, name)
        if _triton_owned(table.get(op)):
            stale[op] = table.pop(op)

    decomposition.fast_random_decomps.cache_clear()
    try:
        _load_triton_backend()
    except BaseException:
        # torch_npu only marks the new backend as loaded after success.
        table.update(installed)
        raise
    finally:
        for op, previous in stale.items():
            table.setdefault(op, previous)
        decomposition.fast_random_decomps.cache_clear()
