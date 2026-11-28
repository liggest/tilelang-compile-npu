"""Check that paired measurements preserve backend order and raw samples."""

import importlib.util
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"


def load_benchmark():
    modules = {}
    for name in ("compare", "paired"):
        spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, modules):
            spec.loader.exec_module(module)
        modules[name] = module
    return modules["paired"]


def test_backend_orders_balance_every_position():
    paired = load_benchmark()
    labels = ("triton", "ascend", "pto")
    orders = paired.backend_orders(labels)
    assert len(orders) == 30
    assert len(set(orders)) == 6
    for position in range(3):
        assert Counter(order[position] for order in orders) == dict.fromkeys(labels, 10)


def test_variants_keep_independent_code_and_original_closure():
    paired = load_benchmark()
    scale = 0.5

    def model(a, b):
        return (a + b) * scale

    variants = [paired.clone_function(model, target) for target in ("ascend", "pto")]
    assert variants[0].__code__ is not variants[1].__code__
    assert all(variant.__code__ is not model.__code__ for variant in variants)
    assert [variant(3, 5) for variant in variants] == [4, 4]


def test_measurement_keeps_slow_samples(monkeypatch):
    paired = load_benchmark()
    labels = ("triton", "ascend", "pto")
    functions = {label: object() for label in labels}
    samples = {fn: iter([1000.0] + [1.0] * 29) for fn in functions.values()}
    clock = iter((0.0, 1.0))
    monkeypatch.setattr(paired.time, "perf_counter", lambda: next(clock))
    monkeypatch.setattr(
        paired.compare,
        "wall_call",
        lambda fn, inputs, npu: (None, next(samples[fn])),
    )
    torch = SimpleNamespace(
        npu=object(),
        _TorchCompileInductorWrapper=SimpleNamespace(__call__=None),
    )
    result = paired.measure(torch, functions, [])
    assert len(result["raw_rounds"]) == 30
    for label in labels:
        values = result["summary_us"][label]
        assert len(values["samples"]) == 30
        assert max(values["samples"]) == 1_000_000.0
        assert values["median"] == 1000.0
