"""The model and input contracts shared by benchmark suites."""

import ast
import re
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from hashlib import sha256
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tokenize import open as open_python

BENCHMARKS_DIR = Path(__file__).resolve().parent
NAME_PATTERN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]*")


@dataclass(frozen=True)
class Case:
    model: str | Callable
    make_inputs: Callable
    tolerance: tuple[float, float] | None = None
    compile_options: dict = field(default_factory=dict)

    @property
    def model_name(self):
        if isinstance(self.model, str):
            return self.model
        model = self.model if hasattr(self.model, "__qualname__") else type(self.model)
        return f"{model.__module__}:{model.__qualname__}"

    def build(self, *, generator, device):
        from torch import nn

        model = self.model
        if isinstance(model, str):
            module, name = model.split(":", 1)
            model = getattr(import_module(module), name)
        if isinstance(model, nn.Module):
            model = model.to(device).eval()
        return model, self.make_inputs(generator=generator, device=device)


def _valid_name(name):
    return isinstance(name, str) and NAME_PATTERN.fullmatch(name) is not None


@dataclass(frozen=True)
class Suite:
    name: str
    cases: Mapping[str, Case]

    def __post_init__(self):
        if not _valid_name(self.name) or self.name == "all":
            raise ValueError(f"Invalid suite name {self.name!r}")
        if not isinstance(self.cases, Mapping) or not self.cases:
            raise ValueError(
                f"Suite {self.name!r} must contain a mapping of names to Case"
            )
        for name, case in self.cases.items():
            if not _valid_name(name):
                raise ValueError(f"Invalid case name {name!r} in suite {self.name!r}")
            if not isinstance(case, Case):
                raise ValueError(f"Case {name!r} in suite {self.name!r} must be a Case")


def _suite_name(path):
    with open_python(path) as source_file:
        source = source_file.read()
    if "SUITE" not in source:
        return None
    for statement in ast.parse(source, filename=str(path)).body:
        match statement:
            case (
                ast.Assign(targets=[ast.Name(id="SUITE")], value=value)
                | ast.AnnAssign(target=ast.Name(id="SUITE"), value=value)
            ):
                pass
            case _:
                continue
        match value:
            case ast.Call(func=ast.Name(id="Suite") | ast.Attribute(attr="Suite")):
                name = next(
                    (arg.value for arg in value.keywords if arg.arg == "name"),
                    value.args[0] if value.args else None,
                )
                if (
                    isinstance(name, ast.Constant)
                    and _valid_name(name.value)
                    and name.value != "all"
                ):
                    return name.value
                raise ValueError(f"{path}: Suite name must be a valid string literal")
    return None


def _add_suite(suites, name, path):
    previous = suites.setdefault(name, path)
    if previous != path:
        raise ValueError(f"Duplicate suite {name!r}: {previous} and {path}")


def discover_suites(directory=BENCHMARKS_DIR):
    suites = {}
    for path in sorted(directory.glob("*/*.py")):
        if path.is_file() and (name := _suite_name(path)) is not None:
            _add_suite(suites, name, path.resolve())
    return suites


def select_suites(selections, discovered):
    suites = {}
    for selection in selections:
        if selection == "all":
            for name, path in discovered.items():
                _add_suite(suites, name, path)
        elif selection in discovered:
            _add_suite(suites, selection, discovered[selection])
        else:
            path = Path(selection).resolve()
            if path.suffix != ".py" or not path.is_file():
                raise ValueError(
                    f"Unknown suite or Python script {selection!r}; use --list to see discovered suites"
                )
            name = _suite_name(path)
            if name is None:
                raise ValueError(f"{path}: missing SUITE = Suite(...) declaration")
            _add_suite(suites, name, path)
    if not suites:
        raise ValueError("No benchmark suites discovered")
    return suites


def _load_suite(path):
    if path.is_relative_to(BENCHMARKS_DIR):
        parts = path.relative_to(BENCHMARKS_DIR).with_suffix("").parts
        if all(part.isidentifier() for part in parts):
            return import_module(".".join(("benchmarks", *parts)))

    name = "_benchmark_suite_" + sha256(str(path).encode()).hexdigest()[:16]
    spec = spec_from_file_location(
        name, path, submodule_search_locations=[str(path.parent)]
    )
    module = module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def load_cases(suites):
    cases = {}
    for suite_name, path in suites.items():
        suite = getattr(_load_suite(path), "SUITE", None)
        if not isinstance(suite, Suite) or suite.name != suite_name:
            raise ValueError(f"{path}: SUITE must be a Suite named {suite_name!r}")
        cases.update(
            (f"{suite.name}/{name}", case) for name, case in suite.cases.items()
        )
    return cases


def normal_inputs(*shapes, dtype="float32"):
    """Create a factory for independent normal tensors of the given shapes."""

    def make_inputs(*, generator, device):
        import torch

        return tuple(
            torch.randn(shape, generator=generator, dtype=torch.float32).to(
                device=device, dtype=getattr(torch, dtype)
            )
            for shape in shapes
        )

    return make_inputs
