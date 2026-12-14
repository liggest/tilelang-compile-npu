"""Save the wrapper and its compiled TileLang kernels for inspection."""

import ast
from pathlib import Path
from tempfile import TemporaryDirectory

# Match the device source names used by TileLang's Ascend and PTO TVM-FFI caches.
_DEVICE_SOURCE_SUFFIXES = {"ascend": ".asc", "pto": ".ptodsl.py"}


def dump_sources(directory, wrapper_file, namespace):
    wrapper = Path(wrapper_file).read_text(encoding="utf-8")
    sources = {"wrapper.py": wrapper}
    for statement in ast.parse(wrapper).body:
        match statement:
            case ast.Assign(
                targets=[ast.Name(id=name)],
                value=ast.Call(
                    func=ast.Name(id="_tlcn_compile_kernel"),
                    args=[source, *_],
                    keywords=[
                        *keywords,
                        ast.keyword(arg=None, value=ast.Dict(keys=keys, values=values)),
                    ],
                ),
            ):
                target = next(
                    (
                        value.value
                        for key, value in zip(keys, values, strict=True)
                        if isinstance(key, ast.Constant)
                        and key.value == "target"
                        and isinstance(value, ast.Constant)
                    ),
                    None,
                )
                suffix = _DEVICE_SOURCE_SUFFIXES.get(target, ".txt")
                frontend = ast.literal_eval(source)
                symbol = next(
                    (
                        ast.literal_eval(keyword.value)
                        for keyword in keywords
                        if keyword.arg == "kernel_symbol"
                    ),
                    None,
                )
                if symbol is not None:
                    frontend = (
                        f"{frontend.rstrip()}\n\n"
                        f"main = main.with_attr('global_symbol', {symbol!r})\n"
                    )
                sources[f"{name}.py"] = frontend
                sources[f"{name}_device{suffix}"] = namespace[name].get_kernel_source()

    root = Path(directory).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    # Publish the whole graph at once and keep different processes and graphs
    # from overwriting each other's files.
    with TemporaryDirectory(dir=root, prefix=".graph-") as staging_dir:
        staging = Path(staging_dir)
        for name, source in sources.items():
            (staging / name).write_text(source, encoding="utf-8")
        staging.rename(staging.with_name(staging.name.removeprefix(".")))
