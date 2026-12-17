"""Capture the demo environment on request; never used by kernel compilation."""

import argparse
import importlib
import importlib.metadata as metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def environment_manifest(*, query_devices=False):
    packages = {}
    for name in (
        "tilelang-compile-npu",
        "cann-cann",
        "torch",
        "torch-npu",
        "tilelang",
        "apache-tvm-ffi",
        "ptoas",
        "triton",
        "triton-ascend",
    ):
        try:
            distribution = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        direct_url = distribution.read_text("direct_url.json")
        packages[name] = {
            "version": distribution.version,
            "direct_url": json.loads(direct_url) if direct_url else None,
        }

    modules = {}
    for name in ("torch", "torch_npu", "tilelang", "tvm", "tvm_ffi", "ptodsl", "ptoas"):
        module = importlib.import_module(name)
        modules[name] = {
            "file": module.__file__,
            "version": getattr(module, "__version__", None),
        }

    tools = {}
    for name in ("bisheng", "ptoas"):
        executable = shutil.which(name)
        if executable:
            version = subprocess.run(
                [executable, "--version"], capture_output=True, text=True, check=False
            )
            tools[name] = {"path": executable, "version": version.stdout.strip()}

    manifest = {
        "python": {"executable": sys.executable, "version": sys.version},
        "platform": platform.platform(),
        "packages": packages,
        "modules": modules,
        "tools": tools,
        "environment": {
            name: os.environ.get(name)
            for name in ("ASCEND_HOME_PATH", "CC", "CXX", "TORCHINDUCTOR_NPU_BACKEND")
        },
    }
    if query_devices:
        import torch

        manifest["devices"] = {
            "available": torch.npu.is_available(),
            "count": torch.npu.device_count(),
        }
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--devices", action="store_true", help="query NPU availability")
    args = parser.parse_args()
    text = json.dumps(
        environment_manifest(query_devices=args.devices), indent=2, sort_keys=True
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
