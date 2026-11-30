"""Check isolated package identities without allocating or testing NPU tensors."""

import argparse
import base64
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import site
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=("default", "both"), default="default")
    args = parser.parse_args()
    assert sys.version_info[:2] == (3, 12), sys.version
    assert sys.prefix != sys.base_prefix, "A virtual environment is required"
    cfg = (Path(sys.prefix) / "pyvenv.cfg").read_text().lower()
    assert "include-system-site-packages = false" in cfg, cfg
    assert not site.ENABLE_USER_SITE, "User site must be disabled"
    has_triton = importlib.util.find_spec("triton") is not None
    assert has_triton == (args.profile == "both"), (args.profile, has_triton)
    triton_namespace = None
    if has_triton:
        distribution = metadata.distribution("triton-ascend")
        entry = next(
            file
            for file in distribution.files
            if str(file) == "triton/compiler/compiler.py"
        )
        actual = hashlib.sha256(entry.locate().read_bytes()).digest()
        expected = entry.hash.value
        actual_encoded = base64.urlsafe_b64encode(actual).decode().rstrip("=")
        assert actual_encoded == expected, (
            "Triton core was overwritten; run bootstrap.sh both to install Ascend last"
        )
        assert "binary_extensions" in entry.locate().read_text(), (
            "Triton-Ascend binary_extensions support is missing"
        )
        triton_namespace = {
            "compiler": str(entry.locate()),
            "record_owner": "triton-ascend",
            "record_matches": True,
            "sha256": actual.hex(),
        }
    # Preserve native initialization order after the environment checks.
    import torch
    import torch_npu

    # isort: split
    import tilelang
    import tvm
    import tvm_ffi

    # isort: split
    import ptodsl
    import ptodsl._scalar

    # isort: split
    import ptoas._core

    assert torch.__version__.startswith("2.14."), torch.__version__
    assert torch_npu.__version__.startswith("2.14."), torch_npu.__version__
    print(
        json.dumps(
            {
                "python": sys.executable,
                "profile": args.profile,
                "system_site": False,
                "triton": has_triton,
                "triton_namespace": triton_namespace,
                "packages": {
                    m.__name__: {
                        "version": getattr(m, "__version__", None),
                        "file": m.__file__,
                    }
                    for m in (
                        torch,
                        torch_npu,
                        tilelang,
                        tvm,
                        tvm_ffi,
                        ptodsl,
                        ptodsl._scalar,
                        ptoas._core,
                    )
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
