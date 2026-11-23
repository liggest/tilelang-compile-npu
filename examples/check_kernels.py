"""Direct G0 toolchain smoke, separate from TorchInductor integration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch_npu

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

if triton is not None:

    @triton.jit
    def _triton_add(a, b, out, n: tl.constexpr, block: tl.constexpr):
        offsets = tl.program_id(0) * block + tl.arange(0, block)
        mask = offsets < n
        x = tl.load(a + offsets, mask, other=0.0)
        y = tl.load(b + offsets, mask, other=0.0)
        tl.store(out + offsets, x + y, mask)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("tilelang", "triton"), default="tilelang")
    parser.add_argument("--target", choices=("ascend", "pto"), default="ascend")
    parser.add_argument("--output-dir", default="tmp/implementation/G0/kernel-smoke")
    args = parser.parse_args()
    folder = Path(args.output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    torch.npu.set_device(0)
    x, y = torch.randn(1024, device="npu"), torch.randn(1024, device="npu")
    out = torch.empty_like(x)
    if args.backend == "triton":
        if triton is None:
            raise RuntimeError("The triton optional dependency is not installed")
        _triton_add[(4,)](x, y, out, n=1024, block=256)
    else:
        import tilelang
        import tilelang.ascend.language as T

        # Deliberately handwritten: this G0 check isolates the toolchain from
        # Inductor. examples/minimal_add.py exercises the real code generator.
        @T.prim_func
        def add(
            a: T.Tensor((1024,), "float32"),
            b: T.Tensor((1024,), "float32"),
            c: T.Tensor((1024,), "float32"),
        ):
            with T.Kernel(16) as bx:
                a_ub = T.alloc_shared((64,), "float32")
                b_ub = T.alloc_shared((64,), "float32")
                c_ub = T.alloc_shared((64,), "float32")
                base = bx * 64
                T.copy(a[base : base + 64], a_ub)
                T.copy(b[base : base + 64], b_ub)
                with T.SimdVF():
                    mask = T.simd.pset(32)
                    left = T.simd.vld(a_ub[0])
                    right = T.simd.vld(b_ub[0])
                    result = T.simd.vadd(left, right, mask)
                    T.simd.vsts(c_ub[0], result, mask)
                T.copy(c_ub, c[base : base + 64])

        kernel = tilelang.compile(
            add, target=args.target, out_idx=None, execution_backend="tvm_ffi"
        )
        kernel(x, y, out)
        (folder / "frontend.py").write_text(Path(__file__).read_text())
        (folder / "device_source.txt").write_text(kernel.get_kernel_source())
    torch.npu.synchronize()
    torch.testing.assert_close(out, x + y, rtol=1e-5, atol=1e-6)
    result = {
        "status": "PASS",
        "backend": args.backend,
        "target": args.target if args.backend == "tilelang" else None,
        "shape": [1024],
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "triton": getattr(triton, "__version__", None),
    }
    (folder / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
