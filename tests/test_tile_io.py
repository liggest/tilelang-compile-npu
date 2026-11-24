"""Device checks for every SIMD tail length and guarded global stores."""

import os

import pytest

from tilelang_compile_npu.codegen.kernel import TileLangKernel

pytestmark = [
    pytest.mark.npu,
    pytest.mark.skipif(os.getenv("TLCN_RUN_NPU") != "1", reason="requires NPU opt-in"),
]


def tail_prim_func():
    import tilelang.ascend.language as T

    block_size = TileLangKernel.block_size

    @T.prim_func
    def main(
        a: T.Tensor((block_size,), "float32"),
        b: T.Tensor((block_size,), "float32"),
        out: T.Tensor((2 * block_size,), "float32"),
        valid: T.int32,
    ):
        with T.Kernel(1):
            a_ub = T.alloc_shared((block_size,), "float32")
            b_ub = T.alloc_shared((block_size,), "float32")
            c_ub = T.alloc_shared((block_size,), "float32")
            T.fill(a_ub, 0.0)
            T.fill(b_ub, 0.0)
            T.copy(a[:valid], a_ub[:valid])
            T.copy(b[:valid], b_ub[:valid])
            with T.SimdVF():
                mask = T.simd.update_mask(valid, 32)
                left = T.simd.vld(a_ub[0])
                right = T.simd.vld(b_ub[0])
                summed = T.simd.vadd(left, right, mask)
                result = T.simd.vrelu(summed, mask)
                T.simd.vsts(c_ub[0], result, mask)
            T.copy(c_ub[:valid], out[:valid])

    return main


@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_all_valid_lengths_preserve_output_guard(target, tmp_path):
    import tilelang
    import torch

    kernel = tilelang.compile(
        tail_prim_func(), target=target, out_idx=None, execution_backend="tvm_ffi"
    )
    block_size = TileLangKernel.block_size
    limits = torch.finfo(torch.float32)
    # One composite expression exercises the template's mask/copy boundary and
    # the ReLU intrinsic used by codegen, including NPU-specific zero signs.
    left = [float("nan"), float("inf"), -float("inf"), -0.0, 0.0, -3.0, 3.0]
    right = [1.0, 0.0, 0.0, -0.0, -0.0, 1.0, -1.0]
    left += [limits.max, -limits.max, limits.tiny, -limits.tiny, 1.0]
    right += [limits.max, limits.max, 0.0, 0.0, float("nan")]
    repeats = (block_size + len(left) - 1) // len(left)
    a = torch.tensor((left * repeats)[:block_size], dtype=torch.float32, device="npu")
    b = torch.tensor((right * repeats)[:block_size], dtype=torch.float32, device="npu")
    expected = torch.relu(a + b).cpu()
    for valid in range(1, block_size + 1):
        out = torch.full((2 * block_size,), -12345.0, device="npu")
        kernel(a, b, out, valid)
        actual = out.cpu()
        torch.testing.assert_close(actual[:valid], expected[:valid], equal_nan=True)
        zeros = expected[:valid] == 0
        torch.testing.assert_close(
            torch.signbit(actual[:valid][zeros]), torch.signbit(expected[:valid][zeros])
        )
        assert torch.all(actual[valid:] == -12345.0), (target, valid)
    (tmp_path / "device_source.txt").write_text(kernel.get_kernel_source())
