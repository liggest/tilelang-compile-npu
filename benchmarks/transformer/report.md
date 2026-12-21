# NPU benchmark — transformer

Device 0 · Ascend950PR_957b

torch 2.14.0+cpu · torch-npu 2.14.0 · triton-ascend 3.6.0.post2 · tilelang 0.1.16 · ptoas 0.76 · cann-cann 0.2.1 · CANN 9.2.0

Seed 42 · Warmup ≥ 200 ms · 200 end-to-end samples · 20 profiled forwards per case and backend.

Both metrics are in µs per model call. Speedup is eager time / backend time.

| Case | Backend | End-to-end median (µs) | E2E speedup | Kernel sum (µs) | Kernel speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| transformer/clip-vit-b32 | torch.compile / eager | 202.989 | 1.00× | 105.643 | 1.00× |
| transformer/clip-vit-b32 | Inductor / Triton-Ascend | 247.967 | 0.82× | 90.814 | 1.16× |
| transformer/clip-vit-b32 | Inductor / TileLang / Ascend | 146.810 | 1.38× | 79.710 | 1.33× |
| transformer/clip-vit-b32 | Inductor / TileLang / PTO | 132.028 | 1.54× | 79.568 | 1.33× |
| transformer/qwen3-0_6b-prefill | torch.compile / eager | 429.234 | 1.00× | 333.546 | 1.00× |
| transformer/qwen3-0_6b-prefill | Inductor / Triton-Ascend | 377.781 | 1.14× | 274.787 | 1.21× |
| transformer/qwen3-0_6b-prefill | Inductor / TileLang / Ascend | 286.084 | 1.50× | 257.554 | 1.30× |
| transformer/qwen3-0_6b-prefill | Inductor / TileLang / PTO | 337.982 | 1.27× | 258.745 | 1.29× |
| transformer/qwen3-0_6b-prefill-bf16 | torch.compile / eager | 303.971 | 1.00× | 185.022 | 1.00× |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / Triton-Ascend | error | — | — | — |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / TileLang / Ascend | 225.999 | 1.35× | 101.499 | 1.82× |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / TileLang / PTO | 280.065 | 1.09× | 103.791 | 1.78× |

## Errors

- transformer/qwen3-0_6b-prefill-bf16 / triton — AssertionError: Output leaf 0: Tensor-likes are not equal!
