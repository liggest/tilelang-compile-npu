# NPU benchmark — transformer

Device 0 · Ascend950PR_957b

torch 2.14.0+cpu · torch-npu 2.14.0 · triton-ascend 3.6.0.post2 · tilelang 0.1.16 · ptoas 0.76 · cann-cann 0.2.1 · CANN 9.2.0

Seed 42 · Warmup ≥ 200 ms · 200 end-to-end samples · 20 profiled forwards per case and backend.

Speedup is eager time / backend time. End-to-end includes NPU synchronization.

| Case | Backend | End-to-end median (µs) | E2E speedup | Kernel sum (µs) | Kernel speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| transformer/clip-vit-b32 | torch.compile / eager | 221.823 | 1.00× | 105.937 | 1.00× |
| transformer/clip-vit-b32 | Inductor / Triton-Ascend | 172.159 | 1.29× | 90.292 | 1.17× |
| transformer/clip-vit-b32 | Inductor / TileLang / Ascend | 159.274 | 1.39× | 69.349 | 1.53× |
| transformer/clip-vit-b32 | Inductor / TileLang / PTO | 147.026 | 1.51× | 69.715 | 1.52× |
| transformer/qwen3-0_6b-prefill | torch.compile / eager | 419.199 | 1.00× | 329.380 | 1.00× |
| transformer/qwen3-0_6b-prefill | Inductor / Triton-Ascend | 348.182 | 1.20× | 268.035 | 1.23× |
| transformer/qwen3-0_6b-prefill | Inductor / TileLang / Ascend | 273.550 | 1.53× | 234.710 | 1.40× |
| transformer/qwen3-0_6b-prefill | Inductor / TileLang / PTO | 267.692 | 1.57× | 236.810 | 1.39× |
| transformer/qwen3-0_6b-prefill-bf16 | torch.compile / eager | 384.928 | 1.00× | 180.997 | 1.00× |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / Triton-Ascend | error | — | — | — |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / TileLang / Ascend | 139.099 | 2.77× | 69.731 | 2.60× |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / TileLang / PTO | 152.940 | 2.52× | 73.737 | 2.45× |

## Errors

- transformer/qwen3-0_6b-prefill-bf16 / triton — AssertionError: Output leaf 0: Tensor-likes are not equal!

[Operator tables](op_table.md) · [Operator groups and pipeline timings](op_analysis.md)
