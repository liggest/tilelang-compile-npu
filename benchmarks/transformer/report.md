# NPU benchmark — transformer

FP32 · Device 7 (visible as 0) · Ascend950PR_957b · `644e8cb` with short-M copy and UB budget fixes · 2026-12-25

BF16 · Device 7 (visible as 0) · Ascend950PR_957b · `644e8cb` with short-M copy, UB budget and BF16 projection scheduling fixes · 2026-12-25

torch 2.14.0+cpu · torch-npu 2.14.0 · triton-ascend 3.6.0.post2 · tilelang 0.1.16 · ptoas 0.76 · cann-cann 0.2.1 · CANN 9.2.0

Seed 42 · Warmup ≥ 200 ms · 200 end-to-end samples · 20 profiled forwards per case and backend.

Speedup is eager time / backend time. End-to-end includes NPU synchronization.

| Case | Backend | End-to-end median (µs) | E2E speedup | Kernel sum (µs) | Kernel speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| transformer/clip-vit-b32 | torch.compile / eager | 191.142 | 1.00× | 104.434 | 1.00× |
| transformer/clip-vit-b32 | Inductor / Triton-Ascend | 210.486 | 0.91× | 90.997 | 1.15× |
| transformer/clip-vit-b32 | Inductor / TileLang / Ascend | 153.956 | 1.24× | 69.232 | 1.51× |
| transformer/clip-vit-b32 | Inductor / TileLang / PTO | 144.512 | 1.32× | 71.052 | 1.47× |
| transformer/qwen3-0_6b-prefill | torch.compile / eager | 419.199 | 1.00× | 329.380 | 1.00× |
| transformer/qwen3-0_6b-prefill | Inductor / Triton-Ascend | 348.182 | 1.20× | 268.035 | 1.23× |
| transformer/qwen3-0_6b-prefill | Inductor / TileLang / Ascend | 273.550 | 1.53× | 234.710 | 1.40× |
| transformer/qwen3-0_6b-prefill | Inductor / TileLang / PTO | 267.692 | 1.57× | 236.810 | 1.39× |
| transformer/qwen3-0_6b-prefill-bf16 | torch.compile / eager | 384.928 | 1.00× | 180.997 | 1.00× |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / Triton-Ascend | error | — | — | — |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / TileLang / Ascend | 139.099 | 2.77× | 69.731 | 2.60× |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / TileLang / PTO | 152.940 | 2.52× | 73.737 | 2.45× |

We measured each backend in an idle window on the listed device. Host load on the shared server can affect end-to-end times. Triton-Ascend launcher extensions used `TLCN_TRITON_CXX=/usr/bin/g++-13`.

## Errors

- Triton-Ascend failed the Qwen3 BF16 exact-match check against eager. 33,576 of 131,072 elements differed (25.6%). The maximum absolute difference was 0.03125.

[Operator tables](op_table.md) · [Operator groups and pipeline timings](op_analysis.md)
