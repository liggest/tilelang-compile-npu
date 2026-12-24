# NPU benchmark — transformer

Device 7 (visible as 0) · Ascend950PR_957b · `aa9117f` · 2026-12-24

torch 2.14.0+cpu · torch-npu 2.14.0 · triton-ascend 3.6.0.post2 · tilelang 0.1.16 · ptoas 0.76 · cann-cann 0.2.1 · CANN 9.2.0

Seed 42 · Warmup ≥ 200 ms · 200 end-to-end samples · 20 profiled forwards per case and backend.

Speedup is eager time / backend time. End-to-end includes NPU synchronization.

| Case | Backend | End-to-end median (µs) | E2E speedup | Kernel sum (µs) | Kernel speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| transformer/clip-vit-b32 | torch.compile / eager | 210.601 | 1.00× | 105.025 | 1.00× |
| transformer/clip-vit-b32 | Inductor / Triton-Ascend | 231.683 | 0.91× | 89.955 | 1.17× |
| transformer/clip-vit-b32 | Inductor / TileLang / Ascend | 133.831 | 1.57× | 73.754 | 1.42× |
| transformer/clip-vit-b32 | Inductor / TileLang / PTO | 133.731 | 1.57× | 73.141 | 1.44× |
| transformer/qwen3-0_6b-prefill | torch.compile / eager | 421.653 | 1.00× | 332.674 | 1.00× |
| transformer/qwen3-0_6b-prefill | Inductor / Triton-Ascend | 333.455 | 1.26× | 271.703 | 1.22× |
| transformer/qwen3-0_6b-prefill | Inductor / TileLang / Ascend | 278.102 | 1.52× | 246.894 | 1.35× |
| transformer/qwen3-0_6b-prefill | Inductor / TileLang / PTO | 288.863 | 1.46× | 248.891 | 1.34× |
| transformer/qwen3-0_6b-prefill-bf16 | torch.compile / eager | 422.970 | 1.00× | 179.212 | 1.00× |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / Triton-Ascend | error | — | — | — |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / TileLang / Ascend | 157.496 | 2.69× | 77.863 | 2.30× |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / TileLang / PTO | 175.779 | 2.41× | 79.753 | 2.25× |

We collected each row in an idle window on the same device and repeated cases affected by contention or device startup failures. Host load on the shared server can affect the end-to-end times. Triton-Ascend launcher extensions used `TLCN_TRITON_CXX=/usr/bin/g++-13`.

## Errors

- Triton-Ascend failed the Qwen3 BF16 exact-match check against eager. 33,576 of 131,072 elements differed (25.6%). The maximum absolute difference was 0.03125.

[Operator tables](op_table.md) · [Operator groups and pipeline timings](op_analysis.md)
