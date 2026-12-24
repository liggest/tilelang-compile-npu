# NPU benchmark — transformer

Device 7 (visible as 0) · Ascend950PR_957b · `ec8b378`

torch 2.14.0+cpu · torch-npu 2.14.0 · triton-ascend 3.6.0.post2 · tilelang 0.1.16 · ptoas 0.76 · cann-cann 0.2.1 · CANN 9.2.0

Seed 42 · Warmup ≥ 200 ms · 200 end-to-end samples · 20 profiled forwards per case and backend.

Speedup is eager time / backend time. End-to-end includes NPU synchronization.

| Case | Backend | End-to-end median (µs) | E2E speedup | Kernel sum (µs) | Kernel speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| transformer/clip-vit-b32 | torch.compile / eager | 201.662 | 1.00× | 114.973 | 1.00× |
| transformer/clip-vit-b32 | Inductor / Triton-Ascend | 171.822 | 1.17× | 99.956 | 1.15× |
| transformer/clip-vit-b32 | Inductor / TileLang / Ascend | 131.347 | 1.54× | 77.861 | 1.48× |
| transformer/clip-vit-b32 | Inductor / TileLang / PTO | 141.172 | 1.43× | 77.720 | 1.48× |
| transformer/qwen3-0_6b-prefill | torch.compile / eager | 455.739 | 1.00× | 352.596 | 1.00× |
| transformer/qwen3-0_6b-prefill | Inductor / Triton-Ascend | 363.620 | 1.25× | 282.733 | 1.25× |
| transformer/qwen3-0_6b-prefill | Inductor / TileLang / Ascend | 299.890 | 1.52× | 264.965 | 1.33× |
| transformer/qwen3-0_6b-prefill | Inductor / TileLang / PTO | 308.137 | 1.48× | 256.769 | 1.37× |
| transformer/qwen3-0_6b-prefill-bf16 | torch.compile / eager | 267.351 | 1.00× | 201.745 | 1.00× |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / Triton-Ascend | error | — | — | — |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / TileLang / Ascend | 225.898 | 1.18× | 91.078 | 2.22× |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / TileLang / PTO | 193.911 | 1.38× | 95.174 | 2.12× |

## Errors

- transformer/qwen3-0_6b-prefill-bf16 / triton — Output differs from eager at 33,576 of 131,072 elements. Maximum absolute difference is 0.03125.

[Operator tables](op_table.md) · [Operator groups and pipeline timings](op_analysis.md)
