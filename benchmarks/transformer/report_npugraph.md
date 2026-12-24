# NPU benchmark — transformer · ACLGraph

Device 4 (visible as 0) · Ascend950PR_957b · `ec8b378` · 2026-12-24

torch 2.14.0+cpu · torch-npu 2.14.0 · triton-ascend 3.6.0.post2 · tilelang 0.1.16 · ptoas 0.76 · cann-cann 0.2.1 · CANN 9.2.0

Seed 42 · Warmup ≥ 200 ms · 200 end-to-end samples · 20 profiled forwards per case and backend.

Speedup is eager time / backend time. End-to-end includes NPU synchronization.

Host measures time until the call returns. Replays per call are checked separately on two inputs.

Standalone `npugraph_ex` uses `sync=True` for native attention without dropout.

| Case | Backend | End-to-end median (µs) | E2E speedup | Kernel sum (µs) | Kernel speedup | Host median (µs) | Replays/call |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| transformer/clip-vit-b32 | torch.compile / eager | 215.418 | 1.00× | 115.329 | 1.00× | 115.303 | 0 |
| transformer/clip-vit-b32 | torch.compile / npugraph_ex | 245.633 | 0.88× | 108.771 | 1.06× | 82.804 | 1 |
| transformer/clip-vit-b32 | Inductor / Triton-Ascend + ACLGraph | error | — | — | — | — | — |
| transformer/clip-vit-b32 | Inductor / TileLang / Ascend + ACLGraph | 281.281 | 0.77× | 89.192 | 1.29× | 135.017 | 1 |
| transformer/clip-vit-b32 | Inductor / TileLang / PTO + ACLGraph | 257.947 | 0.84× | 90.551 | 1.27× | 117.872 | 1 |
| transformer/qwen3-0_6b-prefill | torch.compile / eager | 474.697 | 1.00× | 349.761 | 1.00× | 233.586 | 0 |
| transformer/qwen3-0_6b-prefill | torch.compile / npugraph_ex | 496.990 | 0.96× | 363.939 | 0.96× | 162.980 | 1 |
| transformer/qwen3-0_6b-prefill | Inductor / Triton-Ascend + ACLGraph | error | — | — | — | — | — |
| transformer/qwen3-0_6b-prefill | Inductor / TileLang / Ascend + ACLGraph | 413.786 | 1.15× | 291.961 | 1.20× | 144.476 | 1 |
| transformer/qwen3-0_6b-prefill | Inductor / TileLang / PTO + ACLGraph | 382.439 | 1.24× | 294.518 | 1.19× | 109.339 | 1 |
| transformer/qwen3-0_6b-prefill-bf16 | torch.compile / eager | 341.077 | 1.00× | 200.382 | 1.00× | 271.222 | 0 |
| transformer/qwen3-0_6b-prefill-bf16 | torch.compile / npugraph_ex | 353.525 | 0.96× | 193.353 | 1.04× | 197.426 | 1 |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / Triton-Ascend + ACLGraph | error | — | — | — | — | — |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / TileLang / Ascend + ACLGraph | 265.187 | 1.29× | 109.064 | 1.84× | 120.446 | 1 |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / TileLang / PTO + ACLGraph | 291.142 | 1.17× | 113.066 | 1.77× | 150.907 | 1 |

We repeated affected cases after other processes appeared or the profiler returned invalid counters. Each timing row uses all 200 samples and 20 profiled forwards from a single run.

## Errors

- Both FP32 Triton-Ascend cases failed ACLGraph capture with error `107025`. A side stream had not joined the capture stream.
- Triton-Ascend failed the Qwen3 BF16 exact-match check against eager. 33,576 of 131,072 elements differed (25.6%). The maximum absolute difference was 0.03125.

[Operator tables](op_table_npugraph.md) · [Operator groups and pipeline timings](op_analysis_npugraph.md)
