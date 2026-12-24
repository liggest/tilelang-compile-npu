# NPU benchmark — transformer · ACLGraph

Device 0 · Ascend950PR_957b · `aa9117f` · 2026-12-24

torch 2.14.0+cpu · torch-npu 2.14.0 · triton-ascend 3.6.0.post2 · tilelang 0.1.16 · ptoas 0.76 · cann-cann 0.2.1 · CANN 9.2.0

Seed 42 · Warmup ≥ 200 ms · 200 end-to-end samples · 20 profiled forwards per case and backend.

Speedup is eager time / backend time. End-to-end includes NPU synchronization.

Host measures time until the call returns. Replays per call are checked separately on two inputs.

Standalone `npugraph_ex` uses `sync=True` for native attention without dropout.

| Case | Backend | End-to-end median (µs) | E2E speedup | Kernel sum (µs) | Kernel speedup | Host median (µs) | Replays/call |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| transformer/clip-vit-b32 | torch.compile / eager | 223.640 | 1.00× | 105.971 | 1.00× | 155.088 | 0 |
| transformer/clip-vit-b32 | torch.compile / npugraph_ex | 249.294 | 0.90× | 99.759 | 1.06× | 90.486 | 1 |
| transformer/clip-vit-b32 | Inductor / Triton-Ascend + ACLGraph | error | — | — | — | — | — |
| transformer/clip-vit-b32 | Inductor / TileLang / Ascend + ACLGraph | 245.012 | 0.91× | 76.622 | 1.38× | 101.207 | 1 |
| transformer/clip-vit-b32 | Inductor / TileLang / PTO + ACLGraph | 246.595 | 0.91× | 76.523 | 1.38× | 104.291 | 1 |
| transformer/qwen3-0_6b-prefill | torch.compile / eager | 452.443 | 1.00× | 333.146 | 1.00× | 258.277 | 0 |
| transformer/qwen3-0_6b-prefill | torch.compile / npugraph_ex | 484.788 | 0.93× | 330.914 | 1.01× | 175.028 | 1 |
| transformer/qwen3-0_6b-prefill | Inductor / Triton-Ascend + ACLGraph | error | — | — | — | — | — |
| transformer/qwen3-0_6b-prefill | Inductor / TileLang / Ascend + ACLGraph | 385.674 | 1.17× | 260.339 | 1.28× | 129.594 | 1 |
| transformer/qwen3-0_6b-prefill | Inductor / TileLang / PTO + ACLGraph | 402.063 | 1.13× | 256.665 | 1.30× | 153.215 | 1 |
| transformer/qwen3-0_6b-prefill-bf16 | torch.compile / eager | 369.895 | 1.00× | 181.293 | 1.00× | 316.606 | 0 |
| transformer/qwen3-0_6b-prefill-bf16 | torch.compile / npugraph_ex | 321.512 | 1.15× | 170.244 | 1.06× | 162.594 | 1 |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / Triton-Ascend + ACLGraph | error | — | — | — | — | — |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / TileLang / Ascend + ACLGraph | 263.331 | 1.40× | 88.687 | 2.04× | 116.279 | 1 |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / TileLang / PTO + ACLGraph | 269.765 | 1.37× | 92.333 | 1.96× | 124.822 | 1 |

We collected each row in an idle window on the same device and repeated cases affected by contention or device startup failures. Host load on the shared server can affect the end-to-end times. Triton-Ascend launcher extensions used `TLCN_TRITON_CXX=/usr/bin/g++-13`.

## Errors

- Both FP32 Triton-Ascend cases failed ACLGraph capture with error `107025`. A side stream had not joined the capture stream.
- Triton-Ascend failed the Qwen3 BF16 exact-match check against eager. 33,576 of 131,072 elements differed (25.6%). The maximum absolute difference was 0.03125.

[Operator tables](op_table_npugraph.md) · [Operator groups and pipeline timings](op_analysis_npugraph.md)
