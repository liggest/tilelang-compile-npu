# NPU benchmark — transformer · ACLGraph

Device 4 · Ascend950PR_957b · 2026-12-23

torch 2.14.0+cpu · torch-npu 2.14.0 · triton-ascend 3.6.0.post2 · tilelang 0.1.16 · ptoas 0.76 · cann-cann 0.2.1 · CANN 9.2.0

Seed 42 · Warmup ≥ 200 ms · 200 end-to-end samples · 20 profiled forwards per case and backend.

Speedup is eager time / backend time. End-to-end includes NPU synchronization.

Host measures time until the call returns. Replays per call are checked separately on two inputs.

Standalone `npugraph_ex` uses `sync=True` for native attention without dropout.

| Case | Backend | End-to-end median (µs) | E2E speedup | Kernel sum (µs) | Kernel speedup | Host median (µs) | Replays/call |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| transformer/clip-vit-b32 | torch.compile / eager | 163.721 | 1.00× | 105.818 | 1.00× | 88.859 | 0 |
| transformer/clip-vit-b32 | torch.compile / npugraph_ex | 246.365 | 0.66× | 99.232 | 1.07× | 83.330 | 1 |
| transformer/clip-vit-b32 | Inductor / Triton-Ascend + ACLGraph | error | — | — | — | — | — |
| transformer/clip-vit-b32 | Inductor / TileLang / Ascend + ACLGraph | 232.268 | 0.70× | 82.021 | 1.29× | 86.540 | 1 |
| transformer/clip-vit-b32 | Inductor / TileLang / PTO + ACLGraph | 242.924 | 0.67× | 81.989 | 1.29× | 100.861 | 1 |
| transformer/qwen3-0_6b-prefill | torch.compile / eager | 458.587 | 1.00× | 333.285 | 1.00× | 265.158 | 0 |
| transformer/qwen3-0_6b-prefill | torch.compile / npugraph_ex | 475.473 | 0.96× | 328.679 | 1.01× | 162.498 | 1 |
| transformer/qwen3-0_6b-prefill | Inductor / Triton-Ascend + ACLGraph | error | — | — | — | — | — |
| transformer/qwen3-0_6b-prefill | Inductor / TileLang / Ascend + ACLGraph | 371.116 | 1.24× | 264.199 | 1.26× | 114.477 | 1 |
| transformer/qwen3-0_6b-prefill | Inductor / TileLang / PTO + ACLGraph | 371.477 | 1.23× | 267.446 | 1.25× | 115.534 | 1 |
| transformer/qwen3-0_6b-prefill-bf16 | torch.compile / eager | 384.041 | 1.00× | 181.507 | 1.00× | 330.375 | 0 |
| transformer/qwen3-0_6b-prefill-bf16 | torch.compile / npugraph_ex | 322.298 | 1.19× | 168.946 | 1.07× | 162.499 | 1 |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / Triton-Ascend + ACLGraph | error | — | — | — | — | — |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / TileLang / Ascend + ACLGraph | 258.533 | 1.49× | 93.655 | 1.94× | 112.203 | 1 |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / TileLang / PTO + ACLGraph | 276.114 | 1.39× | 93.909 | 1.93× | 133.345 | 1 |

We repeated the Eager baseline on all three cases after another process appeared during startup. The table uses the repeat. Eager kernel sums changed by less than 1.1% across runs. The Qwen3 BF16 end-to-end median rose from 310.451 to 384.041 µs, so its end-to-end speedups are sensitive to the baseline.

## Errors

- Both FP32 Triton-Ascend cases failed ACLGraph capture with error `107025`. A side stream had not joined the capture stream.
- Triton-Ascend failed the Qwen3 BF16 exact-match check against eager. 33,576 of 131,072 elements differed (25.6%). The maximum absolute difference was 0.03125.

[Operator tables](op_table_npugraph.md) · [Operator groups and pipeline timings](op_analysis_npugraph.md)
