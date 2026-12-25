# NPU benchmark — transformer · ACLGraph

FP32 · Device 6 (visible as 0) · Ascend950PR_957b · `644e8cb` with short-M copy and UB budget fixes · 2026-12-25

BF16 · Device 0 · Ascend950PR_957b · `644e8cb` with short-M copy, UB budget and BF16 projection scheduling fixes · 2026-12-25

torch 2.14.0+cpu · torch-npu 2.14.0 · triton-ascend 3.6.0.post2 · tilelang 0.1.16 · ptoas 0.76 · cann-cann 0.2.1 · CANN 9.2.0

Seed 42 · Warmup ≥ 200 ms · 200 end-to-end samples · 20 profiled forwards per case and backend.

Speedup is eager time / backend time. End-to-end includes NPU synchronization.

Host measures time until the call returns. Replays per call are checked separately on two inputs.

Standalone `npugraph_ex` uses `sync=True` for native attention without dropout.

| Case | Backend | End-to-end median (µs) | E2E speedup | Kernel sum (µs) | Kernel speedup | Host median (µs) | Replays/call |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| transformer/clip-vit-b32 | torch.compile / eager | 192.935 | 1.00× | 105.793 | 1.00× | 120.100 | 0 |
| transformer/clip-vit-b32 | torch.compile / npugraph_ex | 254.897 | 0.76× | 99.291 | 1.07× | 91.627 | 1 |
| transformer/clip-vit-b32 | Inductor / Triton-Ascend + ACLGraph | error | — | — | — | — | — |
| transformer/clip-vit-b32 | Inductor / TileLang / Ascend + ACLGraph | 221.953 | 0.87× | 71.289 | 1.48× | 81.733 | 1 |
| transformer/clip-vit-b32 | Inductor / TileLang / PTO + ACLGraph | 217.677 | 0.89× | 73.251 | 1.44× | 77.802 | 1 |
| transformer/qwen3-0_6b-prefill | torch.compile / eager | 486.295 | 1.00× | 327.617 | 1.00× | 249.815 | 0 |
| transformer/qwen3-0_6b-prefill | torch.compile / npugraph_ex | 444.738 | 1.09× | 322.968 | 1.01× | 140.185 | 1 |
| transformer/qwen3-0_6b-prefill | Inductor / Triton-Ascend + ACLGraph | error | — | — | — | — | — |
| transformer/qwen3-0_6b-prefill | Inductor / TileLang / Ascend + ACLGraph | 383.591 | 1.27× | 251.542 | 1.30× | 140.771 | 1 |
| transformer/qwen3-0_6b-prefill | Inductor / TileLang / PTO + ACLGraph | 376.120 | 1.29× | 244.986 | 1.34× | 139.359 | 1 |
| transformer/qwen3-0_6b-prefill-bf16 | torch.compile / eager | 269.314 | 1.00× | 181.585 | 1.00× | 210.260 | 0 |
| transformer/qwen3-0_6b-prefill-bf16 | torch.compile / npugraph_ex | 325.769 | 0.83× | 168.173 | 1.08× | 163.866 | 1 |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / Triton-Ascend + ACLGraph | error | — | — | — | — | — |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / TileLang / Ascend + ACLGraph | 255.779 | 1.05× | 80.386 | 2.26× | 112.224 | 1 |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / TileLang / PTO + ACLGraph | 275.328 | 0.98× | 83.533 | 2.17× | 131.648 | 1 |

We measured each backend in an idle window on the listed device. Host load on the shared server can affect end-to-end times. Triton-Ascend launcher extensions used `TLCN_TRITON_CXX=/usr/bin/g++-13`.

## Errors

- Both FP32 Triton-Ascend cases failed ACLGraph capture with error `107025`. A side stream had not joined the capture stream.
- Triton-Ascend failed the Qwen3 BF16 exact-match check against eager. 33,576 of 131,072 elements differed (25.6%). The maximum absolute difference was 0.03125.

[Operator tables](op_table_npugraph.md) · [Operator groups and pipeline timings](op_analysis_npugraph.md)
