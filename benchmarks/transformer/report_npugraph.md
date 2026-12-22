# NPU benchmark — transformer · ACLGraph

Device 6 · Ascend950PR_957b · 2026-12-22 · Shared NPU

torch 2.14.0+cpu · torch-npu 2.14.0 · triton-ascend 3.6.0.post2 · tilelang 0.1.16 · ptoas 0.76 · cann-cann 0.2.1 · CANN 9.2.0

Seed 42 · Warmup ≥ 200 ms · 200 end-to-end samples · 20 profiled forwards per case and backend.

Speedup is eager time / backend time. End-to-end includes NPU synchronization. We repeated full measurements when end-to-end p90 or the maximum per-forward kernel sum exceeded 1.5× the corresponding median.

Host measures time until the call returns. Replays per call are checked separately on two inputs.

Standalone `npugraph_ex` uses `sync=True` for native attention without dropout.

| Case | Backend | End-to-end median (µs) | E2E speedup | Kernel sum (µs) | Kernel speedup | Host median (µs) | Replays/call |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| transformer/clip-vit-b32 | torch.compile / eager | 214.627 | 1.00× | 115.274 | 1.00× | 111.903 | 0 |
| transformer/clip-vit-b32 | torch.compile / npugraph_ex | 264.658 | 0.81× | 108.814 | 1.06× | 107.186 | 1 |
| transformer/clip-vit-b32 | Inductor / Triton-Ascend + ACLGraph | error | — | — | — | — | — |
| transformer/clip-vit-b32 | Inductor / TileLang / Ascend + ACLGraph | 255.308 | 0.84× | 92.713 | 1.24× | 110.286 | 1 |
| transformer/clip-vit-b32 | Inductor / TileLang / PTO + ACLGraph | 309.389 | 0.69× | 95.369 | 1.21× | 119.985 | 1 |
| transformer/qwen3-0_6b-prefill | torch.compile / eager | 427.791 | 1.00× | 345.655 | 1.00× | 220.916 | 0 |
| transformer/qwen3-0_6b-prefill | torch.compile / npugraph_ex | 484.532 | 0.88× | 344.696 | 1.00× | 174.026 | 1 |
| transformer/qwen3-0_6b-prefill | Inductor / Triton-Ascend + ACLGraph | error | — | — | — | — | — |
| transformer/qwen3-0_6b-prefill | Inductor / TileLang / Ascend + ACLGraph | 405.293 | 1.06× | 276.842 | 1.25× | 146.644 | 1 |
| transformer/qwen3-0_6b-prefill | Inductor / TileLang / PTO + ACLGraph | 408.057 | 1.05× | 284.964 | 1.21× | 145.348 | 1 |
| transformer/qwen3-0_6b-prefill-bf16 | torch.compile / eager | 321.728 | 1.00× | 194.879 | 1.00× | 259.475 | 0 |
| transformer/qwen3-0_6b-prefill-bf16 | torch.compile / npugraph_ex | 327.346 | 0.98× | 191.475 | 1.02× | 162.564 | 1 |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / Triton-Ascend + ACLGraph | error | — | — | — | — | — |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / TileLang / Ascend + ACLGraph | 301.988 | 1.07× | 115.507 | 1.69× | 146.670 | 1 |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / TileLang / PTO + ACLGraph | 310.526 | 1.04× | 105.911 | 1.84× | 157.200 | 1 |

PTO varied across two full runs and one PTO-only repeat. End-to-end medians ranged from 249.3–309.4 µs for CLIP, 404.0–432.1 µs for Qwen3 FP32 and 259.9–310.5 µs for Qwen3 BF16. The table uses the second full run.

## Errors

- Both FP32 Triton-Ascend cases failed ACLGraph capture with error `107025`. A side stream had not joined the capture stream.
- Triton-Ascend failed the Qwen3 BF16 exact-match check against eager. 33,576 of 131,072 elements differed (25.6%). The maximum absolute difference was 0.03125.

[Operator groups and pipeline timings](op_analysis_npugraph.md)
