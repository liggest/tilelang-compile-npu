# NPU benchmark — classification

Device 0 · Ascend950PR_957b

torch 2.14.0+cpu · torch-npu 2.14.0 · triton-ascend 3.6.0.post2 · tilelang 0.1.16 · ptoas 0.76 · cann-cann 0.2.1 · CANN 9.2.0

Seed 42 · Warmup ≥ 200 ms · 200 end-to-end samples · 20 profiled forwards per case and backend.

Speedup is eager time / backend time. End-to-end includes NPU synchronization.

| Case | Backend | End-to-end median (µs) | E2E speedup | Kernel sum (µs) | Kernel speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| classification/mlp-b256 | torch.compile / eager | 44.096 | 1.00× | 11.158 | 1.00× |
| classification/mlp-b256 | Inductor / Triton-Ascend | 87.141 | 0.51× | 10.719 | 1.04× |
| classification/mlp-b256 | Inductor / TileLang / Ascend | 38.728 | 1.14× | 6.571 | 1.70× |
| classification/mlp-b256 | Inductor / TileLang / PTO | 36.665 | 1.20× | 7.259 | 1.54× |

[Operator tables](op_table.md) · [Operator groups and pipeline timings](op_analysis.md)
