# NPU benchmark — dlrm

Device 6 (visible as 0) · Ascend950PR_957b

torch 2.14.0+cpu · torch-npu 2.14.0 · triton-ascend 3.6.0.post2 · tilelang 0.1.16 · ptoas 0.76 · cann-cann 0.2.1 · CANN 9.2.0

Seed 42 · Warmup ≥ 200 ms · 30 end-to-end samples · 10 profiled forwards per case and backend.

Speedup is eager time / backend time. End-to-end includes NPU synchronization.

| Case | Backend | End-to-end median (µs) | E2E speedup | Kernel sum (µs) | Kernel speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| dlrm/dot-b256 | torch.compile / eager | 143.215 | 1.00× | 86.600 | 1.00× |
| dlrm/dot-b256 | Inductor / Triton-Ascend | 170.460 | 0.84× | 83.959 | 1.03× |
| dlrm/dot-b256 | Inductor / TileLang / Ascend | 131.046 | 1.09× | 39.917 | 2.17× |
| dlrm/dot-b256 | Inductor / TileLang / PTO | 154.061 | 0.93× | 40.223 | 2.15× |
| dlrm/cat-b256 | torch.compile / eager | 135.899 | 1.00× | 76.857 | 1.00× |
| dlrm/cat-b256 | Inductor / Triton-Ascend | 180.060 | 0.75× | 79.071 | 0.97× |
| dlrm/cat-b256 | Inductor / TileLang / Ascend | 128.834 | 1.05× | 34.311 | 2.24× |
| dlrm/cat-b256 | Inductor / TileLang / PTO | 143.961 | 0.94× | 33.224 | 2.31× |

[Operator groups and pipeline timings](op_analysis.md)
