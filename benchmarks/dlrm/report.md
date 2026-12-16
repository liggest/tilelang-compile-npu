# NPU benchmark — dlrm

Device 5 · Ascend950PR_957b

torch 2.14.0+cpu · torch-npu 2.14.0 · triton-ascend 3.6.0.post2 · tilelang 0.1.16 · ptoas 0.76 · cann-9.2.0

Seed 42 · Warmup ≥ 200 ms · 30 end-to-end samples · 10 profiled forwards per case and backend.

Both metrics are in µs per model call. Speedup is eager time / backend time.

| Case | Backend | End-to-end median (µs) | E2E speedup | Kernel sum (µs) | Kernel speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| dlrm/dot-b256 | torch.compile / eager | 125.363 | 1.00× | 87.075 | 1.00× |
| dlrm/dot-b256 | Inductor / Triton-Ascend | 152.834 | 0.82× | 84.491 | 1.03× |
| dlrm/dot-b256 | Inductor / TileLang / Ascend | 191.803 | 0.65× | 49.538 | 1.76× |
| dlrm/dot-b256 | Inductor / TileLang / PTO | 130.315 | 0.96× | 49.765 | 1.75× |
| dlrm/cat-b256 | torch.compile / eager | 137.982 | 1.00× | 77.032 | 1.00× |
| dlrm/cat-b256 | Inductor / Triton-Ascend | 157.096 | 0.88× | 78.100 | 0.99× |
| dlrm/cat-b256 | Inductor / TileLang / Ascend | 149.289 | 0.92× | 43.351 | 1.78× |
| dlrm/cat-b256 | Inductor / TileLang / PTO | 115.072 | 1.20× | 43.095 | 1.79× |

[Operator groups and pipeline timings](op_analysis.md)
