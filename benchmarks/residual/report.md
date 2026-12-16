# NPU benchmark — residual

Device 7 · Ascend950PR_957b

torch 2.14.0+cpu · torch-npu 2.14.0 · triton-ascend 3.6.0.post2 · tilelang 0.1.16 · ptoas 0.76 · cann-9.2.0

Seed 42 · Warmup ≥ 200 ms · 30 end-to-end samples · 10 profiled forwards per case and backend.

Both metrics are in µs per model call. Speedup is eager time / backend time.

| Case | Backend | End-to-end median (µs) | E2E speedup | Kernel sum (µs) | Kernel speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| residual/residual_4096x1024 | torch.compile / eager | 68.568 | 1.00× | 48.164 | 1.00× |
| residual/residual_4096x1024 | Inductor / Triton-Ascend | 37.361 | 1.84× | 15.747 | 3.06× |
| residual/residual_4096x1024 | Inductor / TileLang / Ascend | 31.242 | 2.19× | 12.333 | 3.91× |
| residual/residual_4096x1024 | Inductor / TileLang / PTO | 31.167 | 2.20× | 13.215 | 3.64× |

[Operator groups and pipeline timings](op_analysis.md)
