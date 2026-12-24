# NPU benchmark — dlrm

Device 0 · Ascend950PR_957b

torch 2.14.0+cpu · torch-npu 2.14.0 · triton-ascend 3.6.0.post2 · tilelang 0.1.16 · ptoas 0.76 · cann-cann 0.2.1 · CANN 9.2.0

Seed 42 · Warmup ≥ 200 ms · 30 end-to-end samples · 10 profiled forwards per case and backend.

Speedup is eager time / backend time. End-to-end includes NPU synchronization.

| Case | Backend | End-to-end median (µs) | E2E speedup | Kernel sum (µs) | Kernel speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| dlrm/dot-b256 | torch.compile / eager | 149.575 | 1.00× | 81.384 | 1.00× |
| dlrm/dot-b256 | Inductor / Triton-Ascend | 171.683 | 0.87× | 78.871 | 1.03× |
| dlrm/dot-b256 | Inductor / TileLang / Ascend | 113.856 | 1.31× | 22.848 | 3.56× |
| dlrm/dot-b256 | Inductor / TileLang / PTO | 118.928 | 1.26× | 22.919 | 3.55× |
| dlrm/cat-b256 | torch.compile / eager | 115.028 | 1.00× | 73.343 | 1.00× |
| dlrm/cat-b256 | Inductor / Triton-Ascend | 227.762 | 0.51× | 74.155 | 0.99× |
| dlrm/cat-b256 | Inductor / TileLang / Ascend | 100.375 | 1.15× | 17.173 | 4.27× |
| dlrm/cat-b256 | Inductor / TileLang / PTO | 180.245 | 0.64× | 17.325 | 4.23× |

[Operator tables](op_table.md) · [Operator groups and pipeline timings](op_analysis.md)
