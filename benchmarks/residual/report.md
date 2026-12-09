# NPU benchmark — residual

Device 3 · Ascend950PR_957b

torch 2.14.0+cpu · torch-npu 2.14.0 · triton-ascend 3.6.0.post2 · tilelang 0.1.16 · ptoas 0.76 · cann-9.2.0

Seed 42 · Warmup ≥ 200 ms · 30 end-to-end samples · 10 profiled forwards per case and backend.

Both metrics are in µs per model call. Speedup is eager time / backend time.

| Case | Backend | End-to-end median (µs) | E2E speedup | Kernel sum (µs) | Kernel speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| residual/residual_4096x1024 | torch.compile / eager | 70.741 | 1.00× | 49.270 | 1.00× |
| residual/residual_4096x1024 | Inductor / Triton-Ascend | 38.218 | 1.85× | 12.590 | 3.91× |
| residual/residual_4096x1024 | Inductor / TileLang / Ascend | 31.022 | 2.28× | 12.376 | 3.98× |
| residual/residual_4096x1024 | Inductor / TileLang / PTO | 32.489 | 2.18× | 12.280 | 4.01× |
