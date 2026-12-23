# NPU benchmark — classification

Device 0 · Ascend950PR_957b

torch 2.14.0+cpu · torch-npu 2.14.0 · triton-ascend 3.6.0.post2 · tilelang 0.1.16 · ptoas 0.76 · cann-cann 0.2.1 · CANN 9.2.0

Seed 42 · Warmup ≥ 200 ms · 200 end-to-end samples · 20 profiled forwards per case and backend.

Speedup is eager time / backend time. End-to-end includes NPU synchronization.

| Case | Backend | End-to-end median (µs) | E2E speedup | Kernel sum (µs) | Kernel speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| classification/mlp-b256 | torch.compile / eager | 45.724 | 1.00× | 11.205 | 1.00× |
| classification/mlp-b256 | Inductor / Triton-Ascend | 58.233 | 0.79× | 10.707 | 1.05× |
| classification/mlp-b256 | Inductor / TileLang / Ascend | 35.789 | 1.28× | 7.317 | 1.53× |
| classification/mlp-b256 | Inductor / TileLang / PTO | 38.863 | 1.18× | 7.825 | 1.43× |
