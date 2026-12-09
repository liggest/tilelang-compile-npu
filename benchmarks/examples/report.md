# NPU benchmark — examples

Device 7 · Ascend950PR_957b

torch 2.14.0+cpu · torch-npu 2.14.0 · triton-ascend 3.6.0.post2 · tilelang 0.1.16 · ptoas 0.76 · cann-9.2.0

Seed 42 · Warmup ≥ 200 ms · 30 end-to-end samples · 10 profiled forwards per case and backend.

Both metrics are in µs per model call. Speedup is eager time / backend time.

| Case | Backend | End-to-end median (µs) | E2E speedup | Kernel sum (µs) | Kernel speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| examples/add | torch.compile / eager | 32.669 | 1.00× | 0.986 | 1.00× |
| examples/add | Inductor / Triton-Ascend | 25.894 | 1.26× | 0.996 | 0.99× |
| examples/add | Inductor / TileLang / Ascend | 23.911 | 1.37× | 0.998 | 0.99× |
| examples/add | Inductor / TileLang / PTO | 23.726 | 1.38× | 1.022 | 0.96× |
| examples/add-tail | torch.compile / eager | 30.320 | 1.00× | 1.072 | 1.00× |
| examples/add-tail | Inductor / Triton-Ascend | 28.572 | 1.06× | 1.054 | 1.02× |
| examples/add-tail | Inductor / TileLang / Ascend | 24.412 | 1.24× | 1.044 | 1.03× |
| examples/add-tail | Inductor / TileLang / PTO | 23.666 | 1.28× | 1.004 | 1.07× |
| examples/add-1m | torch.compile / eager | 28.974 | 1.00× | 4.408 | 1.00× |
| examples/add-1m | Inductor / Triton-Ascend | 31.201 | 0.93× | 4.817 | 0.92× |
| examples/add-1m | Inductor / TileLang / Ascend | 21.943 | 1.32× | 4.077 | 1.08× |
| examples/add-1m | Inductor / TileLang / PTO | 23.375 | 1.24× | 3.877 | 1.14× |
| examples/pointwise | torch.compile / eager | 49.725 | 1.00× | 6.661 | 1.00× |
| examples/pointwise | Inductor / Triton-Ascend | 26.340 | 1.89× | 1.283 | 5.19× |
| examples/pointwise | Inductor / TileLang / Ascend | 22.824 | 2.18× | 1.360 | 4.90× |
| examples/pointwise | Inductor / TileLang / PTO | 25.303 | 1.97× | 1.368 | 4.87× |
| examples/row-sum | torch.compile / eager | 32.824 | 1.00× | 1.831 | 1.00× |
| examples/row-sum | Inductor / Triton-Ascend | 25.794 | 1.27× | 2.012 | 0.91× |
| examples/row-sum | Inductor / TileLang / Ascend | 21.953 | 1.50× | 3.164 | 0.58× |
| examples/row-sum | Inductor / TileLang / PTO | 20.521 | 1.60× | 3.161 | 0.58× |
| examples/rmsnorm | torch.compile / eager | 75.057 | 1.00× | 13.450 | 1.00× |
| examples/rmsnorm | Inductor / Triton-Ascend | 25.859 | 2.90× | 1.288 | 10.44× |
| examples/rmsnorm | Inductor / TileLang / Ascend | 22.579 | 3.32× | 1.315 | 10.23× |
| examples/rmsnorm | Inductor / TileLang / PTO | 22.483 | 3.34× | 1.272 | 10.57× |
| examples/rmsnorm-many-rows | torch.compile / eager | 85.689 | 1.00× | 21.996 | 1.00× |
| examples/rmsnorm-many-rows | Inductor / Triton-Ascend | 38.232 | 2.24× | 2.560 | 8.59× |
| examples/rmsnorm-many-rows | Inductor / TileLang / Ascend | 33.460 | 2.56× | 16.060 | 1.37× |
| examples/rmsnorm-many-rows | Inductor / TileLang / PTO | 33.781 | 2.54× | 16.037 | 1.37× |
| examples/softmax | torch.compile / eager | 70.330 | 1.00× | 12.764 | 1.00× |
| examples/softmax | Inductor / Triton-Ascend | 49.053 | 1.43× | 1.323 | 9.65× |
| examples/softmax | Inductor / TileLang / Ascend | 22.804 | 3.08× | 1.215 | 10.51× |
| examples/softmax | Inductor / TileLang / PTO | 24.943 | 2.82× | 1.268 | 10.07× |
| examples/matmul | torch.compile / eager | 34.201 | 1.00× | 1.756 | 1.00× |
| examples/matmul | Inductor / Triton-Ascend | 28.563 | 1.20× | 1.798 | 0.98× |
| examples/matmul | Inductor / TileLang / Ascend | 21.232 | 1.61× | 0.811 | 2.17× |
| examples/matmul | Inductor / TileLang / PTO | 23.931 | 1.43× | 0.863 | 2.03× |
| examples/matmul-bias-relu | torch.compile / eager | 49.920 | 1.00× | 4.960 | 1.00× |
| examples/matmul-bias-relu | Inductor / Triton-Ascend | 46.329 | 1.08× | 3.220 | 1.54× |
| examples/matmul-bias-relu | Inductor / TileLang / Ascend | 22.980 | 2.17× | 1.496 | 3.31× |
| examples/matmul-bias-relu | Inductor / TileLang / PTO | 20.646 | 2.42× | 1.824 | 2.72× |
| examples/matmul-scaled | torch.compile / eager | 51.728 | 1.00× | 6.588 | 1.00× |
| examples/matmul-scaled | Inductor / Triton-Ascend | 36.560 | 1.41× | 4.946 | 1.33× |
| examples/matmul-scaled | Inductor / TileLang / Ascend | 24.326 | 2.13× | 3.322 | 1.98× |
| examples/matmul-scaled | Inductor / TileLang / PTO | 25.659 | 2.02× | 3.743 | 1.76× |
| examples/matmul-scaled-residual-relu | torch.compile / eager | 59.043 | 1.00× | 9.450 | 1.00× |
| examples/matmul-scaled-residual-relu | Inductor / Triton-Ascend | 40.987 | 1.44× | 5.289 | 1.79× |
| examples/matmul-scaled-residual-relu | Inductor / TileLang / Ascend | 24.892 | 2.37× | 2.119 | 4.46× |
| examples/matmul-scaled-residual-relu | Inductor / TileLang / PTO | 25.323 | 2.33× | 2.820 | 3.35× |
| examples/addmm | torch.compile / eager | 43.981 | 1.00× | 5.250 | 1.00× |
| examples/addmm | Inductor / Triton-Ascend | 46.395 | 0.95× | 5.116 | 1.03× |
| examples/addmm | Inductor / TileLang / Ascend | 26.800 | 1.64× | 1.708 | 3.07× |
| examples/addmm | Inductor / TileLang / PTO | 23.566 | 1.87× | 1.841 | 2.85× |
| examples/group-amax | torch.compile / eager | 59.614 | 1.00× | 6.037 | 1.00× |
| examples/group-amax | Inductor / Triton-Ascend | 32.323 | 1.84× | 2.187 | 2.76× |
| examples/group-amax | Inductor / TileLang / Ascend | 23.105 | 2.58× | 5.912 | 1.02× |
| examples/group-amax | Inductor / TileLang / PTO | 24.547 | 2.43× | 5.916 | 1.02× |
| examples/rms-scaled-linear | torch.compile / eager | 67.776 | 1.00× | 11.372 | 1.00× |
| examples/rms-scaled-linear | Inductor / Triton-Ascend | 48.753 | 1.39× | 6.009 | 1.89× |
| examples/rms-scaled-linear | Inductor / TileLang / Ascend | 51.707 | 1.31× | 7.520 | 1.51× |
| examples/rms-scaled-linear | Inductor / TileLang / PTO | 58.567 | 1.16× | 7.514 | 1.51× |
| examples/fp8-linear | torch.compile / eager | 68.077 | 1.00× | 13.934 | 1.00× |
| examples/fp8-linear | Inductor / Triton-Ascend | 49.404 | 1.38× | 4.563 | 3.05× |
| examples/fp8-linear | Inductor / TileLang / Ascend | 93.380 | 0.73× | 10.710 | 1.30× |
| examples/fp8-linear | Inductor / TileLang / PTO | 86.465 | 0.79× | 10.819 | 1.29× |
