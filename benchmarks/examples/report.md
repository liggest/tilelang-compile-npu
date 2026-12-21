# NPU benchmark — examples

Device 4 · Ascend950PR_957b

torch 2.14.0+cpu · torch-npu 2.14.0 · triton-ascend 3.6.0.post2 · tilelang 0.1.16 · ptoas 0.76 · cann-cann 0.2.1 · CANN 9.2.0

Seed 42 · Warmup ≥ 200 ms · 30 end-to-end samples · 10 profiled forwards per case and backend.

Both metrics are in µs per model call. Speedup is eager time / backend time.

| Case | Backend | End-to-end median (µs) | E2E speedup | Kernel sum (µs) | Kernel speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| examples/add | torch.compile / eager | 43.690 | 1.00× | 1.016 | 1.00× |
| examples/add | Inductor / Triton-Ascend | 34.972 | 1.25× | 1.246 | 0.82× |
| examples/add | Inductor / TileLang / Ascend | 25.062 | 1.74× | 1.000 | 1.02× |
| examples/add | Inductor / TileLang / PTO | 20.080 | 2.18× | 0.984 | 1.03× |
| examples/add-tail | torch.compile / eager | 34.076 | 1.00× | 1.049 | 1.00× |
| examples/add-tail | Inductor / Triton-Ascend | 38.879 | 0.88× | 1.466 | 0.72× |
| examples/add-tail | Inductor / TileLang / Ascend | 23.445 | 1.45× | 1.051 | 1.00× |
| examples/add-tail | Inductor / TileLang / PTO | 24.397 | 1.40× | 1.031 | 1.02× |
| examples/add-1m | torch.compile / eager | 32.534 | 1.00× | 4.313 | 1.00× |
| examples/add-1m | Inductor / Triton-Ascend | 33.726 | 0.96× | 5.057 | 0.85× |
| examples/add-1m | Inductor / TileLang / Ascend | 24.492 | 1.33× | 4.125 | 1.05× |
| examples/add-1m | Inductor / TileLang / PTO | 23.635 | 1.38× | 4.195 | 1.03× |
| examples/pointwise | torch.compile / eager | 54.126 | 1.00× | 7.536 | 1.00× |
| examples/pointwise | Inductor / Triton-Ascend | 39.885 | 1.36× | 1.675 | 4.50× |
| examples/pointwise | Inductor / TileLang / Ascend | 24.937 | 2.17× | 1.408 | 5.35× |
| examples/pointwise | Inductor / TileLang / PTO | 23.500 | 2.30× | 1.261 | 5.97× |
| examples/silu | torch.compile / eager | 27.421 | 1.00× | 1.097 | 1.00× |
| examples/silu | Inductor / Triton-Ascend | 35.493 | 0.77× | 1.498 | 0.73× |
| examples/silu | Inductor / TileLang / Ascend | 25.403 | 1.08× | 1.677 | 0.65× |
| examples/silu | Inductor / TileLang / PTO | 20.395 | 1.34× | 1.645 | 0.67× |
| examples/quick-gelu | torch.compile / eager | 49.840 | 1.00× | 6.773 | 1.00× |
| examples/quick-gelu | Inductor / Triton-Ascend | 46.585 | 1.07× | 2.397 | 2.83× |
| examples/quick-gelu | Inductor / TileLang / Ascend | 23.976 | 2.08× | 2.377 | 2.85× |
| examples/quick-gelu | Inductor / TileLang / PTO | 22.073 | 2.26× | 2.432 | 2.78× |
| examples/masked-sqrt | torch.compile / eager | 64.993 | 1.00× | 8.462 | 1.00× |
| examples/masked-sqrt | Inductor / Triton-Ascend | 48.453 | 1.34× | 2.108 | 4.01× |
| examples/masked-sqrt | Inductor / TileLang / Ascend | 21.222 | 3.06× | 1.094 | 7.74× |
| examples/masked-sqrt | Inductor / TileLang / PTO | 22.614 | 2.87× | 1.075 | 7.87× |
| examples/flatten | torch.compile / eager | 38.843 | 1.00× | 5.311 | 1.00× |
| examples/flatten | Inductor / Triton-Ascend | 45.678 | 0.85× | 4.709 | 1.13× |
| examples/flatten | Inductor / TileLang / Ascend | 28.157 | 1.38× | 8.017 | 0.66× |
| examples/flatten | Inductor / TileLang / PTO | 28.402 | 1.37× | 7.052 | 0.75× |
| examples/flatten-only | torch.compile / eager | 32.934 | 1.00× | 5.379 | 1.00× |
| examples/flatten-only | Inductor / Triton-Ascend | 35.504 | 0.93× | 2.891 | 1.86× |
| examples/flatten-only | Inductor / TileLang / Ascend | 26.404 | 1.25× | 9.293 | 0.58× |
| examples/flatten-only | Inductor / TileLang / PTO | 24.977 | 1.32× | 5.883 | 0.91× |
| examples/row-amin | torch.compile / eager | 33.660 | 1.00× | 2.047 | 1.00× |
| examples/row-amin | Inductor / Triton-Ascend | 36.745 | 0.92× | 1.916 | 1.07× |
| examples/row-amin | Inductor / TileLang / Ascend | 22.609 | 1.49× | 3.130 | 0.65× |
| examples/row-amin | Inductor / TileLang / PTO | 20.686 | 1.63× | 3.154 | 0.65× |
| examples/row-sum | torch.compile / eager | 29.614 | 1.00× | 2.303 | 1.00× |
| examples/row-sum | Inductor / Triton-Ascend | 35.629 | 0.83× | 2.311 | 1.00× |
| examples/row-sum | Inductor / TileLang / Ascend | 22.759 | 1.30× | 3.148 | 0.73× |
| examples/row-sum | Inductor / TileLang / PTO | 23.175 | 1.28× | 3.158 | 0.73× |
| examples/layer-norm | torch.compile / eager | 32.479 | 1.00× | 5.283 | 1.00× |
| examples/layer-norm | Inductor / Triton-Ascend | 40.160 | 0.81× | 1.839 | 2.87× |
| examples/layer-norm | Inductor / TileLang / Ascend | 23.370 | 1.39× | 2.207 | 2.39× |
| examples/layer-norm | Inductor / TileLang / PTO | 21.222 | 1.53× | 2.363 | 2.24× |
| examples/rmsnorm | torch.compile / eager | 70.901 | 1.00× | 14.945 | 1.00× |
| examples/rmsnorm | Inductor / Triton-Ascend | 34.633 | 2.05× | 1.571 | 9.52× |
| examples/rmsnorm | Inductor / TileLang / Ascend | 24.642 | 2.88× | 1.204 | 12.41× |
| examples/rmsnorm | Inductor / TileLang / PTO | 22.198 | 3.19× | 1.258 | 11.88× |
| examples/rmsnorm-many-rows | torch.compile / eager | 75.188 | 1.00× | 23.221 | 1.00× |
| examples/rmsnorm-many-rows | Inductor / Triton-Ascend | 40.802 | 1.84× | 2.760 | 8.41× |
| examples/rmsnorm-many-rows | Inductor / TileLang / Ascend | 23.886 | 3.15× | 6.534 | 3.55× |
| examples/rmsnorm-many-rows | Inductor / TileLang / PTO | 22.474 | 3.35× | 6.498 | 3.57× |
| examples/softmax | torch.compile / eager | 58.097 | 1.00× | 14.530 | 1.00× |
| examples/softmax | Inductor / Triton-Ascend | 41.102 | 1.41× | 1.571 | 9.25× |
| examples/softmax | Inductor / TileLang / Ascend | 22.194 | 2.62× | 1.249 | 11.63× |
| examples/softmax | Inductor / TileLang / PTO | 23.285 | 2.50× | 1.222 | 11.89× |
| examples/softmax-stats | torch.compile / eager | 62.113 | 1.00× | 24.750 | 1.00× |
| examples/softmax-stats | Inductor / Triton-Ascend | 45.143 | 1.38× | 9.085 | 2.72× |
| examples/softmax-stats | Inductor / TileLang / Ascend | 37.731 | 1.65× | 17.400 | 1.42× |
| examples/softmax-stats | Inductor / TileLang / PTO | 39.444 | 1.57× | 17.376 | 1.42× |
| examples/log-softmax | torch.compile / eager | 31.512 | 1.00× | 1.938 | 1.00× |
| examples/log-softmax | Inductor / Triton-Ascend | 53.370 | 0.59× | 1.534 | 1.26× |
| examples/log-softmax | Inductor / TileLang / Ascend | 24.667 | 1.28× | 1.230 | 1.58× |
| examples/log-softmax | Inductor / TileLang / PTO | 22.068 | 1.43× | 1.216 | 1.59× |
| examples/transpose | torch.compile / eager | 36.245 | 1.00× | 4.476 | 1.00× |
| examples/transpose | Inductor / Triton-Ascend | 36.049 | 1.01× | 1.514 | 2.96× |
| examples/transpose | Inductor / TileLang / Ascend | 32.254 | 1.12× | 2.297 | 1.95× |
| examples/transpose | Inductor / TileLang / PTO | 22.949 | 1.58× | 2.233 | 2.00× |
| examples/merge-heads | torch.compile / eager | 36.605 | 1.00× | 4.884 | 1.00× |
| examples/merge-heads | Inductor / Triton-Ascend | 25.313 | 1.45× | 2.120 | 2.30× |
| examples/merge-heads | Inductor / TileLang / Ascend | 23.365 | 1.57× | 2.812 | 1.74× |
| examples/merge-heads | Inductor / TileLang / PTO | 21.297 | 1.72× | 2.678 | 1.82× |
| examples/horizontal-affine | torch.compile / eager | 53.230 | 1.00× | 11.392 | 1.00× |
| examples/horizontal-affine | Inductor / Triton-Ascend | 38.602 | 1.38× | 2.888 | 3.94× |
| examples/horizontal-affine | Inductor / TileLang / Ascend | 29.179 | 1.82× | 3.637 | 3.13× |
| examples/horizontal-affine | Inductor / TileLang / PTO | 25.308 | 2.10× | 3.770 | 3.02× |
| examples/horizontal-row-stats | torch.compile / eager | 62.213 | 1.00× | 16.461 | 1.00× |
| examples/horizontal-row-stats | Inductor / Triton-Ascend | 39.764 | 1.56× | 1.919 | 8.58× |
| examples/horizontal-row-stats | Inductor / TileLang / Ascend | 30.276 | 2.05× | 9.518 | 1.73× |
| examples/horizontal-row-stats | Inductor / TileLang / PTO | 27.792 | 2.24× | 9.485 | 1.74× |
| examples/horizontal-weighted-stats | torch.compile / eager | 47.982 | 1.00× | 12.647 | 1.00× |
| examples/horizontal-weighted-stats | Inductor / Triton-Ascend | 46.605 | 1.03× | 2.314 | 5.47× |
| examples/horizontal-weighted-stats | Inductor / TileLang / Ascend | 33.300 | 1.44× | 13.948 | 0.91× |
| examples/horizontal-weighted-stats | Inductor / TileLang / PTO | 31.852 | 1.51× | 14.145 | 0.89× |
| examples/embedding-bag-sum-fp32 | torch.compile / eager | 35.052 | 1.00× | 3.361 | 1.00× |
| examples/embedding-bag-sum-fp32 | Inductor / Triton-Ascend | 36.860 | 0.95× | 3.356 | 1.00× |
| examples/embedding-bag-sum-fp32 | Inductor / TileLang / Ascend | 22.934 | 1.53× | 2.291 | 1.47× |
| examples/embedding-bag-sum-fp32 | Inductor / TileLang / PTO | 23.660 | 1.48× | 2.349 | 1.43× |
| examples/embedding-bag-sum-fp16 | torch.compile / eager | 27.987 | 1.00× | 3.246 | 1.00× |
| examples/embedding-bag-sum-fp16 | Inductor / Triton-Ascend | 37.977 | 0.74× | 3.192 | 1.02× |
| examples/embedding-bag-sum-fp16 | Inductor / TileLang / Ascend | 24.922 | 1.12× | 2.353 | 1.38× |
| examples/embedding-bag-sum-fp16 | Inductor / TileLang / PTO | 21.287 | 1.31× | 2.335 | 1.39× |
| examples/embedding-bag-sum-bf16 | torch.compile / eager | 29.755 | 1.00× | 3.380 | 1.00× |
| examples/embedding-bag-sum-bf16 | Inductor / Triton-Ascend | 33.986 | 0.88× | 3.467 | 0.98× |
| examples/embedding-bag-sum-bf16 | Inductor / TileLang / Ascend | 24.592 | 1.21× | 2.558 | 1.32× |
| examples/embedding-bag-sum-bf16 | Inductor / TileLang / PTO | 22.534 | 1.32× | 2.568 | 1.32× |
| examples/embedding-bag-mean-fp32 | torch.compile / eager | 34.957 | 1.00× | 3.280 | 1.00× |
| examples/embedding-bag-mean-fp32 | Inductor / Triton-Ascend | 38.322 | 0.91× | 3.327 | 0.99× |
| examples/embedding-bag-mean-fp32 | Inductor / TileLang / Ascend | 23.780 | 1.47× | 2.388 | 1.37× |
| examples/embedding-bag-mean-fp32 | Inductor / TileLang / PTO | 24.382 | 1.43× | 2.388 | 1.37× |
| examples/embedding-bag-mean-fp16 | torch.compile / eager | 31.497 | 1.00× | 3.296 | 1.00× |
| examples/embedding-bag-mean-fp16 | Inductor / Triton-Ascend | 37.230 | 0.85× | 3.351 | 0.98× |
| examples/embedding-bag-mean-fp16 | Inductor / TileLang / Ascend | 25.828 | 1.22× | 2.437 | 1.35× |
| examples/embedding-bag-mean-fp16 | Inductor / TileLang / PTO | 22.078 | 1.43× | 2.249 | 1.47× |
| examples/embedding-bag-mean-bf16 | torch.compile / eager | 33.380 | 1.00× | 3.554 | 1.00× |
| examples/embedding-bag-mean-bf16 | Inductor / Triton-Ascend | 37.746 | 0.88× | 3.619 | 0.98× |
| examples/embedding-bag-mean-bf16 | Inductor / TileLang / Ascend | 24.206 | 1.38× | 2.509 | 1.42× |
| examples/embedding-bag-mean-bf16 | Inductor / TileLang / PTO | 32.659 | 1.02× | 2.511 | 1.42× |
| examples/matmul | torch.compile / eager | 39.394 | 1.00× | 2.100 | 1.00× |
| examples/matmul | Inductor / Triton-Ascend | 36.730 | 1.07× | 2.029 | 1.04× |
| examples/matmul | Inductor / TileLang / Ascend | 24.282 | 1.62× | 0.846 | 2.48× |
| examples/matmul | Inductor / TileLang / PTO | 28.052 | 1.40× | 0.854 | 2.46× |
| examples/matmul-k257 | torch.compile / eager | 35.358 | 1.00× | 2.180 | 1.00× |
| examples/matmul-k257 | Inductor / Triton-Ascend | 38.453 | 0.92× | 2.249 | 0.97× |
| examples/matmul-k257 | Inductor / TileLang / Ascend | 24.667 | 1.43× | 1.151 | 1.89× |
| examples/matmul-k257 | Inductor / TileLang / PTO | 21.592 | 1.64× | 1.190 | 1.83× |
| examples/bmm | torch.compile / eager | 33.565 | 1.00× | 2.454 | 1.00× |
| examples/bmm | Inductor / Triton-Ascend | 34.612 | 0.97× | 2.528 | 0.97× |
| examples/bmm | Inductor / TileLang / Ascend | 22.423 | 1.50× | 0.930 | 2.64× |
| examples/bmm | Inductor / TileLang / PTO | 22.589 | 1.49× | 0.924 | 2.66× |
| examples/bmm-fp32 | torch.compile / eager | 35.128 | 1.00× | 2.441 | 1.00× |
| examples/bmm-fp32 | Inductor / Triton-Ascend | 39.659 | 0.89× | 2.538 | 0.96× |
| examples/bmm-fp32 | Inductor / TileLang / Ascend | 22.764 | 1.54× | 1.105 | 2.21× |
| examples/bmm-fp32 | Inductor / TileLang / PTO | 23.541 | 1.49× | 1.068 | 2.29× |
| examples/matmul-bias-relu | torch.compile / eager | 26.465 | 1.00× | 5.539 | 1.00× |
| examples/matmul-bias-relu | Inductor / Triton-Ascend | 32.534 | 0.81× | 3.680 | 1.51× |
| examples/matmul-bias-relu | Inductor / TileLang / Ascend | 22.188 | 1.19× | 1.455 | 3.81× |
| examples/matmul-bias-relu | Inductor / TileLang / PTO | 23.150 | 1.14× | 1.785 | 3.10× |
| examples/matmul-scaled | torch.compile / eager | 38.513 | 1.00× | 7.536 | 1.00× |
| examples/matmul-scaled | Inductor / Triton-Ascend | 46.029 | 0.84× | 5.774 | 1.31× |
| examples/matmul-scaled | Inductor / TileLang / Ascend | 22.864 | 1.68× | 3.299 | 2.28× |
| examples/matmul-scaled | Inductor / TileLang / PTO | 23.931 | 1.61× | 3.748 | 2.01× |
| examples/matmul-scaled-residual-relu | torch.compile / eager | 50.556 | 1.00× | 10.463 | 1.00× |
| examples/matmul-scaled-residual-relu | Inductor / Triton-Ascend | 51.974 | 0.97× | 6.509 | 1.61× |
| examples/matmul-scaled-residual-relu | Inductor / TileLang / Ascend | 23.835 | 2.12× | 2.076 | 5.04× |
| examples/matmul-scaled-residual-relu | Inductor / TileLang / PTO | 24.482 | 2.07× | 2.825 | 3.70× |
| examples/addmm | torch.compile / eager | 44.322 | 1.00× | 5.653 | 1.00× |
| examples/addmm | Inductor / Triton-Ascend | 53.571 | 0.83× | 5.771 | 0.98× |
| examples/addmm | Inductor / TileLang / Ascend | 24.692 | 1.79× | 1.592 | 3.55× |
| examples/addmm | Inductor / TileLang / PTO | 22.163 | 2.00× | 1.818 | 3.11× |
| examples/group-amax | torch.compile / eager | 50.551 | 1.00× | 7.316 | 1.00× |
| examples/group-amax | Inductor / Triton-Ascend | 37.746 | 1.34× | 2.535 | 2.89× |
| examples/group-amax | Inductor / TileLang / Ascend | 23.195 | 2.18× | 5.771 | 1.27× |
| examples/group-amax | Inductor / TileLang / PTO | 24.252 | 2.08× | 5.928 | 1.23× |
| examples/rms-scaled-linear | torch.compile / eager | 64.427 | 1.00× | 12.709 | 1.00× |
| examples/rms-scaled-linear | Inductor / Triton-Ascend | 52.569 | 1.23× | 7.120 | 1.78× |
| examples/rms-scaled-linear | Inductor / TileLang / Ascend | 33.105 | 1.95× | 6.612 | 1.92× |
| examples/rms-scaled-linear | Inductor / TileLang / PTO | 34.703 | 1.86× | 6.707 | 1.89× |
| examples/fp8-linear | torch.compile / eager | 69.109 | 1.00× | 15.826 | 1.00× |
| examples/fp8-linear | Inductor / Triton-Ascend | 53.675 | 1.29× | 5.798 | 2.73× |
| examples/fp8-linear | Inductor / TileLang / Ascend | 72.804 | 0.95× | 11.919 | 1.33× |
| examples/fp8-linear | Inductor / TileLang / PTO | 102.850 | 0.67× | 10.937 | 1.45× |
