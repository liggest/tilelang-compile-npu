# NPU benchmark — examples

Device 5 · Ascend950PR_957b

torch 2.14.0+cpu · torch-npu 2.14.0 · triton-ascend 3.6.0.post2 · tilelang 0.1.16 · ptoas 0.76 · cann-cann 0.2.1 · CANN 9.2.0

Seed 42 · Warmup ≥ 200 ms · 30 end-to-end samples · 10 profiled forwards per case and backend.

Speedup is eager time / backend time. End-to-end includes NPU synchronization.

| Case | Backend | End-to-end median (µs) | E2E speedup | Kernel sum (µs) | Kernel speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| examples/add | torch.compile / eager | 30.411 | 1.00× | 0.997 | 1.00× |
| examples/add | Inductor / Triton-Ascend | 36.135 | 0.84× | 0.984 | 1.01× |
| examples/add | Inductor / TileLang / Ascend | 24.221 | 1.26× | 0.962 | 1.04× |
| examples/add | Inductor / TileLang / PTO | 23.275 | 1.31× | 1.064 | 0.94× |
| examples/add-tail | torch.compile / eager | 31.137 | 1.00× | 0.995 | 1.00× |
| examples/add-tail | Inductor / Triton-Ascend | 35.543 | 0.88× | 1.154 | 0.86× |
| examples/add-tail | Inductor / TileLang / Ascend | 23.119 | 1.35× | 1.036 | 0.96× |
| examples/add-tail | Inductor / TileLang / PTO | 19.063 | 1.63× | 1.003 | 0.99× |
| examples/add-1m | torch.compile / eager | 31.307 | 1.00× | 4.298 | 1.00× |
| examples/add-1m | Inductor / Triton-Ascend | 36.375 | 0.86× | 4.944 | 0.87× |
| examples/add-1m | Inductor / TileLang / Ascend | 23.500 | 1.33× | 3.958 | 1.09× |
| examples/add-1m | Inductor / TileLang / PTO | 23.125 | 1.35× | 4.131 | 1.04× |
| examples/pointwise | torch.compile / eager | 44.381 | 1.00× | 6.805 | 1.00× |
| examples/pointwise | Inductor / Triton-Ascend | 27.316 | 1.62× | 1.393 | 4.89× |
| examples/pointwise | Inductor / TileLang / Ascend | 24.447 | 1.82× | 1.380 | 4.93× |
| examples/pointwise | Inductor / TileLang / PTO | 22.378 | 1.98× | 1.326 | 5.13× |
| examples/silu | torch.compile / eager | 18.558 | 1.00× | 1.081 | 1.00× |
| examples/silu | Inductor / Triton-Ascend | 33.420 | 0.56× | 1.113 | 0.97× |
| examples/silu | Inductor / TileLang / Ascend | 23.190 | 0.80× | 1.559 | 0.69× |
| examples/silu | Inductor / TileLang / PTO | 20.516 | 0.90× | 1.532 | 0.71× |
| examples/quick-gelu | torch.compile / eager | 43.650 | 1.00× | 6.590 | 1.00× |
| examples/quick-gelu | Inductor / Triton-Ascend | 33.380 | 1.31× | 1.892 | 3.48× |
| examples/quick-gelu | Inductor / TileLang / Ascend | 23.590 | 1.85× | 2.506 | 2.63× |
| examples/quick-gelu | Inductor / TileLang / PTO | 20.861 | 2.09× | 2.409 | 2.74× |
| examples/fake-quant | torch.compile / eager | 40.981 | 1.00× | 18.737 | 1.00× |
| examples/fake-quant | Inductor / Triton-Ascend | 31.181 | 1.31× | 5.573 | 3.36× |
| examples/fake-quant | Inductor / TileLang / Ascend | 23.080 | 1.78× | 3.844 | 4.87× |
| examples/fake-quant | Inductor / TileLang / PTO | 20.856 | 1.96× | 3.838 | 4.88× |
| examples/wrap-phase | torch.compile / eager | 52.554 | 1.00× | 28.129 | 1.00× |
| examples/wrap-phase | Inductor / Triton-Ascend | 62.493 | 0.84× | 28.279 | 0.99× |
| examples/wrap-phase | Inductor / TileLang / Ascend | 24.727 | 2.13× | 4.370 | 6.44× |
| examples/wrap-phase | Inductor / TileLang / PTO | 23.180 | 2.27× | 4.417 | 6.37× |
| examples/masked-sqrt | torch.compile / eager | 62.269 | 1.00× | 8.259 | 1.00× |
| examples/masked-sqrt | Inductor / Triton-Ascend | 39.495 | 1.58× | 1.368 | 6.04× |
| examples/masked-sqrt | Inductor / TileLang / Ascend | 24.331 | 2.56× | 1.088 | 7.59× |
| examples/masked-sqrt | Inductor / TileLang / PTO | 23.460 | 2.65× | 1.148 | 7.20× |
| examples/unpack-scores | torch.compile / eager | 88.383 | 1.00× | 37.080 | 1.00× |
| examples/unpack-scores | Inductor / Triton-Ascend | 36.160 | 2.44× | 3.437 | 10.79× |
| examples/unpack-scores | Inductor / TileLang / Ascend | 22.619 | 3.91× | 5.691 | 6.52× |
| examples/unpack-scores | Inductor / TileLang / PTO | 26.210 | 3.37× | 11.316 | 3.28× |
| examples/gather-gelu | torch.compile / eager | 60.225 | 1.00× | 21.783 | 1.00× |
| examples/gather-gelu | Inductor / Triton-Ascend | 48.934 | 1.23× | 13.668 | 1.59× |
| examples/gather-gelu | Inductor / TileLang / Ascend | 25.813 | 2.33× | 8.188 | 2.66× |
| examples/gather-gelu | Inductor / TileLang / PTO | 28.818 | 2.09× | 12.583 | 1.73× |
| examples/flatten | torch.compile / eager | 36.925 | 1.00× | 4.997 | 1.00× |
| examples/flatten | Inductor / Triton-Ascend | 48.418 | 0.76× | 4.032 | 1.24× |
| examples/flatten | Inductor / TileLang / Ascend | 27.020 | 1.37× | 7.597 | 0.66× |
| examples/flatten | Inductor / TileLang / PTO | 26.925 | 1.37× | 7.469 | 0.67× |
| examples/flatten-only | torch.compile / eager | 43.981 | 1.00× | 4.950 | 1.00× |
| examples/flatten-only | Inductor / Triton-Ascend | 37.917 | 1.16× | 2.628 | 1.88× |
| examples/flatten-only | Inductor / TileLang / Ascend | 22.008 | 2.00× | 4.114 | 1.20× |
| examples/flatten-only | Inductor / TileLang / PTO | 19.680 | 2.23× | 4.383 | 1.13× |
| examples/row-amin | torch.compile / eager | 32.269 | 1.00× | 1.705 | 1.00× |
| examples/row-amin | Inductor / Triton-Ascend | 38.343 | 0.84× | 1.728 | 0.99× |
| examples/row-amin | Inductor / TileLang / Ascend | 18.699 | 1.73× | 3.139 | 0.54× |
| examples/row-amin | Inductor / TileLang / PTO | 21.567 | 1.50× | 3.123 | 0.55× |
| examples/row-sum | torch.compile / eager | 31.667 | 1.00× | 1.856 | 1.00× |
| examples/row-sum | Inductor / Triton-Ascend | 39.789 | 0.80× | 2.040 | 0.91× |
| examples/row-sum | Inductor / TileLang / Ascend | 18.392 | 1.72× | 3.220 | 0.58× |
| examples/row-sum | Inductor / TileLang / PTO | 21.743 | 1.46× | 3.157 | 0.59× |
| examples/top1 | torch.compile / eager | 31.838 | 1.00× | 4.967 | 1.00× |
| examples/top1 | Inductor / Triton-Ascend | 35.599 | 0.89× | 4.222 | 1.18× |
| examples/top1 | Inductor / TileLang / Ascend | 22.489 | 1.42× | 5.169 | 0.96× |
| examples/top1 | Inductor / TileLang / PTO | 22.114 | 1.44× | 5.238 | 0.95× |
| examples/has-outlier | torch.compile / eager | 43.966 | 1.00× | 5.849 | 1.00× |
| examples/has-outlier | Inductor / Triton-Ascend | 42.564 | 1.03× | 4.555 | 1.28× |
| examples/has-outlier | Inductor / TileLang / Ascend | 19.154 | 2.30× | 1.889 | 3.10× |
| examples/has-outlier | Inductor / TileLang / PTO | 21.322 | 2.06× | 1.862 | 3.14× |
| examples/layer-norm | torch.compile / eager | 31.838 | 1.00× | 5.149 | 1.00× |
| examples/layer-norm | Inductor / Triton-Ascend | 45.293 | 0.70× | 1.549 | 3.32× |
| examples/layer-norm | Inductor / TileLang / Ascend | 20.116 | 1.58× | 2.355 | 2.19× |
| examples/layer-norm | Inductor / TileLang / PTO | 22.368 | 1.42× | 2.149 | 2.40× |
| examples/rmsnorm | torch.compile / eager | 61.147 | 1.00× | 13.261 | 1.00× |
| examples/rmsnorm | Inductor / Triton-Ascend | 37.366 | 1.64× | 1.274 | 10.41× |
| examples/rmsnorm | Inductor / TileLang / Ascend | 22.244 | 2.75× | 1.214 | 10.92× |
| examples/rmsnorm | Inductor / TileLang / PTO | 18.773 | 3.26× | 1.226 | 10.82× |
| examples/rmsnorm-many-rows | torch.compile / eager | 60.591 | 1.00× | 21.303 | 1.00× |
| examples/rmsnorm-many-rows | Inductor / Triton-Ascend | 40.376 | 1.50× | 2.459 | 8.66× |
| examples/rmsnorm-many-rows | Inductor / TileLang / Ascend | 22.594 | 2.68× | 6.544 | 3.26× |
| examples/rmsnorm-many-rows | Inductor / TileLang / PTO | 21.783 | 2.78× | 6.495 | 3.28× |
| examples/softmax | torch.compile / eager | 51.217 | 1.00× | 12.932 | 1.00× |
| examples/softmax | Inductor / Triton-Ascend | 37.521 | 1.37× | 1.204 | 10.74× |
| examples/softmax | Inductor / TileLang / Ascend | 21.843 | 2.34× | 1.219 | 10.61× |
| examples/softmax | Inductor / TileLang / PTO | 21.663 | 2.36× | 1.216 | 10.64× |
| examples/softmax-stats | torch.compile / eager | 44.106 | 1.00× | 23.686 | 1.00× |
| examples/softmax-stats | Inductor / Triton-Ascend | 46.245 | 0.95× | 8.710 | 2.72× |
| examples/softmax-stats | Inductor / TileLang / Ascend | 36.260 | 1.22× | 17.387 | 1.36× |
| examples/softmax-stats | Inductor / TileLang / PTO | 36.855 | 1.20× | 17.321 | 1.37× |
| examples/log-softmax | torch.compile / eager | 20.361 | 1.00× | 1.745 | 1.00× |
| examples/log-softmax | Inductor / Triton-Ascend | 37.056 | 0.55× | 1.284 | 1.36× |
| examples/log-softmax | Inductor / TileLang / Ascend | 22.834 | 0.89× | 1.156 | 1.51× |
| examples/log-softmax | Inductor / TileLang / PTO | 21.688 | 0.94× | 1.214 | 1.44× |
| examples/transpose | torch.compile / eager | 38.978 | 1.00× | 3.872 | 1.00× |
| examples/transpose | Inductor / Triton-Ascend | 37.576 | 1.04× | 1.195 | 3.24× |
| examples/transpose | Inductor / TileLang / Ascend | 21.221 | 1.84× | 2.106 | 1.84× |
| examples/transpose | Inductor / TileLang / PTO | 21.367 | 1.82× | 2.158 | 1.79× |
| examples/merge-heads | torch.compile / eager | 36.214 | 1.00× | 4.286 | 1.00× |
| examples/merge-heads | Inductor / Triton-Ascend | 36.249 | 1.00× | 1.696 | 2.53× |
| examples/merge-heads | Inductor / TileLang / Ascend | 22.624 | 1.60× | 2.730 | 1.57× |
| examples/merge-heads | Inductor / TileLang / PTO | 21.642 | 1.67× | 2.580 | 1.66× |
| examples/horizontal-affine | torch.compile / eager | 41.578 | 1.00× | 10.806 | 1.00× |
| examples/horizontal-affine | Inductor / Triton-Ascend | 41.608 | 1.00× | 2.731 | 3.96× |
| examples/horizontal-affine | Inductor / TileLang / Ascend | 28.838 | 1.44× | 3.892 | 2.78× |
| examples/horizontal-affine | Inductor / TileLang / PTO | 25.979 | 1.60× | 4.190 | 2.58× |
| examples/horizontal-row-stats | torch.compile / eager | 44.767 | 1.00× | 14.759 | 1.00× |
| examples/horizontal-row-stats | Inductor / Triton-Ascend | 39.209 | 1.14× | 1.609 | 9.17× |
| examples/horizontal-row-stats | Inductor / TileLang / Ascend | 28.278 | 1.58× | 9.267 | 1.59× |
| examples/horizontal-row-stats | Inductor / TileLang / PTO | 29.344 | 1.53× | 9.412 | 1.57× |
| examples/horizontal-weighted-stats | torch.compile / eager | 35.193 | 1.00× | 11.534 | 1.00× |
| examples/horizontal-weighted-stats | Inductor / Triton-Ascend | 46.340 | 0.76× | 1.962 | 5.88× |
| examples/horizontal-weighted-stats | Inductor / TileLang / Ascend | 32.524 | 1.08× | 14.231 | 0.81× |
| examples/horizontal-weighted-stats | Inductor / TileLang / PTO | 32.644 | 1.08× | 14.141 | 0.82× |
| examples/embedding-bag-sum-fp32 | torch.compile / eager | 27.326 | 1.00× | 2.932 | 1.00× |
| examples/embedding-bag-sum-fp32 | Inductor / Triton-Ascend | 45.454 | 0.60× | 2.917 | 1.01× |
| examples/embedding-bag-sum-fp32 | Inductor / TileLang / Ascend | 22.784 | 1.20× | 2.361 | 1.24× |
| examples/embedding-bag-sum-fp32 | Inductor / TileLang / PTO | 21.392 | 1.28× | 2.365 | 1.24× |
| examples/embedding-bag-sum-fp16 | torch.compile / eager | 27.176 | 1.00× | 2.826 | 1.00× |
| examples/embedding-bag-sum-fp16 | Inductor / Triton-Ascend | 40.090 | 0.68× | 2.868 | 0.99× |
| examples/embedding-bag-sum-fp16 | Inductor / TileLang / Ascend | 22.769 | 1.19× | 2.456 | 1.15× |
| examples/embedding-bag-sum-fp16 | Inductor / TileLang / PTO | 21.252 | 1.28× | 2.262 | 1.25× |
| examples/embedding-bag-sum-bf16 | torch.compile / eager | 28.273 | 1.00× | 2.972 | 1.00× |
| examples/embedding-bag-sum-bf16 | Inductor / Triton-Ascend | 41.892 | 0.67× | 2.991 | 0.99× |
| examples/embedding-bag-sum-bf16 | Inductor / TileLang / Ascend | 23.190 | 1.22× | 2.579 | 1.15× |
| examples/embedding-bag-sum-bf16 | Inductor / TileLang / PTO | 21.337 | 1.33× | 2.587 | 1.15× |
| examples/embedding-bag-mean-fp32 | torch.compile / eager | 24.346 | 1.00× | 2.819 | 1.00× |
| examples/embedding-bag-mean-fp32 | Inductor / Triton-Ascend | 41.602 | 0.59× | 2.907 | 0.97× |
| examples/embedding-bag-mean-fp32 | Inductor / TileLang / Ascend | 23.265 | 1.05× | 2.340 | 1.20× |
| examples/embedding-bag-mean-fp32 | Inductor / TileLang / PTO | 21.517 | 1.13× | 2.281 | 1.24× |
| examples/embedding-bag-mean-fp16 | torch.compile / eager | 26.605 | 1.00× | 2.901 | 1.00× |
| examples/embedding-bag-mean-fp16 | Inductor / Triton-Ascend | 37.882 | 0.70× | 2.920 | 0.99× |
| examples/embedding-bag-mean-fp16 | Inductor / TileLang / Ascend | 23.515 | 1.13× | 2.378 | 1.22× |
| examples/embedding-bag-mean-fp16 | Inductor / TileLang / PTO | 22.233 | 1.20× | 2.293 | 1.26× |
| examples/embedding-bag-mean-bf16 | torch.compile / eager | 27.422 | 1.00× | 3.087 | 1.00× |
| examples/embedding-bag-mean-bf16 | Inductor / Triton-Ascend | 41.006 | 0.67× | 3.112 | 0.99× |
| examples/embedding-bag-mean-bf16 | Inductor / TileLang / Ascend | 23.200 | 1.18× | 2.591 | 1.19× |
| examples/embedding-bag-mean-bf16 | Inductor / TileLang / PTO | 21.873 | 1.25× | 2.501 | 1.23× |
| examples/matmul | torch.compile / eager | 29.124 | 1.00× | 1.780 | 1.00× |
| examples/matmul | Inductor / Triton-Ascend | 36.215 | 0.80× | 1.949 | 0.91× |
| examples/matmul | Inductor / TileLang / Ascend | 23.325 | 1.25× | 0.862 | 2.06× |
| examples/matmul | Inductor / TileLang / PTO | 21.232 | 1.37× | 0.840 | 2.12× |
| examples/matmul-k257 | torch.compile / eager | 25.474 | 1.00× | 1.976 | 1.00× |
| examples/matmul-k257 | Inductor / Triton-Ascend | 39.570 | 0.64× | 1.955 | 1.01× |
| examples/matmul-k257 | Inductor / TileLang / Ascend | 22.238 | 1.15× | 1.032 | 1.92× |
| examples/matmul-k257 | Inductor / TileLang / PTO | 27.151 | 0.94× | 1.000 | 1.98× |
| examples/bmm | torch.compile / eager | 29.704 | 1.00× | 2.015 | 1.00× |
| examples/bmm | Inductor / Triton-Ascend | 36.590 | 0.81× | 2.045 | 0.99× |
| examples/bmm | Inductor / TileLang / Ascend | 23.105 | 1.29× | 0.929 | 2.17× |
| examples/bmm | Inductor / TileLang / PTO | 21.307 | 1.39× | 0.911 | 2.21× |
| examples/bmm-fp32 | torch.compile / eager | 30.311 | 1.00× | 2.098 | 1.00× |
| examples/bmm-fp32 | Inductor / Triton-Ascend | 34.707 | 0.87× | 2.068 | 1.01× |
| examples/bmm-fp32 | Inductor / TileLang / Ascend | 23.290 | 1.30× | 1.076 | 1.95× |
| examples/bmm-fp32 | Inductor / TileLang / PTO | 21.567 | 1.41× | 1.062 | 1.98× |
| examples/matmul-bias-relu | torch.compile / eager | 45.103 | 1.00× | 4.946 | 1.00× |
| examples/matmul-bias-relu | Inductor / Triton-Ascend | 46.514 | 0.97× | 3.149 | 1.57× |
| examples/matmul-bias-relu | Inductor / TileLang / Ascend | 23.831 | 1.89× | 1.302 | 3.80× |
| examples/matmul-bias-relu | Inductor / TileLang / PTO | 21.742 | 2.07× | 1.494 | 3.31× |
| examples/matmul-scaled | torch.compile / eager | 45.633 | 1.00× | 6.570 | 1.00× |
| examples/matmul-scaled | Inductor / Triton-Ascend | 51.252 | 0.89× | 5.062 | 1.30× |
| examples/matmul-scaled | Inductor / TileLang / Ascend | 21.012 | 2.17× | 3.317 | 1.98× |
| examples/matmul-scaled | Inductor / TileLang / PTO | 21.868 | 2.09× | 3.718 | 1.77× |
| examples/matmul-scaled-residual-relu | torch.compile / eager | 49.355 | 1.00× | 9.654 | 1.00× |
| examples/matmul-scaled-residual-relu | Inductor / Triton-Ascend | 59.990 | 0.82× | 5.274 | 1.83× |
| examples/matmul-scaled-residual-relu | Inductor / TileLang / Ascend | 21.011 | 2.35× | 1.970 | 4.90× |
| examples/matmul-scaled-residual-relu | Inductor / TileLang / PTO | 22.088 | 2.23× | 2.599 | 3.71× |
| examples/addmm | torch.compile / eager | 37.686 | 1.00× | 5.311 | 1.00× |
| examples/addmm | Inductor / Triton-Ascend | 51.878 | 0.73× | 4.976 | 1.07× |
| examples/addmm | Inductor / TileLang / Ascend | 20.346 | 1.85× | 1.590 | 3.34× |
| examples/addmm | Inductor / TileLang / PTO | 21.197 | 1.78× | 1.726 | 3.08× |
| examples/group-amax | torch.compile / eager | 47.371 | 1.00× | 6.046 | 1.00× |
| examples/group-amax | Inductor / Triton-Ascend | 35.378 | 1.34× | 2.218 | 2.73× |
| examples/group-amax | Inductor / TileLang / Ascend | 21.372 | 2.22× | 5.935 | 1.02× |
| examples/group-amax | Inductor / TileLang / PTO | 20.651 | 2.29× | 5.692 | 1.06× |
| examples/rms-scaled-linear | torch.compile / eager | 66.850 | 1.00× | 11.342 | 1.00× |
| examples/rms-scaled-linear | Inductor / Triton-Ascend | 72.634 | 0.92× | 6.161 | 1.84× |
| examples/rms-scaled-linear | Inductor / TileLang / Ascend | 30.541 | 2.19× | 6.824 | 1.66× |
| examples/rms-scaled-linear | Inductor / TileLang / PTO | 30.280 | 2.21× | 6.808 | 1.67× |
| examples/fp8-linear | torch.compile / eager | 66.254 | 1.00× | 14.172 | 1.00× |
| examples/fp8-linear | Inductor / Triton-Ascend | 44.052 | 1.50× | 4.571 | 3.10× |
| examples/fp8-linear | Inductor / TileLang / Ascend | 97.481 | 0.68× | 11.091 | 1.28× |
| examples/fp8-linear | Inductor / TileLang / PTO | 72.059 | 0.92× | 11.128 | 1.27× |
| examples/custom-op | torch.compile / eager | 52.293 | 1.00× | 6.415 | 1.00× |
| examples/custom-op | Inductor / Triton-Ascend | 58.457 | 0.89× | 3.484 | 1.84× |
| examples/custom-op | Inductor / TileLang / Ascend | 53.996 | 0.97× | 4.556 | 1.41× |
| examples/custom-op | Inductor / TileLang / PTO | 40.721 | 1.28× | 4.490 | 1.43× |
