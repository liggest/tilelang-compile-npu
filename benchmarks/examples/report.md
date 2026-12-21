# NPU benchmark — examples

Device 6 · Ascend950PR_957b

torch 2.14.0+cpu · torch-npu 2.14.0 · triton-ascend 3.6.0.post2 · tilelang 0.1.16 · ptoas 0.76 · cann-9.2.0

Seed 42 · Warmup ≥ 200 ms · 30 end-to-end samples · 10 profiled forwards per case and backend.

Both metrics are in µs per model call. Speedup is eager time / backend time.

| Case | Backend | End-to-end median (µs) | E2E speedup | Kernel sum (µs) | Kernel speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| examples/add | torch.compile / eager | 19.855 | 1.00× | 1.015 | 1.00× |
| examples/add | Inductor / Triton-Ascend | 29.880 | 0.66× | 0.993 | 1.02× |
| examples/add | Inductor / TileLang / Ascend | 21.578 | 0.92× | 1.065 | 0.95× |
| examples/add | Inductor / TileLang / PTO | 21.087 | 0.94× | 1.076 | 0.94× |
| examples/add-tail | torch.compile / eager | 21.628 | 1.00× | 1.035 | 1.00× |
| examples/add-tail | Inductor / Triton-Ascend | 29.634 | 0.73× | 1.029 | 1.01× |
| examples/add-tail | Inductor / TileLang / Ascend | 20.922 | 1.03× | 1.049 | 0.99× |
| examples/add-tail | Inductor / TileLang / PTO | 21.322 | 1.01× | 1.075 | 0.96× |
| examples/add-1m | torch.compile / eager | 24.502 | 1.00× | 4.325 | 1.00× |
| examples/add-1m | Inductor / Triton-Ascend | 35.518 | 0.69× | 4.707 | 0.92× |
| examples/add-1m | Inductor / TileLang / Ascend | 23.169 | 1.06× | 4.109 | 1.05× |
| examples/add-1m | Inductor / TileLang / PTO | 30.666 | 0.80× | 3.983 | 1.09× |
| examples/pointwise | torch.compile / eager | 35.448 | 1.00× | 6.861 | 1.00× |
| examples/pointwise | Inductor / Triton-Ascend | 25.263 | 1.40× | 1.298 | 5.29× |
| examples/pointwise | Inductor / TileLang / Ascend | 23.485 | 1.51× | 1.342 | 5.11× |
| examples/pointwise | Inductor / TileLang / PTO | 40.291 | 0.88× | 1.379 | 4.97× |
| examples/silu | torch.compile / eager | 18.388 | 1.00× | 1.103 | 1.00× |
| examples/silu | Inductor / Triton-Ascend | 26.595 | 0.69× | 1.163 | 0.95× |
| examples/silu | Inductor / TileLang / Ascend | 21.727 | 0.85× | 1.618 | 0.68× |
| examples/silu | Inductor / TileLang / PTO | 21.893 | 0.84× | 1.609 | 0.69× |
| examples/masked-sqrt | torch.compile / eager | 46.505 | 1.00× | 8.253 | 1.00× |
| examples/masked-sqrt | Inductor / Triton-Ascend | 27.441 | 1.69× | 1.353 | 6.10× |
| examples/masked-sqrt | Inductor / TileLang / Ascend | 24.036 | 1.93× | 1.057 | 7.81× |
| examples/masked-sqrt | Inductor / TileLang / PTO | 25.233 | 1.84× | 1.085 | 7.61× |
| examples/row-amin | torch.compile / eager | 21.933 | 1.00× | 1.687 | 1.00× |
| examples/row-amin | Inductor / Triton-Ascend | 24.972 | 0.88× | 1.879 | 0.90× |
| examples/row-amin | Inductor / TileLang / Ascend | 65.133 | 0.34× | 3.187 | 0.53× |
| examples/row-amin | Inductor / TileLang / PTO | 27.686 | 0.79× | 3.152 | 0.54× |
| examples/row-sum | torch.compile / eager | 25.593 | 1.00× | 1.829 | 1.00× |
| examples/row-sum | Inductor / Triton-Ascend | 28.112 | 0.91× | 2.046 | 0.89× |
| examples/row-sum | Inductor / TileLang / Ascend | 21.557 | 1.19× | 3.192 | 0.57× |
| examples/row-sum | Inductor / TileLang / PTO | 21.578 | 1.19× | 3.171 | 0.58× |
| examples/rmsnorm | torch.compile / eager | 43.926 | 1.00× | 13.427 | 1.00× |
| examples/rmsnorm | Inductor / Triton-Ascend | 27.616 | 1.59× | 1.278 | 10.51× |
| examples/rmsnorm | Inductor / TileLang / Ascend | 21.818 | 2.01× | 1.333 | 10.08× |
| examples/rmsnorm | Inductor / TileLang / PTO | 29.073 | 1.51× | 1.299 | 10.34× |
| examples/rmsnorm-many-rows | torch.compile / eager | 54.953 | 1.00× | 21.766 | 1.00× |
| examples/rmsnorm-many-rows | Inductor / Triton-Ascend | 31.372 | 1.75× | 2.464 | 8.83× |
| examples/rmsnorm-many-rows | Inductor / TileLang / Ascend | 32.428 | 1.69× | 16.077 | 1.35× |
| examples/rmsnorm-many-rows | Inductor / TileLang / PTO | 34.216 | 1.61× | 16.346 | 1.33× |
| examples/softmax | torch.compile / eager | 51.763 | 1.00× | 12.929 | 1.00× |
| examples/softmax | Inductor / Triton-Ascend | 25.303 | 2.05× | 1.315 | 9.83× |
| examples/softmax | Inductor / TileLang / Ascend | 20.460 | 2.53× | 1.251 | 10.33× |
| examples/softmax | Inductor / TileLang / PTO | 23.320 | 2.22× | 1.255 | 10.30× |
| examples/log-softmax | torch.compile / eager | 21.663 | 1.00× | 1.688 | 1.00× |
| examples/log-softmax | Inductor / Triton-Ascend | 26.290 | 0.82× | 1.265 | 1.33× |
| examples/log-softmax | Inductor / TileLang / Ascend | 21.342 | 1.02× | 1.192 | 1.42× |
| examples/log-softmax | Inductor / TileLang / PTO | 21.492 | 1.01× | 1.220 | 1.38× |
| examples/embedding-bag-sum-fp32 | torch.compile / eager | 32.954 | 1.00× | 2.935 | 1.00× |
| examples/embedding-bag-sum-fp32 | Inductor / Triton-Ascend | 29.539 | 1.12× | 2.952 | 0.99× |
| examples/embedding-bag-sum-fp32 | Inductor / TileLang / Ascend | 22.724 | 1.45× | 2.294 | 1.28× |
| examples/embedding-bag-sum-fp32 | Inductor / TileLang / PTO | 21.973 | 1.50× | 2.105 | 1.39× |
| examples/embedding-bag-sum-fp16 | torch.compile / eager | 35.724 | 1.00× | 2.784 | 1.00× |
| examples/embedding-bag-sum-fp16 | Inductor / Triton-Ascend | 39.444 | 0.91× | 2.987 | 0.93× |
| examples/embedding-bag-sum-fp16 | Inductor / TileLang / Ascend | 22.880 | 1.56× | 2.275 | 1.22× |
| examples/embedding-bag-sum-fp16 | Inductor / TileLang / PTO | 49.529 | 0.72× | 2.198 | 1.27× |
| examples/embedding-bag-sum-bf16 | torch.compile / eager | 29.755 | 1.00× | 2.954 | 1.00× |
| examples/embedding-bag-sum-bf16 | Inductor / Triton-Ascend | 30.015 | 0.99× | 3.033 | 0.97× |
| examples/embedding-bag-sum-bf16 | Inductor / TileLang / Ascend | 34.257 | 0.87× | 2.543 | 1.16× |
| examples/embedding-bag-sum-bf16 | Inductor / TileLang / PTO | 22.954 | 1.30× | 2.599 | 1.14× |
| examples/embedding-bag-mean-fp32 | torch.compile / eager | 26.349 | 1.00× | 2.821 | 1.00× |
| examples/embedding-bag-mean-fp32 | Inductor / Triton-Ascend | 29.770 | 0.89× | 2.818 | 1.00× |
| examples/embedding-bag-mean-fp32 | Inductor / TileLang / Ascend | 22.950 | 1.15× | 2.294 | 1.23× |
| examples/embedding-bag-mean-fp32 | Inductor / TileLang / PTO | 31.497 | 0.84× | 2.139 | 1.32× |
| examples/embedding-bag-mean-fp16 | torch.compile / eager | 26.019 | 1.00× | 2.803 | 1.00× |
| examples/embedding-bag-mean-fp16 | Inductor / Triton-Ascend | 35.228 | 0.74× | 2.922 | 0.96× |
| examples/embedding-bag-mean-fp16 | Inductor / TileLang / Ascend | 23.000 | 1.13× | 2.330 | 1.20× |
| examples/embedding-bag-mean-fp16 | Inductor / TileLang / PTO | 31.887 | 0.82× | 2.252 | 1.24× |
| examples/embedding-bag-mean-bf16 | torch.compile / eager | 28.778 | 1.00× | 3.123 | 1.00× |
| examples/embedding-bag-mean-bf16 | Inductor / Triton-Ascend | 29.294 | 0.98× | 3.160 | 0.99× |
| examples/embedding-bag-mean-bf16 | Inductor / TileLang / Ascend | 30.606 | 0.94× | 2.669 | 1.17× |
| examples/embedding-bag-mean-bf16 | Inductor / TileLang / PTO | 21.497 | 1.34× | 2.704 | 1.15× |
| examples/matmul | torch.compile / eager | 24.392 | 1.00× | 1.800 | 1.00× |
| examples/matmul | Inductor / Triton-Ascend | 23.335 | 1.05× | 1.784 | 1.01× |
| examples/matmul | Inductor / TileLang / Ascend | 22.073 | 1.11× | 0.820 | 2.20× |
| examples/matmul | Inductor / TileLang / PTO | 21.597 | 1.13× | 0.893 | 2.01× |
| examples/matmul-k257 | torch.compile / eager | 25.288 | 1.00× | 2.001 | 1.00× |
| examples/matmul-k257 | Inductor / Triton-Ascend | 26.870 | 0.94× | 1.909 | 1.05× |
| examples/matmul-k257 | Inductor / TileLang / Ascend | 22.884 | 1.11× | 1.154 | 1.73× |
| examples/matmul-k257 | Inductor / TileLang / PTO | 21.848 | 1.16× | 1.169 | 1.71× |
| examples/bmm | torch.compile / eager | 20.996 | 1.00× | 2.112 | 1.00× |
| examples/bmm | Inductor / Triton-Ascend | 26.520 | 0.79× | 2.163 | 0.98× |
| examples/bmm | Inductor / TileLang / Ascend | 22.384 | 0.94× | 0.913 | 2.31× |
| examples/bmm | Inductor / TileLang / PTO | 23.175 | 0.91× | 0.968 | 2.18× |
| examples/bmm-fp32 | torch.compile / eager | 24.031 | 1.00× | 2.062 | 1.00× |
| examples/bmm-fp32 | Inductor / Triton-Ascend | 23.290 | 1.03× | 2.150 | 0.96× |
| examples/bmm-fp32 | Inductor / TileLang / Ascend | 20.591 | 1.17× | 1.090 | 1.89× |
| examples/bmm-fp32 | Inductor / TileLang / PTO | 21.993 | 1.09× | 1.092 | 1.89× |
| examples/matmul-bias-relu | torch.compile / eager | 34.412 | 1.00× | 5.030 | 1.00× |
| examples/matmul-bias-relu | Inductor / Triton-Ascend | 31.727 | 1.08× | 3.147 | 1.60× |
| examples/matmul-bias-relu | Inductor / TileLang / Ascend | 29.760 | 1.16× | 1.544 | 3.26× |
| examples/matmul-bias-relu | Inductor / TileLang / PTO | 21.097 | 1.63× | 1.754 | 2.87× |
| examples/matmul-scaled | torch.compile / eager | 27.526 | 1.00× | 6.571 | 1.00× |
| examples/matmul-scaled | Inductor / Triton-Ascend | 40.110 | 0.69× | 5.226 | 1.26× |
| examples/matmul-scaled | Inductor / TileLang / Ascend | 23.029 | 1.20× | 3.269 | 2.01× |
| examples/matmul-scaled | Inductor / TileLang / PTO | 22.093 | 1.25× | 3.757 | 1.75× |
| examples/matmul-scaled-residual-relu | torch.compile / eager | 39.304 | 1.00× | 9.376 | 1.00× |
| examples/matmul-scaled-residual-relu | Inductor / Triton-Ascend | 41.322 | 0.95× | 4.826 | 1.94× |
| examples/matmul-scaled-residual-relu | Inductor / TileLang / Ascend | 22.834 | 1.72× | 2.129 | 4.40× |
| examples/matmul-scaled-residual-relu | Inductor / TileLang / PTO | 25.588 | 1.54× | 2.794 | 3.36× |
| examples/addmm | torch.compile / eager | 30.325 | 1.00× | 5.158 | 1.00× |
| examples/addmm | Inductor / Triton-Ascend | 37.566 | 0.81× | 5.205 | 0.99× |
| examples/addmm | Inductor / TileLang / Ascend | 23.225 | 1.31× | 1.711 | 3.02× |
| examples/addmm | Inductor / TileLang / PTO | 23.315 | 1.30× | 1.804 | 2.86× |
| examples/group-amax | torch.compile / eager | 44.397 | 1.00× | 6.238 | 1.00× |
| examples/group-amax | Inductor / Triton-Ascend | 28.703 | 1.55× | 2.279 | 2.74× |
| examples/group-amax | Inductor / TileLang / Ascend | 21.993 | 2.02× | 5.750 | 1.08× |
| examples/group-amax | Inductor / TileLang / PTO | 23.149 | 1.92× | 5.845 | 1.07× |
| examples/rms-scaled-linear | torch.compile / eager | 48.252 | 1.00× | 11.373 | 1.00× |
| examples/rms-scaled-linear | Inductor / Triton-Ascend | 38.377 | 1.26× | 5.947 | 1.91× |
| examples/rms-scaled-linear | Inductor / TileLang / Ascend | 41.197 | 1.17× | 7.516 | 1.51× |
| examples/rms-scaled-linear | Inductor / TileLang / PTO | 40.541 | 1.19× | 7.571 | 1.50× |
| examples/fp8-linear | torch.compile / eager | 47.196 | 1.00× | 14.688 | 1.00× |
| examples/fp8-linear | Inductor / Triton-Ascend | 41.177 | 1.15× | 4.694 | 3.13× |
| examples/fp8-linear | Inductor / TileLang / Ascend | 62.850 | 0.75× | 10.938 | 1.34× |
| examples/fp8-linear | Inductor / TileLang / PTO | 74.496 | 0.63× | 11.172 | 1.31× |

## QuickGELU and LayerNorm

These two cases were measured separately. The table above retains the 29 measurements from `main` at `7feb959`.

Device 0 · Ascend950PR_957b

torch 2.14.0+cpu · torch-npu 2.14.0 · triton-ascend 3.6.0.post2 · tilelang 0.1.16 · ptoas 0.76 · cann-cann 0.2.1 · CANN 9.2.0

Seed 42 · Warmup ≥ 200 ms · 30 end-to-end samples · 10 profiled forwards per case and backend.

Both metrics are in µs per model call. Speedup is eager time / backend time.

| Case | Backend | End-to-end median (µs) | E2E speedup | Kernel sum (µs) | Kernel speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| examples/quick-gelu | torch.compile / eager | 44.357 | 1.00× | 6.851 | 1.00× |
| examples/quick-gelu | Inductor / Triton-Ascend | 28.563 | 1.55× | 2.081 | 3.29× |
| examples/quick-gelu | Inductor / TileLang / Ascend | 26.119 | 1.70× | 2.607 | 2.63× |
| examples/quick-gelu | Inductor / TileLang / PTO | 21.858 | 2.03× | 2.705 | 2.53× |
| examples/layer-norm | torch.compile / eager | 33.400 | 1.00× | 4.915 | 1.00× |
| examples/layer-norm | Inductor / Triton-Ascend | 62.013 | 0.54× | 1.583 | 3.10× |
| examples/layer-norm | Inductor / TileLang / Ascend | 27.767 | 1.20× | 2.456 | 2.00× |
| examples/layer-norm | Inductor / TileLang / PTO | 25.263 | 1.32× | 2.363 | 2.08× |
