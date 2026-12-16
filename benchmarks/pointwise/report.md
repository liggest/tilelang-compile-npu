# NPU benchmark — pointwise

Device 7 · Ascend950PR_957b

torch 2.14.0+cpu · torch-npu 2.14.0 · triton-ascend 3.6.0.post2 · tilelang 0.1.16 · ptoas 0.76 · cann-9.2.0

Seed 42 · Warmup ≥ 200 ms · 30 end-to-end samples · 10 profiled forwards per case and backend.

Both metrics are in µs per model call. Speedup is eager time / backend time.

| Case | Backend | End-to-end median (µs) | E2E speedup | Kernel sum (µs) | Kernel speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| pointwise/add_n1024 | torch.compile / eager | 22.755 | 1.00× | 1.055 | 1.00× |
| pointwise/add_n1024 | Inductor / Triton-Ascend | 26.380 | 0.86× | 0.981 | 1.07× |
| pointwise/add_n1024 | Inductor / TileLang / Ascend | 22.755 | 1.00× | 1.005 | 1.05× |
| pointwise/add_n1024 | Inductor / TileLang / PTO | 21.852 | 1.04× | 1.068 | 0.99× |
| pointwise/add_n1025 | torch.compile / eager | 25.248 | 1.00× | 0.993 | 1.00× |
| pointwise/add_n1025 | Inductor / Triton-Ascend | 28.743 | 0.88× | 1.006 | 0.99× |
| pointwise/add_n1025 | Inductor / TileLang / Ascend | 22.995 | 1.10× | 1.050 | 0.95× |
| pointwise/add_n1025 | Inductor / TileLang / PTO | 21.492 | 1.17× | 0.998 | 1.00× |
| pointwise/add_n1048576 | torch.compile / eager | 22.809 | 1.00× | 4.327 | 1.00× |
| pointwise/add_n1048576 | Inductor / Triton-Ascend | 41.231 | 0.55× | 4.854 | 0.89× |
| pointwise/add_n1048576 | Inductor / TileLang / Ascend | 22.719 | 1.00× | 4.186 | 1.03× |
| pointwise/add_n1048576 | Inductor / TileLang / PTO | 21.382 | 1.07× | 4.033 | 1.07× |
| pointwise/sub_n1024 | torch.compile / eager | 22.479 | 1.00× | 0.993 | 1.00× |
| pointwise/sub_n1024 | Inductor / Triton-Ascend | 28.653 | 0.78× | 1.034 | 0.96× |
| pointwise/sub_n1024 | Inductor / TileLang / Ascend | 20.346 | 1.10× | 1.074 | 0.92× |
| pointwise/sub_n1024 | Inductor / TileLang / PTO | 28.453 | 0.79× | 0.997 | 1.00× |
| pointwise/sub_n1025 | torch.compile / eager | 19.890 | 1.00× | 1.000 | 1.00× |
| pointwise/sub_n1025 | Inductor / Triton-Ascend | 27.621 | 0.72× | 0.998 | 1.00× |
| pointwise/sub_n1025 | Inductor / TileLang / Ascend | 20.791 | 0.96× | 1.022 | 0.98× |
| pointwise/sub_n1025 | Inductor / TileLang / PTO | 25.298 | 0.79× | 1.062 | 0.94× |
| pointwise/sub_n1048576 | torch.compile / eager | 24.512 | 1.00× | 4.307 | 1.00× |
| pointwise/sub_n1048576 | Inductor / Triton-Ascend | 25.699 | 0.95× | 4.878 | 0.88× |
| pointwise/sub_n1048576 | Inductor / TileLang / Ascend | 32.338 | 0.76× | 4.058 | 1.06× |
| pointwise/sub_n1048576 | Inductor / TileLang / PTO | 22.754 | 1.08× | 3.983 | 1.08× |
| pointwise/mul_n1024 | torch.compile / eager | 22.178 | 1.00× | 1.021 | 1.00× |
| pointwise/mul_n1024 | Inductor / Triton-Ascend | 28.533 | 0.78× | 1.012 | 1.01× |
| pointwise/mul_n1024 | Inductor / TileLang / Ascend | 20.331 | 1.09× | 1.018 | 1.00× |
| pointwise/mul_n1024 | Inductor / TileLang / PTO | 22.319 | 0.99× | 1.011 | 1.01× |
| pointwise/mul_n1025 | torch.compile / eager | 21.873 | 1.00× | 1.022 | 1.00× |
| pointwise/mul_n1025 | Inductor / Triton-Ascend | 29.294 | 0.75× | 1.055 | 0.97× |
| pointwise/mul_n1025 | Inductor / TileLang / Ascend | 20.571 | 1.06× | 1.027 | 1.00× |
| pointwise/mul_n1025 | Inductor / TileLang / PTO | 22.113 | 0.99× | 1.029 | 0.99× |
| pointwise/mul_n1048576 | torch.compile / eager | 26.535 | 1.00× | 4.253 | 1.00× |
| pointwise/mul_n1048576 | Inductor / Triton-Ascend | 32.078 | 0.83× | 4.982 | 0.85× |
| pointwise/mul_n1048576 | Inductor / TileLang / Ascend | 23.070 | 1.15× | 3.887 | 1.09× |
| pointwise/mul_n1048576 | Inductor / TileLang / PTO | 30.821 | 0.86× | 4.007 | 1.06× |
| pointwise/relu_n1024 | torch.compile / eager | 18.207 | 1.00× | 0.863 | 1.00× |
| pointwise/relu_n1024 | Inductor / Triton-Ascend | 24.391 | 0.75× | 0.988 | 0.87× |
| pointwise/relu_n1024 | Inductor / TileLang / Ascend | 21.256 | 0.86× | 0.955 | 0.90× |
| pointwise/relu_n1024 | Inductor / TileLang / PTO | 20.276 | 0.90× | 1.025 | 0.84× |
| pointwise/relu_n1025 | torch.compile / eager | 16.090 | 1.00× | 0.921 | 1.00× |
| pointwise/relu_n1025 | Inductor / Triton-Ascend | 28.908 | 0.56× | 1.021 | 0.90× |
| pointwise/relu_n1025 | Inductor / TileLang / Ascend | 22.599 | 0.71× | 1.006 | 0.92× |
| pointwise/relu_n1025 | Inductor / TileLang / PTO | 22.378 | 0.72× | 1.023 | 0.90× |
| pointwise/relu_n1048576 | torch.compile / eager | 20.731 | 1.00× | 3.555 | 1.00× |
| pointwise/relu_n1048576 | Inductor / Triton-Ascend | 27.922 | 0.74× | 4.103 | 0.87× |
| pointwise/relu_n1048576 | Inductor / TileLang / Ascend | 25.659 | 0.81× | 3.823 | 0.93× |
| pointwise/relu_n1048576 | Inductor / TileLang / PTO | 21.006 | 0.99× | 4.167 | 0.85× |
| pointwise/chain_n1024 | torch.compile / eager | 25.834 | 1.00× | 3.411 | 1.00× |
| pointwise/chain_n1024 | Inductor / Triton-Ascend | 26.180 | 0.99× | 1.042 | 3.27× |
| pointwise/chain_n1024 | Inductor / TileLang / Ascend | 20.986 | 1.23× | 1.019 | 3.35× |
| pointwise/chain_n1024 | Inductor / TileLang / PTO | 27.381 | 0.94× | 0.988 | 3.45× |
| pointwise/chain_n1025 | torch.compile / eager | 23.590 | 1.00× | 3.469 | 1.00× |
| pointwise/chain_n1025 | Inductor / Triton-Ascend | 28.743 | 0.82× | 1.022 | 3.39× |
| pointwise/chain_n1025 | Inductor / TileLang / Ascend | 20.270 | 1.16× | 1.064 | 3.26× |
| pointwise/chain_n1025 | Inductor / TileLang / PTO | 22.163 | 1.06× | 1.040 | 3.34× |
| pointwise/chain_n1048576 | torch.compile / eager | 28.944 | 1.00× | 11.559 | 1.00× |
| pointwise/chain_n1048576 | Inductor / Triton-Ascend | 29.133 | 0.99× | 4.894 | 2.36× |
| pointwise/chain_n1048576 | Inductor / TileLang / Ascend | 21.367 | 1.35× | 4.183 | 2.76× |
| pointwise/chain_n1048576 | Inductor / TileLang / PTO | 21.317 | 1.36× | 4.206 | 2.75× |
| pointwise/add_relu_n1024 | torch.compile / eager | 22.714 | 1.00× | 2.079 | 1.00× |
| pointwise/add_relu_n1024 | Inductor / Triton-Ascend | 27.101 | 0.84× | 0.991 | 2.10× |
| pointwise/add_relu_n1024 | Inductor / TileLang / Ascend | 20.761 | 1.09× | 0.985 | 2.11× |
| pointwise/add_relu_n1024 | Inductor / TileLang / PTO | 23.826 | 0.95× | 0.995 | 2.09× |
| pointwise/bias_chain_2x3x65 | torch.compile / eager | 33.861 | 1.00× | 4.132 | 1.00× |
| pointwise/bias_chain_2x3x65 | Inductor / Triton-Ascend | 25.303 | 1.34× | 1.186 | 3.48× |
| pointwise/bias_chain_2x3x65 | Inductor / TileLang / Ascend | 20.215 | 1.68× | 1.347 | 3.07× |
| pointwise/bias_chain_2x3x65 | Inductor / TileLang / PTO | 21.512 | 1.57× | 1.254 | 3.30× |
| pointwise/fusion_bias_2x3x65 | torch.compile / eager | 31.432 | 1.00× | 4.126 | 1.00× |
| pointwise/fusion_bias_2x3x65 | Inductor / Triton-Ascend | 25.994 | 1.21× | 1.300 | 3.18× |
| pointwise/fusion_bias_2x3x65 | Inductor / TileLang / Ascend | 36.004 | 0.87× | 1.286 | 3.21× |
| pointwise/fusion_bias_2x3x65 | Inductor / TileLang / PTO | 21.532 | 1.46× | 1.339 | 3.08× |
| pointwise/fusion_n1048576 | torch.compile / eager | 35.363 | 1.00× | 11.174 | 1.00× |
| pointwise/fusion_n1048576 | Inductor / Triton-Ascend | 32.038 | 1.10× | 5.002 | 2.23× |
| pointwise/fusion_n1048576 | Inductor / TileLang / Ascend | 22.154 | 1.60× | 4.191 | 2.67× |
| pointwise/fusion_n1048576 | Inductor / TileLang / PTO | 21.908 | 1.61× | 4.015 | 2.78× |
| pointwise/fusion_outputs_n1025 | torch.compile / eager | 33.120 | 1.00× | 3.267 | 1.00× |
| pointwise/fusion_outputs_n1025 | Inductor / Triton-Ascend | 27.161 | 1.22× | 1.103 | 2.96× |
| pointwise/fusion_outputs_n1025 | Inductor / TileLang / Ascend | 24.988 | 1.33× | 1.148 | 2.85× |
| pointwise/fusion_outputs_n1025 | Inductor / TileLang / PTO | 22.859 | 1.45× | 1.154 | 2.83× |
