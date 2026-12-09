# NPU benchmark — pointwise

Device 6 · Ascend950PR_957b

torch 2.14.0+cpu · torch-npu 2.14.0 · triton-ascend 3.6.0.post2 · tilelang 0.1.16 · ptoas 0.76 · cann-9.2.0

Seed 42 · Warmup ≥ 200 ms · 30 end-to-end samples · 10 profiled forwards per case and backend.

Both metrics are in µs per model call. Speedup is eager time / backend time.

| Case | Backend | End-to-end median (µs) | E2E speedup | Kernel sum (µs) | Kernel speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| pointwise/add_n1024 | torch.compile / eager | 30.055 | 1.00× | 1.002 | 1.00× |
| pointwise/add_n1024 | Inductor / Triton-Ascend | 46.194 | 0.65× | 0.988 | 1.01× |
| pointwise/add_n1024 | Inductor / TileLang / Ascend | 24.677 | 1.22× | 1.000 | 1.00× |
| pointwise/add_n1024 | Inductor / TileLang / PTO | 25.047 | 1.20× | 0.993 | 1.01× |
| pointwise/add_n1025 | torch.compile / eager | 30.060 | 1.00× | 1.050 | 1.00× |
| pointwise/add_n1025 | Inductor / Triton-Ascend | 31.337 | 0.96× | 1.020 | 1.03× |
| pointwise/add_n1025 | Inductor / TileLang / Ascend | 24.282 | 1.24× | 1.048 | 1.00× |
| pointwise/add_n1025 | Inductor / TileLang / PTO | 23.501 | 1.28× | 1.026 | 1.02× |
| pointwise/add_n1048576 | torch.compile / eager | 35.278 | 1.00× | 4.288 | 1.00× |
| pointwise/add_n1048576 | Inductor / Triton-Ascend | 30.370 | 1.16× | 4.797 | 0.89× |
| pointwise/add_n1048576 | Inductor / TileLang / Ascend | 24.276 | 1.45× | 4.238 | 1.01× |
| pointwise/add_n1048576 | Inductor / TileLang / PTO | 21.877 | 1.61× | 4.024 | 1.07× |
| pointwise/sub_n1024 | torch.compile / eager | 36.565 | 1.00× | 1.005 | 1.00× |
| pointwise/sub_n1024 | Inductor / Triton-Ascend | 31.803 | 1.15× | 1.013 | 0.99× |
| pointwise/sub_n1024 | Inductor / TileLang / Ascend | 20.295 | 1.80× | 0.983 | 1.02× |
| pointwise/sub_n1024 | Inductor / TileLang / PTO | 23.700 | 1.54× | 1.058 | 0.95× |
| pointwise/sub_n1025 | torch.compile / eager | 32.969 | 1.00× | 1.020 | 1.00× |
| pointwise/sub_n1025 | Inductor / Triton-Ascend | 29.995 | 1.10× | 1.025 | 1.00× |
| pointwise/sub_n1025 | Inductor / TileLang / Ascend | 23.755 | 1.39× | 1.028 | 0.99× |
| pointwise/sub_n1025 | Inductor / TileLang / PTO | 24.136 | 1.37× | 1.029 | 0.99× |
| pointwise/sub_n1048576 | torch.compile / eager | 32.213 | 1.00× | 4.298 | 1.00× |
| pointwise/sub_n1048576 | Inductor / Triton-Ascend | 44.827 | 0.72× | 4.703 | 0.91× |
| pointwise/sub_n1048576 | Inductor / TileLang / Ascend | 22.814 | 1.41× | 3.843 | 1.12× |
| pointwise/sub_n1048576 | Inductor / TileLang / PTO | 24.477 | 1.32× | 4.021 | 1.07× |
| pointwise/mul_n1024 | torch.compile / eager | 33.079 | 1.00× | 1.007 | 1.00× |
| pointwise/mul_n1024 | Inductor / Triton-Ascend | 54.216 | 0.61× | 0.984 | 1.02× |
| pointwise/mul_n1024 | Inductor / TileLang / Ascend | 23.190 | 1.43× | 0.969 | 1.04× |
| pointwise/mul_n1024 | Inductor / TileLang / PTO | 22.218 | 1.49× | 1.027 | 0.98× |
| pointwise/mul_n1025 | torch.compile / eager | 32.599 | 1.00× | 1.006 | 1.00× |
| pointwise/mul_n1025 | Inductor / Triton-Ascend | 37.206 | 0.88× | 1.045 | 0.96× |
| pointwise/mul_n1025 | Inductor / TileLang / Ascend | 23.270 | 1.40× | 1.028 | 0.98× |
| pointwise/mul_n1025 | Inductor / TileLang / PTO | 26.389 | 1.24× | 1.067 | 0.94× |
| pointwise/mul_n1048576 | torch.compile / eager | 27.521 | 1.00× | 4.286 | 1.00× |
| pointwise/mul_n1048576 | Inductor / Triton-Ascend | 38.908 | 0.71× | 4.829 | 0.89× |
| pointwise/mul_n1048576 | Inductor / TileLang / Ascend | 23.550 | 1.17× | 3.924 | 1.09× |
| pointwise/mul_n1048576 | Inductor / TileLang / PTO | 22.118 | 1.24× | 4.040 | 1.06× |
| pointwise/relu_n1024 | torch.compile / eager | 32.774 | 1.00× | 0.807 | 1.00× |
| pointwise/relu_n1024 | Inductor / Triton-Ascend | 26.956 | 1.22× | 0.980 | 0.82× |
| pointwise/relu_n1024 | Inductor / TileLang / Ascend | 21.578 | 1.52× | 0.947 | 0.85× |
| pointwise/relu_n1024 | Inductor / TileLang / PTO | 21.983 | 1.49× | 0.984 | 0.82× |
| pointwise/relu_n1025 | torch.compile / eager | 30.666 | 1.00× | 0.922 | 1.00× |
| pointwise/relu_n1025 | Inductor / Triton-Ascend | 39.329 | 0.78× | 0.960 | 0.96× |
| pointwise/relu_n1025 | Inductor / TileLang / Ascend | 35.343 | 0.87× | 1.032 | 0.89× |
| pointwise/relu_n1025 | Inductor / TileLang / PTO | 23.465 | 1.31× | 1.025 | 0.90× |
| pointwise/relu_n1048576 | torch.compile / eager | 30.321 | 1.00× | 3.588 | 1.00× |
| pointwise/relu_n1048576 | Inductor / Triton-Ascend | 27.336 | 1.11× | 3.168 | 1.13× |
| pointwise/relu_n1048576 | Inductor / TileLang / Ascend | 22.654 | 1.34× | 4.062 | 0.88× |
| pointwise/relu_n1048576 | Inductor / TileLang / PTO | 23.360 | 1.30× | 3.927 | 0.91× |
| pointwise/chain_n1024 | torch.compile / eager | 41.302 | 1.00× | 3.509 | 1.00× |
| pointwise/chain_n1024 | Inductor / Triton-Ascend | 44.186 | 0.93× | 0.985 | 3.56× |
| pointwise/chain_n1024 | Inductor / TileLang / Ascend | 24.657 | 1.68× | 1.024 | 3.43× |
| pointwise/chain_n1024 | Inductor / TileLang / PTO | 23.831 | 1.73× | 1.054 | 3.33× |
| pointwise/chain_n1025 | torch.compile / eager | 39.229 | 1.00× | 3.486 | 1.00× |
| pointwise/chain_n1025 | Inductor / Triton-Ascend | 39.960 | 0.98× | 1.016 | 3.43× |
| pointwise/chain_n1025 | Inductor / TileLang / Ascend | 21.837 | 1.80× | 1.024 | 3.40× |
| pointwise/chain_n1025 | Inductor / TileLang / PTO | 21.758 | 1.80× | 1.041 | 3.35× |
| pointwise/chain_n1048576 | torch.compile / eager | 48.528 | 1.00× | 11.631 | 1.00× |
| pointwise/chain_n1048576 | Inductor / Triton-Ascend | 38.117 | 1.27× | 4.966 | 2.34× |
| pointwise/chain_n1048576 | Inductor / TileLang / Ascend | 23.425 | 2.07× | 3.958 | 2.94× |
| pointwise/chain_n1048576 | Inductor / TileLang / PTO | 24.507 | 1.98× | 4.186 | 2.78× |
| pointwise/bias_chain_2x3x65 | torch.compile / eager | 49.104 | 1.00× | 4.126 | 1.00× |
| pointwise/bias_chain_2x3x65 | Inductor / Triton-Ascend | 33.495 | 1.47× | 1.186 | 3.48× |
| pointwise/bias_chain_2x3x65 | Inductor / TileLang / Ascend | 25.213 | 1.95× | 1.344 | 3.07× |
| pointwise/bias_chain_2x3x65 | Inductor / TileLang / PTO | 24.592 | 2.00× | 1.161 | 3.55× |
| pointwise/fusion_bias_2x3x65 | torch.compile / eager | 40.686 | 1.00× | 4.131 | 1.00× |
| pointwise/fusion_bias_2x3x65 | Inductor / Triton-Ascend | 34.607 | 1.18× | 1.343 | 3.08× |
| pointwise/fusion_bias_2x3x65 | Inductor / TileLang / Ascend | 24.156 | 1.68× | 1.273 | 3.25× |
| pointwise/fusion_bias_2x3x65 | Inductor / TileLang / PTO | 25.087 | 1.62× | 1.328 | 3.11× |
| pointwise/fusion_n1048576 | torch.compile / eager | 45.699 | 1.00× | 11.228 | 1.00× |
| pointwise/fusion_n1048576 | Inductor / Triton-Ascend | 36.325 | 1.26× | 4.993 | 2.25× |
| pointwise/fusion_n1048576 | Inductor / TileLang / Ascend | 24.727 | 1.85× | 4.388 | 2.56× |
| pointwise/fusion_n1048576 | Inductor / TileLang / PTO | 24.818 | 1.84× | 4.406 | 2.55× |
| pointwise/fusion_outputs_n1025 | torch.compile / eager | 38.197 | 1.00× | 3.251 | 1.00× |
| pointwise/fusion_outputs_n1025 | Inductor / Triton-Ascend | 35.623 | 1.07× | 1.118 | 2.91× |
| pointwise/fusion_outputs_n1025 | Inductor / TileLang / Ascend | 38.829 | 0.98× | 1.140 | 2.85× |
| pointwise/fusion_outputs_n1025 | Inductor / TileLang / PTO | 22.614 | 1.69× | 1.138 | 2.86× |
