# NPU benchmark — dlrm · ACLGraph

Device 0 · Ascend950PR_957b

torch 2.14.0+cpu · torch-npu 2.14.0 · triton-ascend 3.6.0.post2 · tilelang 0.1.16 · ptoas 0.76 · cann-cann 0.2.1 · CANN 9.2.0

Seed 42 · Warmup ≥ 200 ms · 30 end-to-end samples · 10 profiled forwards per case and backend.

Speedup is eager time / backend time. End-to-end includes NPU synchronization.

Host measures time until the call returns. Replays per call are checked separately on two inputs.

| Case | Backend | End-to-end median (µs) | E2E speedup | Kernel sum (µs) | Kernel speedup | Host median (µs) | Replays/call |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dlrm/dot-b256 | torch.compile / eager | 171.447 | 1.00× | 80.771 | 1.00× | 161.172 | 0 |
| dlrm/dot-b256 | torch.compile / npugraph_ex | 428.723 | 0.40× | 85.564 | 0.94× | 311.362 | 1 |
| dlrm/dot-b256 | Inductor / Triton-Ascend + ACLGraph | 276.875 | 0.62× | 84.251 | 0.96× | 134.927 | 1 |
| dlrm/dot-b256 | Inductor / TileLang / Ascend + ACLGraph | 252.138 | 0.68× | 31.542 | 2.56× | 109.679 | 1 |
| dlrm/dot-b256 | Inductor / TileLang / PTO + ACLGraph | 267.511 | 0.64× | 31.108 | 2.60× | 126.535 | 1 |
| dlrm/cat-b256 | torch.compile / eager | 127.216 | 1.00× | 72.227 | 1.00× | 114.648 | 0 |
| dlrm/cat-b256 | torch.compile / npugraph_ex | 319.700 | 0.40× | 77.825 | 0.93× | 167.642 | 1 |
| dlrm/cat-b256 | Inductor / Triton-Ascend + ACLGraph | 263.630 | 0.48× | 79.939 | 0.90× | 122.915 | 1 |
| dlrm/cat-b256 | Inductor / TileLang / Ascend + ACLGraph | 260.856 | 0.49× | 25.677 | 2.81× | 119.960 | 1 |
| dlrm/cat-b256 | Inductor / TileLang / PTO + ACLGraph | 260.035 | 0.49× | 25.511 | 2.83× | 119.219 | 1 |

[Operator groups and pipeline timings](op_analysis_npugraph.md)
