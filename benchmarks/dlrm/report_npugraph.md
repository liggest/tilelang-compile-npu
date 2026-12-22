# NPU benchmark — dlrm · ACLGraph

Device 4 (visible as 0) · Ascend950PR_957b

torch 2.14.0+cpu · torch-npu 2.14.0 · triton-ascend 3.6.0.post2 · tilelang 0.1.16 · ptoas 0.76 · cann-cann 0.2.1 · CANN 9.2.0

Seed 42 · Warmup ≥ 200 ms · 30 end-to-end samples · 10 profiled forwards per case and backend.

Speedup is eager time / backend time. End-to-end includes NPU synchronization.

Host measures time until the call returns. Replays per call are checked separately on two inputs.

| Case | Backend | End-to-end median (µs) | E2E speedup | Kernel sum (µs) | Kernel speedup | Host median (µs) | Replays/call |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dlrm/dot-b256 | torch.compile / eager | 172.995 | 1.00× | 86.176 | 1.00× | 147.196 | 0 |
| dlrm/dot-b256 | torch.compile / npugraph_ex | 307.471 | 0.56× | 99.928 | 0.86× | 142.243 | 1 |
| dlrm/dot-b256 | Inductor / Triton-Ascend + ACLGraph | 283.886 | 0.61× | 99.104 | 0.87× | 129.500 | 1 |
| dlrm/dot-b256 | Inductor / TileLang / Ascend + ACLGraph | 301.102 | 0.57× | 62.751 | 1.37× | 145.493 | 1 |
| dlrm/dot-b256 | Inductor / TileLang / PTO + ACLGraph | 340.966 | 0.51× | 61.475 | 1.40× | 192.434 | 1 |
| dlrm/cat-b256 | torch.compile / eager | 153.466 | 1.00× | 76.313 | 1.00× | 121.412 | 0 |
| dlrm/cat-b256 | torch.compile / npugraph_ex | 287.226 | 0.53× | 91.069 | 0.84× | 123.566 | 1 |
| dlrm/cat-b256 | Inductor / Triton-Ascend + ACLGraph | 272.664 | 0.56× | 94.268 | 0.81× | 117.982 | 1 |
| dlrm/cat-b256 | Inductor / TileLang / Ascend + ACLGraph | 302.419 | 0.51× | 57.639 | 1.32× | 145.939 | 1 |
| dlrm/cat-b256 | Inductor / TileLang / PTO + ACLGraph | 288.313 | 0.53× | 54.509 | 1.40× | 139.430 | 1 |

[Operator groups and pipeline timings](op_analysis_npugraph.md)
