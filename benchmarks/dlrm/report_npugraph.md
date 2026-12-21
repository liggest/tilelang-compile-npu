# NPU benchmark — dlrm · ACLGraph

Device 3 (visible as 0) · Ascend950PR_957b

torch 2.14.0+cpu · torch-npu 2.14.0 · triton-ascend 3.6.0.post2 · tilelang 0.1.16 · ptoas 0.76 · cann-cann 0.2.1 · CANN 9.2.0

Seed 42 · Warmup ≥ 200 ms · 30 end-to-end samples · 10 profiled forwards per case and backend.

Speedup is eager time / backend time. End-to-end includes NPU synchronization.

Host measures time until the call returns. Replays per call are checked separately on two inputs.

| Case | Backend | End-to-end median (µs) | E2E speedup | Kernel sum (µs) | Kernel speedup | Host median (µs) | Replays/call |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dlrm/dot-b256 | torch.compile / eager | 125.197 | 1.00× | 81.928 | 1.00× | 98.368 | 0 |
| dlrm/dot-b256 | torch.compile / npugraph_ex | 279.925 | 0.45× | 85.464 | 0.96× | 123.725 | 1 |
| dlrm/dot-b256 | Inductor / Triton-Ascend + ACLGraph | 272.354 | 0.46× | 84.630 | 0.97× | 128.898 | 1 |
| dlrm/dot-b256 | Inductor / TileLang / Ascend + ACLGraph | 262.569 | 0.48× | 67.222 | 1.22× | 119.130 | 1 |
| dlrm/dot-b256 | Inductor / TileLang / PTO + ACLGraph | 273.901 | 0.46× | 67.263 | 1.22× | 130.556 | 1 |
| dlrm/cat-b256 | torch.compile / eager | 123.826 | 1.00× | 72.374 | 1.00× | 85.659 | 0 |
| dlrm/cat-b256 | torch.compile / npugraph_ex | 286.540 | 0.43× | 77.779 | 0.93× | 129.505 | 1 |
| dlrm/cat-b256 | Inductor / Triton-Ascend + ACLGraph | 288.818 | 0.43× | 80.211 | 0.90× | 146.370 | 1 |
| dlrm/cat-b256 | Inductor / TileLang / Ascend + ACLGraph | 287.292 | 0.43× | 61.035 | 1.19× | 146.059 | 1 |
| dlrm/cat-b256 | Inductor / TileLang / PTO + ACLGraph | 280.295 | 0.44× | 61.074 | 1.19× | 137.020 | 1 |

[Operator groups and pipeline timings](op_analysis_npugraph.md)
