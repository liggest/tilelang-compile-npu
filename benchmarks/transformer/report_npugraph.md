# NPU benchmark — transformer · ACLGraph

Device 0 · Ascend950PR_957b

torch 2.14.0+cpu · torch-npu 2.14.0 · triton-ascend 3.6.0.post2 · tilelang 0.1.16 · ptoas 0.76 · cann-cann 0.2.1 · CANN 9.2.0

Seed 42 · Warmup ≥ 200 ms · 200 end-to-end samples · 20 profiled forwards per case and backend.

Speedup is eager time / backend time. End-to-end includes NPU synchronization.

Host measures time until the call returns. Replays per call are checked separately on two inputs.

Standalone `npugraph_ex` uses `sync=True` for native attention without dropout.

| Case | Backend | End-to-end median (µs) | E2E speedup | Kernel sum (µs) | Kernel speedup | Host median (µs) | Replays/call |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| transformer/clip-vit-b32 | torch.compile / eager | 298.904 | 1.00× | 104.466 | 1.00× | 273.836 | 0 |
| transformer/clip-vit-b32 | torch.compile / npugraph_ex | 265.704 | 1.12× | 99.030 | 1.05× | 109.590 | 1 |
| transformer/clip-vit-b32 | Inductor / Triton-Ascend + ACLGraph | error | — | — | — | — | — |
| transformer/clip-vit-b32 | Inductor / TileLang / Ascend + ACLGraph | 255.028 | 1.17× | 71.176 | 1.47× | 113.926 | 1 |
| transformer/clip-vit-b32 | Inductor / TileLang / PTO + ACLGraph | 239.229 | 1.25× | 71.366 | 1.46× | 96.325 | 1 |
| transformer/qwen3-0_6b-prefill | torch.compile / eager | 486.295 | 1.00× | 327.617 | 1.00× | 249.815 | 0 |
| transformer/qwen3-0_6b-prefill | torch.compile / npugraph_ex | 444.738 | 1.09× | 322.968 | 1.01× | 140.185 | 1 |
| transformer/qwen3-0_6b-prefill | Inductor / Triton-Ascend + ACLGraph | error | — | — | — | — | — |
| transformer/qwen3-0_6b-prefill | Inductor / TileLang / Ascend + ACLGraph | 383.591 | 1.27× | 251.542 | 1.30× | 140.771 | 1 |
| transformer/qwen3-0_6b-prefill | Inductor / TileLang / PTO + ACLGraph | 376.120 | 1.29× | 244.986 | 1.34× | 139.359 | 1 |
| transformer/qwen3-0_6b-prefill-bf16 | torch.compile / eager | 269.314 | 1.00× | 181.585 | 1.00× | 210.260 | 0 |
| transformer/qwen3-0_6b-prefill-bf16 | torch.compile / npugraph_ex | 325.769 | 0.83× | 168.173 | 1.08× | 163.866 | 1 |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / Triton-Ascend + ACLGraph | error | — | — | — | — | — |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / TileLang / Ascend + ACLGraph | 255.779 | 1.05× | 80.386 | 2.26× | 112.224 | 1 |
| transformer/qwen3-0_6b-prefill-bf16 | Inductor / TileLang / PTO + ACLGraph | 275.328 | 0.98× | 83.533 | 2.17× | 131.648 | 1 |

## Errors

- transformer/clip-vit-b32 / triton — RuntimeError: capture_end:../torch_npu/csrc/core/npu/NPUGraph.cpp:371 NPU function error: endCaptureErr, error code is 107025
- transformer/qwen3-0_6b-prefill / triton — RuntimeError: capture_end:../torch_npu/csrc/core/npu/NPUGraph.cpp:371 NPU function error: endCaptureErr, error code is 107025
- transformer/qwen3-0_6b-prefill-bf16 / triton — AssertionError: Output leaf 0: Tensor-likes are not equal!

[Operator tables](op_table_npugraph.md) · [Operator groups and pipeline timings](op_analysis_npugraph.md)
