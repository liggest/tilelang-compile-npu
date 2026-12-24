# 算子组与流水线分析 · dlrm · ACLGraph

[ACLGraph 性能报告](report_npugraph.md)

主报告列对应本次 ACLGraph 性能测量。诊断列和下方各组来自另一次带标记和流水线计数的采集。任务序列按 kernel 名称和核类型逐条核对，即使一致，两次耗时也会有差异。

总耗时按每次 forward 累加全部设备任务，包含未匹配任务。加速比 = 同一轮采集的 Eager 耗时 / 后端耗时，Δ = 后端 − Eager。流水线可并发，各单元耗时不能相加推算设备耗时。

每组列出原始算子、模块或源码位置。FX 节点名用于区分图中的调用实例，可能与源码变量名不同。

— 表示不适用或基准项，N/A 表示缺少数据。归属不全时仅列已匹配部分，不计算差值和加速比。

## dlrm/dot-b256

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 主报告任务数 | 主报告耗时 (µs) | 主报告加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 20 | 80.771 | 1.00× | 20 | 87.653 | 1.00× | 一致 |
| npugraph_ex | 22 | 85.564 | 0.94× | 22 | 92.847 | 0.94× | 一致 |
| Triton | 24 | 84.251 | 0.96× | 24 | 92.258 | 0.95× | 一致 |
| Ascend | 12 | 31.542 | 2.56× | 12 | 35.551 | 2.47× | 一致 |
| PTO | 12 | 31.108 | 2.60× | 12 | 35.292 | 2.48× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 200/200 | 100.0% | ok |
| npugraph_ex | 220/220 | 100.0% | ok |
| Triton | 240/240 | 100.0% | ok |
| Ascend | 120/120 | 100.0% | ok |
| PTO | 120/120 | 100.0% | ok |

- npugraph_ex · 图输入拷贝 9.589 µs/次，计入总耗时，单独统计。
- Triton · 图输入拷贝 10.089 µs/次，计入总耗时，单独统计。
- Ascend · 图输入拷贝 9.722 µs/次，计入总耗时，单独统计。
- PTO · 图输入拷贝 9.729 µs/次，计入总耗时，单独统计。

### Group 01 · Linear + ReLU

- Linear · 模块 `bot_l.0` · FX 节点 `input_1` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.1` · FX 节点 `input_2` · `dlrm_model.py:91`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.204 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceRelu_Relu_Relu` | 2 | 3.944 | -0.259 | 1.07× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 3.845 | -0.359 | 1.09× |
| Ascend | `tl_mm_add_relu_72cac383_kernel` | 1 | 2.026 | -2.177 | 2.07× |
| PTO | `tl_mm_add_relu_14f3704f_kernel` | 1 | 1.985 | -2.218 | 2.12× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.112 | — | 0.612 | — | 0.043 | — | 0.347 | — | 0.002 | — | 1.503 | — |
| npugraph_ex | 0.113 | +0.001 | 0.492 | -0.120 | 0.043 | 0.000 | 0.260 | -0.087 | 0.002 | 0.000 | 1.089 | -0.414 |
| Triton | 0.115 | +0.002 | 0.421 | -0.191 | 0.040 | -0.004 | 0.267 | -0.080 | 0.002 | 0.000 | 1.092 | -0.411 |
| Ascend | 0.153 | +0.041 | 0.062 | -0.549 | 0.057 | +0.014 | 0.256 | -0.091 | 0.002 | 0.000 | 0.354 | -1.149 |
| PTO | 0.150 | +0.037 | 0.062 | -0.550 | 0.054 | +0.010 | 0.252 | -0.095 | 0.002 | 0.000 | 0.364 | -1.138 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.052 | — | 0.184 | — | 0.296 | — | 0.843 | — |
| npugraph_ex | 0.054 | +0.002 | 0.185 | 0.000 | 0.147 | -0.149 | 0.322 | -0.521 |
| Triton | 0.065 | +0.013 | 0.260 | +0.075 | 0.160 | -0.136 | 0.368 | -0.475 |
| Ascend | 0.057 | +0.005 | 0.100 | -0.084 | 0.161 | -0.135 | 0.238 | -0.605 |
| PTO | 0.048 | -0.004 | 0.101 | -0.083 | 0.162 | -0.134 | 0.259 | -0.584 |

### Group 02 · Linear + ReLU

- Linear · 模块 `bot_l.2` · FX 节点 `input_3` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.3` · FX 节点 `input_4` · `dlrm_model.py:91`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.891 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceRelu_Relu_Relu` | 2 | 4.652 | -0.239 | 1.05× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 4.414 | -0.477 | 1.11× |
| Ascend | `tl_mm_add_relu_2ceee1a7_kernel` | 1 | 2.225 | -2.666 | 2.20× |
| PTO | `tl_mm_add_relu_b788097e_kernel` | 1 | 2.245 | -2.646 | 2.18× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.225 | — | 0.945 | — | 0.071 | — | 0.419 | — | 0.002 | — | 1.679 | — |
| npugraph_ex | 0.228 | +0.003 | 0.812 | -0.133 | 0.072 | +0.001 | 0.400 | -0.019 | 0.002 | 0.000 | 1.191 | -0.487 |
| Triton | 0.217 | -0.008 | 0.787 | -0.158 | 0.068 | -0.003 | 0.383 | -0.036 | 0.002 | 0.000 | 1.145 | -0.533 |
| Ascend | 0.402 | +0.176 | 0.058 | -0.888 | 0.114 | +0.043 | 0.333 | -0.086 | 0.002 | 0.000 | 0.323 | -1.356 |
| PTO | 0.405 | +0.180 | 0.059 | -0.886 | 0.114 | +0.042 | 0.337 | -0.082 | 0.002 | 0.000 | 0.328 | -1.350 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.047 | — | 0.572 | — | 0.334 | — | 0.719 | — |
| npugraph_ex | 0.052 | +0.004 | 0.642 | +0.070 | 0.333 | -0.002 | 0.407 | -0.312 |
| Triton | 0.061 | +0.014 | 0.649 | +0.078 | 0.314 | -0.020 | 0.351 | -0.368 |
| Ascend | 0.046 | -0.001 | 0.098 | -0.474 | 0.233 | -0.101 | 0.239 | -0.480 |
| PTO | 0.039 | -0.008 | 0.098 | -0.473 | 0.233 | -0.101 | 0.262 | -0.457 |

### Group 03 · Linear + ReLU + cat + getitem + cat

- Linear · 模块 `bot_l.4` · FX 节点 `input_5` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.5` · FX 节点 `input_6` · `dlrm_model.py:91`
- cat · FX 节点 `cat` · `dlrm_model.py:85` · `t = torch.cat([x] + ly, dim=1).view(batch_size, -1, self.sparse_feature_size)`
- getitem · FX 节点 `zflat` · `dlrm_model.py:87` · `zflat = z[:, self.li, self.lj]`
- cat · FX 节点 `z_1` · `dlrm_model.py:88` · `return torch.cat([x, zflat], dim=1)`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu`<br>`aclnnCat_ConcatD_ConcatD` × 2<br>`aclnnIndex_IndexAiCore_Index` | 5 | 13.748 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceRelu_Relu_Relu`<br>`aclnnCat_ConcatD_ConcatD` × 2<br>`aclnnIndex_IndexAiCore_Index` | 5 | 12.120 | -1.628 | 1.13× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_cat_index_relu_1`<br>`triton_poi_fused_addmm_cat_relu_2` × 4<br>`triton_poi_fused_index_3` | 7 | 11.483 | -2.265 | 1.20× |
| Ascend | `tl_mm_add_relu_b8e7d468_kernel`<br>`aclnnCat_ConcatD_ConcatD`<br>`tl_gather_concat_55e59b49_kernel` | 3 | 9.553 | -4.195 | 1.44× |
| PTO | `tl_mm_add_relu_2d15da14_kernel`<br>`aclnnCat_ConcatD_ConcatD`<br>`tl_gather_concat_0ef7bae7_kernel` | 3 | 9.386 | -4.362 | 1.46× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.214 | — | 0.778 | — | 0.048 | — | 0.341 | — | 0.001 | — | 1.427 | — |
| npugraph_ex | 0.219 | +0.005 | 0.756 | -0.023 | 0.049 | +0.001 | 0.297 | -0.044 | 0.002 | +0.001 | 1.096 | -0.331 |
| Triton | 0.222 | +0.008 | 0.770 | -0.008 | 0.049 | +0.001 | 0.291 | -0.050 | 0.002 | +0.001 | 1.106 | -0.322 |
| Ascend | 0.231 | +0.016 | 0.054 | -0.724 | 0.093 | +0.045 | 0.294 | -0.047 | 0.002 | +0.001 | 0.263 | -1.164 |
| PTO | 0.225 | +0.011 | 0.054 | -0.725 | 0.089 | +0.041 | 0.291 | -0.050 | 0.002 | +0.001 | 0.260 | -1.168 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.748 | — | 2.551 | — | 1.646 | — | 4.542 | — |
| npugraph_ex | 1.870 | +0.121 | 1.679 | -0.871 | 1.680 | +0.034 | 3.896 | -0.646 |
| Triton | 1.262 | -0.486 | 1.481 | -1.070 | 1.789 | +0.144 | 2.354 | -2.187 |
| Ascend | 3.309 | +1.561 | 0.839 | -1.711 | 1.310 | -0.336 | 1.593 | -2.949 |
| PTO | 3.042 | +1.293 | 0.851 | -1.700 | 1.314 | -0.332 | 1.596 | -2.946 |

### Group 04 · EmbeddingBag + EmbeddingBag + EmbeddingBag + EmbeddingBag

- EmbeddingBag · 模块 `emb_l.0` · FX 节点 `embedding_bag` · `dlrm_model.py:92`
- EmbeddingBag · 模块 `emb_l.1` · FX 节点 `embedding_bag_1` · `dlrm_model.py:92`
- EmbeddingBag · 模块 `emb_l.2` · FX 节点 `embedding_bag_2` · `dlrm_model.py:92`
- EmbeddingBag · 模块 `emb_l.3` · FX 节点 `embedding_bag_3` · `dlrm_model.py:92`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` × 4 | 4 | 48.459 | — | — |
| npugraph_ex | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` × 4 | 4 | 48.122 | -0.337 | 1.01× |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` × 4 | 4 | 47.920 | -0.538 | 1.01× |
| Ascend | `tl_embedding_bag_d0872320_kernel` | 1 | 3.479 | -44.980 | 13.93× |
| PTO | `tl_embedding_bag_5b0c6ce0_kernel` | 1 | 3.392 | -45.067 | 14.29× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 35.175 | — | 4.292 | — | 0.028 | — | 8.461 | — |
| npugraph_ex | 37.090 | +1.915 | 2.287 | -2.005 | 0.031 | +0.003 | 7.599 | -0.862 |
| Triton | 36.918 | +1.743 | 2.208 | -2.085 | 0.031 | +0.002 | 7.647 | -0.814 |
| Ascend | 2.642 | -32.533 | 0.006 | -4.286 | 0.003 | -0.025 | 0.293 | -8.168 |
| PTO | 2.563 | -32.613 | 0.006 | -4.286 | 0.003 | -0.025 | 0.284 | -8.177 |

### Group 05 · view

- view · FX 节点 `t` · `dlrm_model.py:85` · `t = torch.cat([x] + ly, dim=1).view(batch_size, -1, self.sparse_feature_size)`

无设备任务。

### Group 06 · transpose

- transpose · FX 节点 `transpose` · `dlrm_model.py:86` · `z = torch.bmm(t, t.transpose(1, 2))`

无设备任务。

### Group 07 · bmm

- bmm · FX 节点 `z` · `dlrm_model.py:86` · `z = torch.bmm(t, t.transpose(1, 2))`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnBatchMatMul_BatchMatMulV3Nd_BatchMatMulV3` | 1 | 3.461 | — | — |
| npugraph_ex | `aclnnBatchMatMul_BatchMatMulV3Nd_BatchMatMulV3` | 1 | 3.138 | -0.323 | 1.10× |
| Triton | `aclnnBatchMatMul_BatchMatMulV3Nd_BatchMatMulV3` | 1 | 3.115 | -0.346 | 1.11× |
| Ascend | `tl_bmm_7e83a55b_kernel` | 1 | 2.458 | -1.003 | 1.41× |
| PTO | `tl_bmm_f508400c_kernel` | 1 | 2.563 | -0.898 | 1.35× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.440 | — | 0.486 | — | 0.138 | — | 0.568 | — | 0.002 | — | 1.997 | — |
| npugraph_ex | 0.419 | -0.021 | 0.483 | -0.003 | 0.141 | +0.003 | 0.464 | -0.104 | 0.002 | 0.000 | 1.496 | -0.501 |
| Triton | 0.413 | -0.027 | 0.476 | -0.010 | 0.143 | +0.005 | 0.334 | -0.234 | 0.002 | 0.000 | 1.469 | -0.528 |
| Ascend | 0.666 | +0.226 | 0.939 | +0.452 | 0.248 | +0.110 | 0.824 | +0.256 | 0.002 | 0.000 | 0.305 | -1.692 |
| PTO | 0.713 | +0.273 | 1.007 | +0.521 | 0.270 | +0.132 | 0.878 | +0.310 | 0.002 | 0.000 | 0.417 | -1.580 |

### Group 08 · Linear + ReLU

- Linear · 模块 `top_l.0` · FX 节点 `input_7` · `dlrm_model.py:94`
- ReLU · 模块 `top_l.1` · FX 节点 `input_8` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.726 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceRelu_Relu_Relu` | 2 | 4.459 | -0.267 | 1.06× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 4.413 | -0.312 | 1.07× |
| Ascend | `tl_mm_add_relu_1df5eb05_kernel` | 1 | 2.073 | -2.653 | 2.28× |
| PTO | `tl_mm_add_relu_ae59b540_kernel` | 1 | 2.066 | -2.660 | 2.29× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.134 | — | 0.786 | — | 0.049 | — | 0.327 | — | 0.002 | — | 1.643 | — |
| npugraph_ex | 0.137 | +0.003 | 0.631 | -0.155 | 0.050 | +0.001 | 0.319 | -0.008 | 0.002 | 0.000 | 1.185 | -0.458 |
| Triton | 0.134 | 0.000 | 0.646 | -0.140 | 0.047 | -0.002 | 0.334 | +0.007 | 0.002 | 0.000 | 1.186 | -0.457 |
| Ascend | 0.220 | +0.086 | 0.061 | -0.724 | 0.077 | +0.028 | 0.280 | -0.047 | 0.002 | 0.000 | 0.348 | -1.296 |
| PTO | 0.222 | +0.088 | 0.063 | -0.723 | 0.075 | +0.027 | 0.282 | -0.044 | 0.002 | 0.000 | 0.350 | -1.293 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.049 | — | 0.613 | — | 0.287 | — | 0.734 | — |
| npugraph_ex | 0.050 | +0.001 | 0.624 | +0.011 | 0.329 | +0.043 | 0.383 | -0.351 |
| Triton | 0.069 | +0.019 | 0.710 | +0.097 | 0.335 | +0.048 | 0.406 | -0.328 |
| Ascend | 0.051 | +0.002 | 0.102 | -0.510 | 0.227 | -0.060 | 0.233 | -0.501 |
| PTO | 0.046 | -0.003 | 0.103 | -0.510 | 0.225 | -0.061 | 0.270 | -0.464 |

### Group 09 · Linear + ReLU

- Linear · 模块 `top_l.2` · FX 节点 `input_9` · `dlrm_model.py:94`
- ReLU · 模块 `top_l.3` · FX 节点 `input_10` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.050 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceRelu_Relu_Relu` | 2 | 3.312 | -0.738 | 1.22× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_4` | 2 | 3.651 | -0.399 | 1.11× |
| Ascend | `tl_mm_add_relu_75f6d7df_kernel` | 1 | 1.958 | -2.092 | 2.07× |
| PTO | `tl_mm_add_relu_614e2003_kernel` | 1 | 1.978 | -2.072 | 2.05× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.213 | — | 0.849 | — | 0.060 | — | 0.291 | — | 0.002 | — | 1.387 | — |
| npugraph_ex | 0.227 | +0.014 | 0.846 | -0.003 | 0.063 | +0.004 | 0.295 | +0.004 | 0.002 | 0.000 | 1.137 | -0.250 |
| Triton | 0.223 | +0.009 | 0.828 | -0.021 | 0.061 | +0.002 | 0.287 | -0.004 | 0.002 | 0.000 | 1.135 | -0.252 |
| Ascend | 0.375 | +0.162 | 0.054 | -0.796 | 0.107 | +0.048 | 0.306 | +0.015 | 0.002 | 0.000 | 0.255 | -1.132 |
| PTO | 0.378 | +0.165 | 0.055 | -0.794 | 0.106 | +0.047 | 0.309 | +0.018 | 0.002 | 0.000 | 0.264 | -1.123 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.053 | — | 0.190 | — | 0.275 | — | 0.732 | — |
| npugraph_ex | 0.056 | +0.003 | 0.199 | +0.009 | 0.163 | -0.112 | 0.371 | -0.360 |
| Triton | 0.065 | +0.012 | 0.223 | +0.033 | 0.136 | -0.140 | 0.315 | -0.417 |
| Ascend | 0.045 | -0.008 | 0.102 | -0.088 | 0.226 | -0.049 | 0.201 | -0.531 |
| PTO | 0.038 | -0.015 | 0.100 | -0.090 | 0.229 | -0.047 | 0.218 | -0.514 |

### Group 10 · Linear + Sigmoid

- Linear · 模块 `top_l.4` · FX 节点 `input_11` · `dlrm_model.py:94`
- Sigmoid · 模块 `top_l.5` · FX 节点 `input_12` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnSigmoid_SigmoidAiCore_Sigmoid` | 2 | 4.114 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceSigmoid_SigmoidAiCore_Sigmoid` | 2 | 3.511 | -0.603 | 1.17× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_sigmoid_5` | 2 | 3.327 | -0.788 | 1.24× |
| Ascend | `tl_mm_add_sigmoid_ad9723a6_kernel` | 1 | 2.058 | -2.056 | 2.00× |
| PTO | `tl_mm_add_sigmoid_f7fd13e4_kernel` | 1 | 1.948 | -2.167 | 2.11× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.151 | — | 0.522 | — | 0.039 | — | 0.229 | — | 0.002 | — | 1.478 | — |
| npugraph_ex | 0.152 | +0.001 | 0.495 | -0.026 | 0.039 | 0.000 | 0.207 | -0.022 | 0.002 | 0.000 | 1.174 | -0.304 |
| Triton | 0.155 | +0.004 | 0.491 | -0.030 | 0.038 | -0.001 | 0.208 | -0.021 | 0.002 | 0.000 | 1.176 | -0.302 |
| Ascend | 0.167 | +0.016 | 0.060 | -0.462 | 0.051 | +0.012 | 0.267 | +0.038 | 0.002 | 0.000 | 0.253 | -1.224 |
| PTO | 0.159 | +0.008 | 0.058 | -0.464 | 0.046 | +0.007 | 0.256 | +0.027 | 0.002 | 0.000 | 0.246 | -1.231 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.062 | — | 0.506 | — | 0.085 | — | 0.709 | — |
| npugraph_ex | 0.063 | +0.001 | 0.393 | -0.113 | 0.244 | +0.158 | 0.494 | -0.215 |
| Triton | 0.070 | +0.008 | 0.254 | -0.252 | 0.102 | +0.017 | 0.349 | -0.360 |
| Ascend | 0.311 | +0.249 | 0.097 | -0.409 | 0.142 | +0.057 | 0.285 | -0.424 |
| PTO | 0.319 | +0.257 | 0.102 | -0.404 | 0.137 | +0.052 | 0.278 | -0.431 |

## dlrm/cat-b256

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 主报告任务数 | 主报告耗时 (µs) | 主报告加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 17 | 72.227 | 1.00× | 17 | 77.797 | 1.00× | 一致 |
| npugraph_ex | 19 | 77.825 | 0.93× | 19 | 84.210 | 0.92× | 一致 |
| Triton | 22 | 79.939 | 0.90× | 22 | 87.200 | 0.89× | 一致 |
| Ascend | 10 | 25.677 | 2.81× | 10 | 29.245 | 2.66× | 一致 |
| PTO | 10 | 25.511 | 2.83× | 10 | 28.885 | 2.69× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 170/170 | 100.0% | ok |
| npugraph_ex | 190/190 | 100.0% | ok |
| Triton | 220/220 | 100.0% | ok |
| Ascend | 100/100 | 100.0% | ok |
| PTO | 100/100 | 100.0% | ok |

- npugraph_ex · 图输入拷贝 9.641 µs/次，计入总耗时，单独统计。
- Triton · 图输入拷贝 10.030 µs/次，计入总耗时，单独统计。
- Ascend · 图输入拷贝 9.896 µs/次，计入总耗时，单独统计。
- PTO · 图输入拷贝 9.866 µs/次，计入总耗时，单独统计。

### Group 01 · Linear + ReLU

- Linear · 模块 `bot_l.0` · FX 节点 `input_1` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.1` · FX 节点 `input_2` · `dlrm_model.py:91`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.057 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceRelu_Relu_Relu` | 2 | 3.800 | -0.257 | 1.07× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 3.858 | -0.199 | 1.05× |
| Ascend | `tl_mm_add_relu_72cac383_kernel` | 1 | 2.000 | -2.057 | 2.03× |
| PTO | `tl_mm_add_relu_14f3704f_kernel` | 1 | 2.002 | -2.056 | 2.03× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.112 | — | 0.587 | — | 0.043 | — | 0.340 | — | 0.002 | — | 1.495 | — |
| npugraph_ex | 0.113 | 0.000 | 0.371 | -0.216 | 0.043 | 0.000 | 0.265 | -0.075 | 0.002 | 0.000 | 1.077 | -0.418 |
| Triton | 0.108 | -0.004 | 0.550 | -0.037 | 0.037 | -0.006 | 0.259 | -0.081 | 0.001 | -0.001 | 1.033 | -0.462 |
| Ascend | 0.153 | +0.041 | 0.063 | -0.524 | 0.057 | +0.013 | 0.253 | -0.086 | 0.002 | 0.000 | 0.365 | -1.130 |
| PTO | 0.151 | +0.038 | 0.062 | -0.524 | 0.055 | +0.012 | 0.255 | -0.084 | 0.002 | 0.000 | 0.354 | -1.140 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.052 | — | 0.187 | — | 0.362 | — | 0.753 | — |
| npugraph_ex | 0.053 | +0.001 | 0.184 | -0.004 | 0.147 | -0.215 | 0.321 | -0.433 |
| Triton | 0.066 | +0.014 | 0.259 | +0.072 | 0.158 | -0.204 | 0.370 | -0.383 |
| Ascend | 0.054 | +0.002 | 0.098 | -0.089 | 0.181 | -0.180 | 0.228 | -0.525 |
| PTO | 0.045 | -0.007 | 0.099 | -0.088 | 0.178 | -0.183 | 0.257 | -0.497 |

### Group 02 · Linear + ReLU

- Linear · 模块 `bot_l.2` · FX 节点 `input_3` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.3` · FX 节点 `input_4` · `dlrm_model.py:91`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.880 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceRelu_Relu_Relu` | 2 | 4.662 | -0.218 | 1.05× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 4.408 | -0.472 | 1.11× |
| Ascend | `tl_mm_add_relu_2ceee1a7_kernel` | 1 | 2.197 | -2.683 | 2.22× |
| PTO | `tl_mm_add_relu_b788097e_kernel` | 1 | 2.237 | -2.643 | 2.18× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.223 | — | 0.932 | — | 0.071 | — | 0.418 | — | 0.002 | — | 1.623 | — |
| npugraph_ex | 0.225 | +0.002 | 0.828 | -0.105 | 0.071 | +0.001 | 0.393 | -0.025 | 0.002 | 0.000 | 1.183 | -0.440 |
| Triton | 0.215 | -0.008 | 0.788 | -0.145 | 0.067 | -0.003 | 0.376 | -0.042 | 0.002 | 0.000 | 1.127 | -0.496 |
| Ascend | 0.400 | +0.178 | 0.057 | -0.875 | 0.114 | +0.044 | 0.330 | -0.088 | 0.002 | 0.000 | 0.331 | -1.292 |
| PTO | 0.398 | +0.175 | 0.058 | -0.874 | 0.111 | +0.041 | 0.332 | -0.086 | 0.002 | 0.000 | 0.334 | -1.289 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.048 | — | 0.593 | — | 0.332 | — | 0.790 | — |
| npugraph_ex | 0.053 | +0.005 | 0.653 | +0.060 | 0.337 | +0.005 | 0.418 | -0.372 |
| Triton | 0.062 | +0.014 | 0.652 | +0.059 | 0.314 | -0.018 | 0.352 | -0.438 |
| Ascend | 0.046 | -0.002 | 0.103 | -0.490 | 0.148 | -0.183 | 0.239 | -0.550 |
| PTO | 0.040 | -0.008 | 0.102 | -0.491 | 0.148 | -0.184 | 0.261 | -0.528 |

### Group 03 · Linear + ReLU + cat

- Linear · 模块 `bot_l.4` · FX 节点 `input_5` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.5` · FX 节点 `input_6` · `dlrm_model.py:91`
- cat · FX 节点 `z` · `dlrm_model.py:83` · `return torch.cat([x] + ly, dim=1)`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu`<br>`aclnnCat_ConcatD_ConcatD` | 3 | 7.351 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceRelu_Relu_Relu`<br>`aclnnCat_ConcatD_ConcatD` | 3 | 6.604 | -0.747 | 1.11× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_1`<br>`triton_poi_fused_addmm_cat_relu_2` × 4 | 6 | 9.368 | +2.017 | 0.78× |
| Ascend | `tl_mm_add_relu_b8e7d468_kernel`<br>`aclnnCat_ConcatD_ConcatD` | 2 | 5.161 | -2.190 | 1.42× |
| PTO | `tl_mm_add_relu_2d15da14_kernel`<br>`aclnnCat_ConcatD_ConcatD` | 2 | 5.042 | -2.309 | 1.46× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.222 | — | 0.713 | — | 0.050 | — | 0.336 | — | 0.002 | — | 1.478 | — |
| npugraph_ex | 0.219 | -0.003 | 0.757 | +0.045 | 0.049 | -0.001 | 0.298 | -0.038 | 0.002 | 0.000 | 1.102 | -0.376 |
| Triton | 0.221 | -0.001 | 0.779 | +0.067 | 0.048 | -0.001 | 0.302 | -0.034 | 0.002 | 0.000 | 1.103 | -0.375 |
| Ascend | 0.227 | +0.005 | 0.053 | -0.659 | 0.092 | +0.042 | 0.295 | -0.042 | 0.002 | 0.000 | 0.233 | -1.245 |
| PTO | 0.227 | +0.005 | 0.054 | -0.659 | 0.089 | +0.040 | 0.291 | -0.045 | 0.002 | 0.000 | 0.233 | -1.246 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.048 | — | 1.224 | — | 1.278 | — | 1.853 | — |
| npugraph_ex | 0.059 | +0.010 | 0.959 | -0.264 | 1.295 | +0.017 | 1.563 | -0.289 |
| Triton | 0.063 | +0.015 | 1.552 | +0.329 | 1.724 | +0.445 | 1.871 | +0.018 |
| Ascend | 0.046 | -0.002 | 0.865 | -0.358 | 1.235 | -0.044 | 1.372 | -0.481 |
| PTO | 0.038 | -0.010 | 0.838 | -0.386 | 1.217 | -0.062 | 1.409 | -0.443 |

### Group 04 · EmbeddingBag + EmbeddingBag + EmbeddingBag + EmbeddingBag

- EmbeddingBag · 模块 `emb_l.0` · FX 节点 `embedding_bag` · `dlrm_model.py:92`
- EmbeddingBag · 模块 `emb_l.1` · FX 节点 `embedding_bag_1` · `dlrm_model.py:92`
- EmbeddingBag · 模块 `emb_l.2` · FX 节点 `embedding_bag_2` · `dlrm_model.py:92`
- EmbeddingBag · 模块 `emb_l.3` · FX 节点 `embedding_bag_3` · `dlrm_model.py:92`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` × 4 | 4 | 48.471 | — | — |
| npugraph_ex | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` × 4 | 4 | 48.159 | -0.312 | 1.01× |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` × 4 | 4 | 48.074 | -0.397 | 1.01× |
| Ascend | `tl_embedding_bag_d0872320_kernel` | 1 | 3.563 | -44.907 | 13.60× |
| PTO | `tl_embedding_bag_5b0c6ce0_kernel` | 1 | 3.389 | -45.081 | 14.30× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 35.020 | — | 4.392 | — | 0.028 | — | 8.579 | — |
| npugraph_ex | 37.105 | +2.085 | 2.259 | -2.133 | 0.031 | +0.003 | 7.613 | -0.966 |
| Triton | 37.014 | +1.993 | 2.215 | -2.177 | 0.031 | +0.003 | 7.630 | -0.948 |
| Ascend | 2.713 | -32.307 | 0.006 | -4.386 | 0.003 | -0.025 | 0.301 | -8.277 |
| PTO | 2.573 | -32.447 | 0.006 | -4.386 | 0.003 | -0.025 | 0.284 | -8.295 |

### Group 05 · Linear + ReLU

- Linear · 模块 `top_l.0` · FX 节点 `input_7` · `dlrm_model.py:94`
- ReLU · 模块 `top_l.1` · FX 节点 `input_8` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 5.060 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceRelu_Relu_Relu` | 2 | 4.492 | -0.569 | 1.13× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 4.486 | -0.575 | 1.13× |
| Ascend | `tl_mm_add_relu_2c682b1b_kernel` | 1 | 2.448 | -2.612 | 2.07× |
| PTO | `tl_mm_add_relu_0667e412_kernel` | 1 | 2.362 | -2.698 | 2.14× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.251 | — | 1.144 | — | 0.079 | — | 0.601 | — | 0.002 | — | 1.622 | — |
| npugraph_ex | 0.264 | +0.014 | 1.237 | +0.093 | 0.083 | +0.004 | 0.644 | +0.043 | 0.002 | 0.000 | 1.287 | -0.334 |
| Triton | 0.254 | +0.003 | 1.242 | +0.098 | 0.079 | 0.000 | 0.628 | +0.027 | 0.002 | 0.000 | 1.236 | -0.385 |
| Ascend | 0.571 | +0.320 | 0.054 | -1.090 | 0.265 | +0.186 | 0.934 | +0.333 | 0.002 | 0.000 | 0.312 | -1.310 |
| PTO | 0.565 | +0.315 | 0.055 | -1.089 | 0.264 | +0.185 | 0.920 | +0.319 | 0.002 | 0.000 | 0.316 | -1.306 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.048 | — | 0.594 | — | 0.291 | — | 0.788 | — |
| npugraph_ex | 0.052 | +0.003 | 0.637 | +0.043 | 0.331 | +0.039 | 0.410 | -0.378 |
| Triton | 0.069 | +0.021 | 0.717 | +0.122 | 0.337 | +0.046 | 0.404 | -0.384 |
| Ascend | 0.045 | -0.003 | 0.099 | -0.496 | 0.167 | -0.124 | 0.248 | -0.540 |
| PTO | 0.038 | -0.010 | 0.098 | -0.497 | 0.168 | -0.123 | 0.275 | -0.513 |

### Group 06 · Linear + ReLU

- Linear · 模块 `top_l.2` · FX 节点 `input_9` · `dlrm_model.py:94`
- ReLU · 模块 `top_l.3` · FX 节点 `input_10` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.074 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceRelu_Relu_Relu` | 2 | 3.281 | -0.792 | 1.24× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_3` | 2 | 3.654 | -0.419 | 1.11× |
| Ascend | `tl_mm_add_relu_75f6d7df_kernel` | 1 | 1.942 | -2.132 | 2.10× |
| PTO | `tl_mm_add_relu_614e2003_kernel` | 1 | 1.975 | -2.099 | 2.06× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.214 | — | 0.812 | — | 0.060 | — | 0.293 | — | 0.002 | — | 1.449 | — |
| npugraph_ex | 0.222 | +0.007 | 0.823 | +0.010 | 0.062 | +0.002 | 0.273 | -0.020 | 0.002 | +0.001 | 1.098 | -0.351 |
| Triton | 0.224 | +0.010 | 0.800 | -0.012 | 0.062 | +0.002 | 0.273 | -0.020 | 0.002 | +0.001 | 1.125 | -0.324 |
| Ascend | 0.371 | +0.156 | 0.053 | -0.759 | 0.106 | +0.046 | 0.311 | +0.018 | 0.002 | +0.001 | 0.263 | -1.186 |
| PTO | 0.377 | +0.163 | 0.055 | -0.757 | 0.106 | +0.046 | 0.318 | +0.025 | 0.002 | +0.001 | 0.253 | -1.196 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.054 | — | 0.191 | — | 0.262 | — | 0.700 | — |
| npugraph_ex | 0.059 | +0.005 | 0.205 | +0.014 | 0.166 | -0.097 | 0.380 | -0.319 |
| Triton | 0.067 | +0.013 | 0.238 | +0.047 | 0.144 | -0.118 | 0.381 | -0.319 |
| Ascend | 0.045 | -0.009 | 0.108 | -0.083 | 0.164 | -0.098 | 0.196 | -0.504 |
| PTO | 0.038 | -0.016 | 0.107 | -0.084 | 0.164 | -0.098 | 0.220 | -0.480 |

### Group 07 · Linear + Sigmoid

- Linear · 模块 `top_l.4` · FX 节点 `input_11` · `dlrm_model.py:94`
- Sigmoid · 模块 `top_l.5` · FX 节点 `input_12` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnSigmoid_SigmoidAiCore_Sigmoid` | 2 | 3.905 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceSigmoid_SigmoidAiCore_Sigmoid` | 2 | 3.572 | -0.333 | 1.09× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_sigmoid_4` | 2 | 3.322 | -0.583 | 1.18× |
| Ascend | `tl_mm_add_sigmoid_ad9723a6_kernel` | 1 | 2.038 | -1.867 | 1.92× |
| PTO | `tl_mm_add_sigmoid_f7fd13e4_kernel` | 1 | 2.013 | -1.892 | 1.94× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.152 | — | 0.498 | — | 0.039 | — | 0.219 | — | 0.002 | — | 1.482 | — |
| npugraph_ex | 0.158 | +0.005 | 0.524 | +0.026 | 0.040 | +0.001 | 0.216 | -0.002 | 0.002 | 0.000 | 1.196 | -0.286 |
| Triton | 0.155 | +0.003 | 0.515 | +0.018 | 0.038 | -0.001 | 0.208 | -0.011 | 0.002 | 0.000 | 1.198 | -0.284 |
| Ascend | 0.167 | +0.014 | 0.059 | -0.438 | 0.050 | +0.011 | 0.263 | +0.044 | 0.002 | 0.000 | 0.248 | -1.234 |
| PTO | 0.166 | +0.013 | 0.060 | -0.437 | 0.048 | +0.009 | 0.264 | +0.045 | 0.002 | 0.000 | 0.283 | -1.200 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.064 | — | 0.554 | — | 0.100 | — | 0.633 | — |
| npugraph_ex | 0.063 | -0.001 | 0.406 | -0.148 | 0.245 | +0.144 | 0.484 | -0.149 |
| Triton | 0.074 | +0.010 | 0.241 | -0.313 | 0.095 | -0.005 | 0.366 | -0.267 |
| Ascend | 0.317 | +0.253 | 0.102 | -0.452 | 0.140 | +0.040 | 0.291 | -0.343 |
| PTO | 0.307 | +0.243 | 0.100 | -0.454 | 0.141 | +0.040 | 0.276 | -0.358 |
