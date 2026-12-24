# 算子组与流水线分析

[常规性能报告](report.md)

常规列来自主报告。诊断列和下方各组来自另一次带标记和流水线计数的采集。任务序列按 kernel 名称和核类型逐条核对，即使一致，两次耗时也会有差异。

总耗时按每次 forward 累加全部设备任务，包含未匹配任务。加速比 = 同一轮采集的 Eager 耗时 / 后端耗时，Δ = 后端 − Eager。流水线可并发，各单元耗时不能相加推算设备耗时。

每组列出原始算子、模块或源码位置。FX 节点名用于区分图中的调用实例，可能与源码变量名不同。

— 表示不适用或基准项，N/A 表示缺少数据。归属不全时仅列已匹配部分，不计算差值和加速比。

## dlrm/dot-b256

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 常规任务数 | 常规耗时 (µs) | 常规加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 20 | 81.384 | 1.00× | 20 | 87.656 | 1.00× | 一致 |
| Triton | 22 | 78.871 | 1.03× | 22 | 85.075 | 1.03× | 一致 |
| Ascend | 10 | 22.848 | 3.56× | 10 | 26.387 | 3.32× | 一致 |
| PTO | 10 | 22.919 | 3.55× | 10 | 26.591 | 3.30× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 200/200 | 100.0% | ok |
| Triton | 220/220 | 100.0% | ok |
| Ascend | 100/100 | 100.0% | ok |
| PTO | 100/100 | 100.0% | ok |

### Group 01 · Linear + ReLU

- Linear · 模块 `bot_l.0` · FX 节点 `input_1` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.1` · FX 节点 `input_2` · `dlrm_model.py:91`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.193 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 3.969 | -0.225 | 1.06× |
| Ascend | `tl_mm_add_relu_72cac383_kernel` | 1 | 2.252 | -1.941 | 1.86× |
| PTO | `tl_mm_add_relu_14f3704f_kernel` | 1 | 2.466 | -1.727 | 1.70× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.112 | — | 0.615 | — | 0.043 | — | 0.352 | — | 0.002 | — | 1.498 | — |
| Triton | 0.114 | +0.002 | 0.570 | -0.044 | 0.040 | -0.003 | 0.362 | +0.010 | 0.002 | 0.000 | 1.565 | +0.067 |
| Ascend | 0.157 | +0.045 | 0.064 | -0.551 | 0.058 | +0.015 | 0.310 | -0.042 | 0.002 | 0.000 | 0.725 | -0.773 |
| PTO | 0.164 | +0.052 | 0.068 | -0.547 | 0.059 | +0.015 | 0.309 | -0.043 | 0.002 | 0.000 | 0.920 | -0.578 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.052 | — | 0.188 | — | 0.299 | — | 0.832 | — |
| Triton | 0.069 | +0.017 | 0.287 | +0.099 | 0.167 | -0.132 | 0.704 | -0.128 |
| Ascend | 0.051 | -0.001 | 0.110 | -0.078 | 0.199 | -0.100 | 0.445 | -0.387 |
| PTO | 0.043 | -0.009 | 0.108 | -0.080 | 0.198 | -0.101 | 0.608 | -0.224 |

### Group 02 · Linear + ReLU

- Linear · 模块 `bot_l.2` · FX 节点 `input_3` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.3` · FX 节点 `input_4` · `dlrm_model.py:91`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.807 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 4.867 | +0.059 | 0.99× |
| Ascend | `tl_mm_add_relu_2ceee1a7_kernel` | 1 | 2.342 | -2.465 | 2.05× |
| PTO | `tl_mm_add_relu_b788097e_kernel` | 1 | 2.347 | -2.460 | 2.05× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.223 | — | 0.933 | — | 0.071 | — | 0.408 | — | 0.002 | — | 1.621 | — |
| Triton | 0.225 | +0.002 | 0.958 | +0.025 | 0.071 | 0.000 | 0.412 | +0.004 | 0.002 | 0.000 | 1.710 | +0.089 |
| Ascend | 0.418 | +0.195 | 0.060 | -0.873 | 0.119 | +0.048 | 0.395 | -0.014 | 0.002 | 0.000 | 0.657 | -0.964 |
| PTO | 0.411 | +0.188 | 0.060 | -0.873 | 0.115 | +0.044 | 0.387 | -0.021 | 0.002 | 0.000 | 0.659 | -0.962 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.047 | — | 0.568 | — | 0.332 | — | 0.734 | — |
| Triton | 0.062 | +0.015 | 0.665 | +0.096 | 0.307 | -0.025 | 0.635 | -0.099 |
| Ascend | 0.045 | -0.002 | 0.112 | -0.457 | 0.124 | -0.208 | 0.435 | -0.299 |
| PTO | 0.038 | -0.009 | 0.110 | -0.458 | 0.123 | -0.209 | 0.487 | -0.247 |

### Group 03 · Linear + ReLU + cat + getitem + cat

- Linear · 模块 `bot_l.4` · FX 节点 `input_5` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.5` · FX 节点 `input_6` · `dlrm_model.py:91`
- cat · FX 节点 `cat` · `dlrm_model.py:85` · `t = torch.cat([x] + ly, dim=1).view(batch_size, -1, self.sparse_feature_size)`
- getitem · FX 节点 `zflat` · `dlrm_model.py:87` · `zflat = z[:, self.li, self.lj]`
- cat · FX 节点 `z_1` · `dlrm_model.py:88` · `return torch.cat([x, zflat], dim=1)`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu`<br>`aclnnCat_ConcatD_ConcatD` × 2<br>`aclnnIndex_IndexAiCore_Index` | 5 | 13.607 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_cat_index_relu_1`<br>`triton_poi_fused_addmm_cat_relu_2` × 4<br>`triton_poi_fused_index_3` | 7 | 12.493 | -1.114 | 1.09× |
| Ascend | `tl_mm_add_relu_b8e7d468_kernel`<br>`aclnnCat_ConcatD_ConcatD`<br>`tl_gather_concat_55e59b49_kernel` | 3 | 9.656 | -3.951 | 1.41× |
| PTO | `tl_mm_add_relu_2d15da14_kernel`<br>`aclnnCat_ConcatD_ConcatD`<br>`tl_gather_concat_0ef7bae7_kernel` | 3 | 9.646 | -3.961 | 1.41× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.216 | — | 0.773 | — | 0.048 | — | 0.335 | — | 0.002 | — | 1.465 | — |
| Triton | 0.221 | +0.005 | 0.674 | -0.099 | 0.049 | +0.001 | 0.350 | +0.016 | 0.002 | 0.000 | 1.548 | +0.083 |
| Ascend | 0.226 | +0.010 | 0.053 | -0.720 | 0.091 | +0.043 | 0.346 | +0.011 | 0.002 | 0.000 | 0.470 | -0.995 |
| PTO | 0.228 | +0.012 | 0.054 | -0.719 | 0.090 | +0.042 | 0.348 | +0.013 | 0.002 | 0.000 | 0.503 | -0.962 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.743 | — | 2.441 | — | 1.623 | — | 4.541 | — |
| Triton | 1.188 | -0.555 | 1.435 | -1.006 | 1.770 | +0.148 | 3.797 | -0.744 |
| Ascend | 2.893 | +1.150 | 1.159 | -1.282 | 1.201 | -0.422 | 2.836 | -1.705 |
| PTO | 2.867 | +1.123 | 1.192 | -1.249 | 1.192 | -0.430 | 2.890 | -1.651 |

### Group 04 · EmbeddingBag + EmbeddingBag + EmbeddingBag + EmbeddingBag

- EmbeddingBag · 模块 `emb_l.0` · FX 节点 `embedding_bag` · `dlrm_model.py:92`
- EmbeddingBag · 模块 `emb_l.1` · FX 节点 `embedding_bag_1` · `dlrm_model.py:92`
- EmbeddingBag · 模块 `emb_l.2` · FX 节点 `embedding_bag_2` · `dlrm_model.py:92`
- EmbeddingBag · 模块 `emb_l.3` · FX 节点 `embedding_bag_3` · `dlrm_model.py:92`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` × 4 | 4 | 48.609 | — | — |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` × 4 | 4 | 48.201 | -0.408 | 1.01× |
| Ascend | `tl_embedding_bag_d0872320_kernel` | 1 | 3.447 | -45.163 | 14.10× |
| PTO | `tl_embedding_bag_5b0c6ce0_kernel` | 1 | 3.356 | -45.253 | 14.48× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 35.254 | — | 4.288 | — | 0.028 | — | 8.542 | — |
| Triton | 35.284 | +0.030 | 4.328 | +0.040 | 0.028 | 0.000 | 8.111 | -0.431 |
| Ascend | 2.568 | -32.686 | 0.006 | -4.282 | 0.003 | -0.025 | 0.590 | -7.952 |
| PTO | 2.475 | -32.779 | 0.006 | -4.282 | 0.003 | -0.025 | 0.601 | -7.941 |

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
| Eager | `aclnnBatchMatMul_BatchMatMulV3Nd_BatchMatMulV3` | 1 | 3.480 | — | — |
| Triton | `aclnnBatchMatMul_BatchMatMulV3Nd_BatchMatMulV3` | 1 | 3.200 | -0.280 | 1.09× |
| Ascend | `tl_bmm_7e83a55b_kernel` | 1 | 2.477 | -1.003 | 1.41× |
| PTO | `tl_bmm_f508400c_kernel` | 1 | 2.545 | -0.935 | 1.37× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.443 | — | 0.483 | — | 0.139 | — | 0.587 | — | 0.002 | — | 2.000 | — |
| Triton | 0.442 | -0.001 | 0.542 | +0.059 | 0.140 | +0.001 | 0.356 | -0.231 | 0.002 | 0.000 | 1.879 | -0.121 |
| Ascend | 0.642 | +0.200 | 0.961 | +0.477 | 0.261 | +0.122 | 0.808 | +0.221 | 0.002 | 0.000 | 0.763 | -1.237 |
| PTO | 0.643 | +0.200 | 0.992 | +0.509 | 0.266 | +0.128 | 0.836 | +0.249 | 0.002 | 0.000 | 0.864 | -1.136 |

### Group 08 · Linear + ReLU

- Linear · 模块 `top_l.0` · FX 节点 `input_7` · `dlrm_model.py:94`
- ReLU · 模块 `top_l.1` · FX 节点 `input_8` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.700 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 4.564 | -0.136 | 1.03× |
| Ascend | `tl_mm_add_relu_1df5eb05_kernel` | 1 | 2.106 | -2.593 | 2.23× |
| PTO | `tl_mm_add_relu_ae59b540_kernel` | 1 | 2.216 | -2.483 | 2.12× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.134 | — | 0.799 | — | 0.048 | — | 0.337 | — | 0.002 | — | 1.645 | — |
| Triton | 0.136 | +0.002 | 0.784 | -0.015 | 0.048 | -0.001 | 0.358 | +0.022 | 0.002 | 0.000 | 1.558 | -0.087 |
| Ascend | 0.224 | +0.091 | 0.062 | -0.736 | 0.078 | +0.029 | 0.339 | +0.003 | 0.002 | 0.000 | 0.662 | -0.983 |
| PTO | 0.227 | +0.093 | 0.064 | -0.735 | 0.077 | +0.029 | 0.342 | +0.005 | 0.002 | 0.000 | 0.712 | -0.932 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.049 | — | 0.608 | — | 0.283 | — | 0.727 | — |
| Triton | 0.063 | +0.014 | 0.666 | +0.058 | 0.312 | +0.029 | 0.655 | -0.073 |
| Ascend | 0.046 | -0.002 | 0.120 | -0.488 | 0.238 | -0.045 | 0.433 | -0.294 |
| PTO | 0.042 | -0.007 | 0.114 | -0.494 | 0.236 | -0.047 | 0.494 | -0.233 |

### Group 09 · Linear + ReLU

- Linear · 模块 `top_l.2` · FX 节点 `input_9` · `dlrm_model.py:94`
- ReLU · 模块 `top_l.3` · FX 节点 `input_10` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.090 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_4` | 2 | 3.974 | -0.116 | 1.03× |
| Ascend | `tl_mm_add_relu_75f6d7df_kernel` | 1 | 2.105 | -1.986 | 1.94× |
| PTO | `tl_mm_add_relu_614e2003_kernel` | 1 | 2.020 | -2.070 | 2.03× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.213 | — | 0.833 | — | 0.060 | — | 0.291 | — | 0.002 | — | 1.426 | — |
| Triton | 0.213 | 0.000 | 0.794 | -0.039 | 0.059 | -0.001 | 0.293 | +0.003 | 0.002 | 0.000 | 1.353 | -0.073 |
| Ascend | 0.375 | +0.161 | 0.054 | -0.779 | 0.107 | +0.047 | 0.384 | +0.094 | 0.002 | 0.000 | 0.466 | -0.960 |
| PTO | 0.370 | +0.157 | 0.054 | -0.779 | 0.104 | +0.044 | 0.381 | +0.090 | 0.002 | 0.000 | 0.457 | -0.969 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.053 | — | 0.188 | — | 0.274 | — | 0.737 | — |
| Triton | 0.067 | +0.014 | 0.234 | +0.046 | 0.146 | -0.129 | 0.655 | -0.081 |
| Ascend | 0.045 | -0.008 | 0.110 | -0.078 | 0.210 | -0.064 | 0.319 | -0.418 |
| PTO | 0.038 | -0.015 | 0.112 | -0.075 | 0.208 | -0.066 | 0.373 | -0.364 |

### Group 10 · Linear + Sigmoid

- Linear · 模块 `top_l.4` · FX 节点 `input_11` · `dlrm_model.py:94`
- Sigmoid · 模块 `top_l.5` · FX 节点 `input_12` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnSigmoid_SigmoidAiCore_Sigmoid` | 2 | 4.169 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_sigmoid_5` | 2 | 3.808 | -0.361 | 1.09× |
| Ascend | `tl_mm_add_sigmoid_ad9723a6_kernel` | 1 | 2.003 | -2.166 | 2.08× |
| PTO | `tl_mm_add_sigmoid_f7fd13e4_kernel` | 1 | 1.994 | -2.175 | 2.09× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.148 | — | 0.515 | — | 0.038 | — | 0.226 | — | 0.002 | — | 1.492 | — |
| Triton | 0.149 | +0.001 | 0.510 | -0.005 | 0.037 | -0.001 | 0.213 | -0.013 | 0.002 | 0.000 | 1.424 | -0.068 |
| Ascend | 0.181 | +0.033 | 0.065 | -0.450 | 0.057 | +0.018 | 0.294 | +0.068 | 0.002 | 0.000 | 0.553 | -0.939 |
| PTO | 0.181 | +0.032 | 0.066 | -0.449 | 0.054 | +0.016 | 0.295 | +0.068 | 0.002 | 0.000 | 0.571 | -0.921 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.062 | — | 0.546 | — | 0.091 | — | 0.692 | — |
| Triton | 0.066 | +0.004 | 0.172 | -0.374 | 0.099 | +0.008 | 0.611 | -0.081 |
| Ascend | 0.253 | +0.191 | 0.106 | -0.440 | 0.228 | +0.137 | 0.365 | -0.327 |
| PTO | 0.250 | +0.188 | 0.104 | -0.442 | 0.223 | +0.132 | 0.395 | -0.297 |

## dlrm/cat-b256

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 常规任务数 | 常规耗时 (µs) | 常规加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 17 | 73.343 | 1.00× | 17 | 78.291 | 1.00× | 一致 |
| Triton | 20 | 74.155 | 0.99× | 20 | 80.768 | 0.97× | 一致 |
| Ascend | 8 | 17.173 | 4.27× | 8 | 20.253 | 3.87× | 一致 |
| PTO | 8 | 17.325 | 4.23× | 8 | 20.849 | 3.76× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 170/170 | 100.0% | ok |
| Triton | 200/200 | 100.0% | ok |
| Ascend | 80/80 | 100.0% | ok |
| PTO | 80/80 | 100.0% | ok |

### Group 01 · Linear + ReLU

- Linear · 模块 `bot_l.0` · FX 节点 `input_1` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.1` · FX 节点 `input_2` · `dlrm_model.py:91`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.104 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 3.908 | -0.196 | 1.05× |
| Ascend | `tl_mm_add_relu_72cac383_kernel` | 1 | 2.193 | -1.911 | 1.87× |
| PTO | `tl_mm_add_relu_14f3704f_kernel` | 1 | 2.647 | -1.457 | 1.55× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.114 | — | 0.619 | — | 0.044 | — | 0.367 | — | 0.002 | — | 1.459 | — |
| Triton | 0.110 | -0.004 | 0.688 | +0.069 | 0.039 | -0.005 | 0.348 | -0.019 | 0.002 | 0.000 | 1.450 | -0.009 |
| Ascend | 0.158 | +0.045 | 0.064 | -0.555 | 0.059 | +0.015 | 0.319 | -0.048 | 0.002 | 0.000 | 0.821 | -0.639 |
| PTO | 0.162 | +0.048 | 0.067 | -0.552 | 0.059 | +0.015 | 0.322 | -0.045 | 0.002 | 0.000 | 1.227 | -0.233 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.054 | — | 0.195 | — | 0.383 | — | 0.762 | — |
| Triton | 0.067 | +0.013 | 0.287 | +0.092 | 0.177 | -0.206 | 0.707 | -0.055 |
| Ascend | 0.050 | -0.004 | 0.108 | -0.087 | 0.211 | -0.172 | 0.512 | -0.250 |
| PTO | 0.042 | -0.012 | 0.103 | -0.093 | 0.210 | -0.173 | 0.805 | +0.043 |

### Group 02 · Linear + ReLU

- Linear · 模块 `bot_l.2` · FX 节点 `input_3` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.3` · FX 节点 `input_4` · `dlrm_model.py:91`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.858 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 4.782 | -0.075 | 1.02× |
| Ascend | `tl_mm_add_relu_2ceee1a7_kernel` | 1 | 2.337 | -2.521 | 2.08× |
| PTO | `tl_mm_add_relu_b788097e_kernel` | 1 | 2.343 | -2.515 | 2.07× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.226 | — | 0.940 | — | 0.072 | — | 0.419 | — | 0.002 | — | 1.616 | — |
| Triton | 0.227 | +0.002 | 0.955 | +0.015 | 0.071 | -0.001 | 0.414 | -0.004 | 0.002 | 0.000 | 1.634 | +0.018 |
| Ascend | 0.415 | +0.189 | 0.060 | -0.881 | 0.119 | +0.047 | 0.400 | -0.018 | 0.002 | 0.000 | 0.614 | -1.002 |
| PTO | 0.413 | +0.187 | 0.060 | -0.880 | 0.116 | +0.045 | 0.397 | -0.021 | 0.002 | 0.000 | 0.623 | -0.993 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.047 | — | 0.586 | — | 0.335 | — | 0.758 | — |
| Triton | 0.063 | +0.015 | 0.674 | +0.088 | 0.308 | -0.027 | 0.633 | -0.125 |
| Ascend | 0.045 | -0.002 | 0.111 | -0.475 | 0.123 | -0.212 | 0.423 | -0.336 |
| PTO | 0.038 | -0.009 | 0.110 | -0.476 | 0.123 | -0.212 | 0.443 | -0.316 |

### Group 03 · Linear + ReLU + cat

- Linear · 模块 `bot_l.4` · FX 节点 `input_5` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.5` · FX 节点 `input_6` · `dlrm_model.py:91`
- cat · FX 节点 `z` · `dlrm_model.py:83` · `return torch.cat([x] + ly, dim=1)`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu`<br>`aclnnCat_ConcatD_ConcatD` | 3 | 7.448 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_1`<br>`triton_poi_fused_addmm_cat_relu_2` × 4 | 6 | 10.365 | +2.917 | 0.72× |
| Ascend | `tl_mm_add_relu_b8e7d468_kernel`<br>`aclnnCat_ConcatD_ConcatD` | 2 | 5.740 | -1.709 | 1.30× |
| PTO | `tl_mm_add_relu_2d15da14_kernel`<br>`aclnnCat_ConcatD_ConcatD` | 2 | 5.749 | -1.699 | 1.30× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.217 | — | 0.709 | — | 0.048 | — | 0.343 | — | 0.002 | — | 1.423 | — |
| Triton | 0.213 | -0.005 | 0.797 | +0.088 | 0.047 | -0.002 | 0.343 | 0.000 | 0.002 | 0.000 | 1.387 | -0.036 |
| Ascend | 0.232 | +0.015 | 0.055 | -0.655 | 0.092 | +0.044 | 0.361 | +0.018 | 0.002 | 0.000 | 0.533 | -0.890 |
| PTO | 0.240 | +0.023 | 0.057 | -0.652 | 0.094 | +0.046 | 0.355 | +0.012 | 0.002 | 0.000 | 0.583 | -0.840 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.051 | — | 1.207 | — | 1.363 | — | 1.927 | — |
| Triton | 0.067 | +0.016 | 1.436 | +0.230 | 1.614 | +0.250 | 3.223 | +1.296 |
| Ascend | 0.046 | -0.005 | 1.214 | +0.008 | 1.300 | -0.063 | 1.719 | -0.209 |
| PTO | 0.038 | -0.013 | 1.207 | +0.001 | 1.323 | -0.041 | 1.756 | -0.171 |

### Group 04 · EmbeddingBag + EmbeddingBag + EmbeddingBag + EmbeddingBag

- EmbeddingBag · 模块 `emb_l.0` · FX 节点 `embedding_bag` · `dlrm_model.py:92`
- EmbeddingBag · 模块 `emb_l.1` · FX 节点 `embedding_bag_1` · `dlrm_model.py:92`
- EmbeddingBag · 模块 `emb_l.2` · FX 节点 `embedding_bag_2` · `dlrm_model.py:92`
- EmbeddingBag · 模块 `emb_l.3` · FX 节点 `embedding_bag_3` · `dlrm_model.py:92`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` × 4 | 4 | 48.730 | — | — |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` × 4 | 4 | 48.737 | +0.008 | 1.00× |
| Ascend | `tl_embedding_bag_d0872320_kernel` | 1 | 3.411 | -45.319 | 14.29× |
| PTO | `tl_embedding_bag_5b0c6ce0_kernel` | 1 | 3.382 | -45.348 | 14.41× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 35.218 | — | 4.529 | — | 0.028 | — | 8.540 | — |
| Triton | 35.298 | +0.080 | 4.153 | -0.376 | 0.028 | 0.000 | 8.543 | +0.003 |
| Ascend | 2.492 | -32.726 | 0.006 | -4.523 | 0.003 | -0.025 | 0.589 | -7.951 |
| PTO | 2.444 | -32.774 | 0.006 | -4.523 | 0.003 | -0.025 | 0.580 | -7.960 |

### Group 05 · Linear + ReLU

- Linear · 模块 `top_l.0` · FX 节点 `input_7` · `dlrm_model.py:94`
- ReLU · 模块 `top_l.1` · FX 节点 `input_8` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 5.201 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 4.970 | -0.231 | 1.05× |
| Ascend | `tl_mm_add_relu_2c682b1b_kernel` | 1 | 2.591 | -2.610 | 2.01× |
| PTO | `tl_mm_add_relu_0667e412_kernel` | 1 | 2.596 | -2.605 | 2.00× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.259 | — | 1.218 | — | 0.082 | — | 0.644 | — | 0.002 | — | 1.631 | — |
| Triton | 0.252 | -0.006 | 1.236 | +0.018 | 0.079 | -0.003 | 0.623 | -0.021 | 0.002 | 0.000 | 1.571 | -0.060 |
| Ascend | 0.575 | +0.316 | 0.054 | -1.164 | 0.267 | +0.186 | 1.031 | +0.386 | 0.002 | 0.000 | 0.621 | -1.010 |
| PTO | 0.575 | +0.316 | 0.055 | -1.163 | 0.265 | +0.184 | 1.049 | +0.405 | 0.002 | 0.000 | 0.606 | -1.025 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.051 | — | 0.628 | — | 0.305 | — | 0.798 | — |
| Triton | 0.063 | +0.012 | 0.673 | +0.045 | 0.309 | +0.003 | 0.639 | -0.160 |
| Ascend | 0.045 | -0.006 | 0.117 | -0.511 | 0.154 | -0.151 | 0.425 | -0.373 |
| PTO | 0.038 | -0.013 | 0.116 | -0.513 | 0.155 | -0.150 | 0.459 | -0.339 |

### Group 06 · Linear + ReLU

- Linear · 模块 `top_l.2` · FX 节点 `input_9` · `dlrm_model.py:94`
- ReLU · 模块 `top_l.3` · FX 节点 `input_10` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 3.990 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_3` | 2 | 4.074 | +0.084 | 0.98× |
| Ascend | `tl_mm_add_relu_75f6d7df_kernel` | 1 | 2.080 | -1.910 | 1.92× |
| PTO | `tl_mm_add_relu_614e2003_kernel` | 1 | 2.187 | -1.803 | 1.82× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.218 | — | 0.819 | — | 0.061 | — | 0.294 | — | 0.002 | — | 1.450 | — |
| Triton | 0.218 | 0.000 | 0.823 | +0.005 | 0.060 | -0.001 | 0.281 | -0.013 | 0.002 | 0.000 | 1.477 | +0.028 |
| Ascend | 0.378 | +0.160 | 0.055 | -0.764 | 0.106 | +0.045 | 0.386 | +0.091 | 0.002 | 0.000 | 0.517 | -0.933 |
| PTO | 0.388 | +0.170 | 0.057 | -0.762 | 0.107 | +0.046 | 0.392 | +0.097 | 0.002 | 0.000 | 0.585 | -0.865 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.051 | — | 0.178 | — | 0.244 | — | 0.667 | — |
| Triton | 0.071 | +0.020 | 0.248 | +0.070 | 0.149 | -0.094 | 0.746 | +0.079 |
| Ascend | 0.045 | -0.006 | 0.117 | -0.061 | 0.197 | -0.047 | 0.302 | -0.365 |
| PTO | 0.038 | -0.013 | 0.111 | -0.067 | 0.198 | -0.046 | 0.460 | -0.207 |

### Group 07 · Linear + Sigmoid

- Linear · 模块 `top_l.4` · FX 节点 `input_11` · `dlrm_model.py:94`
- Sigmoid · 模块 `top_l.5` · FX 节点 `input_12` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnSigmoid_SigmoidAiCore_Sigmoid` | 2 | 3.960 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_sigmoid_4` | 2 | 3.931 | -0.029 | 1.01× |
| Ascend | `tl_mm_add_sigmoid_ad9723a6_kernel` | 1 | 1.902 | -2.059 | 2.08× |
| PTO | `tl_mm_add_sigmoid_f7fd13e4_kernel` | 1 | 1.945 | -2.016 | 2.04× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.147 | — | 0.475 | — | 0.038 | — | 0.211 | — | 0.002 | — | 1.481 | — |
| Triton | 0.150 | +0.003 | 0.507 | +0.032 | 0.037 | -0.001 | 0.214 | +0.003 | 0.002 | 0.000 | 1.512 | +0.031 |
| Ascend | 0.173 | +0.026 | 0.062 | -0.413 | 0.054 | +0.016 | 0.273 | +0.062 | 0.002 | 0.000 | 0.525 | -0.956 |
| PTO | 0.176 | +0.029 | 0.064 | -0.411 | 0.052 | +0.014 | 0.278 | +0.067 | 0.002 | 0.000 | 0.548 | -0.933 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.063 | — | 0.571 | — | 0.104 | — | 0.706 | — |
| Triton | 0.065 | +0.002 | 0.195 | -0.376 | 0.114 | +0.010 | 0.741 | +0.036 |
| Ascend | 0.252 | +0.189 | 0.111 | -0.460 | 0.175 | +0.071 | 0.358 | -0.348 |
| PTO | 0.250 | +0.187 | 0.115 | -0.456 | 0.164 | +0.060 | 0.361 | -0.345 |
