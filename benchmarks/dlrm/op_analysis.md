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
| Eager | 20 | 87.075 | 1.00× | 20 | 92.703 | 1.00× | 一致 |
| Triton | 22 | 84.491 | 1.03× | 22 | 91.303 | 1.02× | 一致 |
| Ascend | 13 | 49.538 | 1.76× | 13 | 53.903 | 1.72× | 一致 |
| PTO | 13 | 49.765 | 1.75× | 13 | 54.184 | 1.71× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 200/200 | 100.0% | ok |
| Triton | 220/220 | 100.0% | ok |
| Ascend | 130/130 | 100.0% | ok |
| PTO | 130/130 | 100.0% | ok |

### Group 01 · Linear + ReLU

- Linear · 模块 `bot_l.0` · FX 节点 `input_1` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.1` · FX 节点 `input_2` · `dlrm_model.py:91`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.378 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 4.281 | -0.097 | 1.02× |
| Ascend | `tl_mm_add_relu_d9e87436_kernel` | 1 | 2.196 | -2.182 | 1.99× |
| PTO | `tl_mm_add_relu_213ee466_kernel` | 1 | 2.224 | -2.154 | 1.97× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.109 | — | 0.321 | — | 0.002 | — |
| Triton | 0.110 | 0.000 | 0.328 | +0.007 | 0.002 | 0.000 |
| Ascend | 0.177 | +0.068 | 0.342 | +0.022 | 0.002 | +0.001 |
| PTO | 0.174 | +0.064 | 0.330 | +0.009 | 0.002 | +0.001 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.051 | — | 0.182 | — | 0.288 | — |
| Triton | 0.065 | +0.014 | 0.348 | +0.167 | 0.155 | -0.132 |
| Ascend | 0.059 | +0.008 | 0.104 | -0.077 | 0.311 | +0.023 |
| PTO | 0.058 | +0.007 | 0.099 | -0.082 | 0.313 | +0.025 |

### Group 02 · Linear + ReLU

- Linear · 模块 `bot_l.2` · FX 节点 `input_3` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.3` · FX 节点 `input_4` · `dlrm_model.py:91`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 5.116 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 5.368 | +0.252 | 0.95× |
| Ascend | `tl_mm_add_relu_7ef88bd7_kernel` | 1 | 2.811 | -2.304 | 1.82× |
| PTO | `tl_mm_add_relu_38b39776_kernel` | 1 | 2.903 | -2.213 | 1.76× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.221 | — | 0.398 | — | 0.002 | — |
| Triton | 0.222 | 0.000 | 0.395 | -0.003 | 0.002 | 0.000 |
| Ascend | 0.420 | +0.198 | 0.693 | +0.295 | 0.002 | 0.000 |
| PTO | 0.414 | +0.193 | 0.673 | +0.275 | 0.002 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.047 | — | 0.574 | — | 0.331 | — |
| Triton | 0.060 | +0.012 | 0.713 | +0.139 | 0.298 | -0.033 |
| Ascend | 0.045 | -0.003 | 0.099 | -0.476 | 0.319 | -0.011 |
| PTO | 0.041 | -0.006 | 0.098 | -0.476 | 0.319 | -0.012 |

### Group 03 · Linear + ReLU + cat + getitem + cat

- Linear · 模块 `bot_l.4` · FX 节点 `input_5` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.5` · FX 节点 `input_6` · `dlrm_model.py:91`
- cat · FX 节点 `cat` · `dlrm_model.py:85` · `t = torch.cat([x] + ly, dim=1).view(batch_size, -1, self.sparse_feature_size)`
- getitem · FX 节点 `zflat` · `dlrm_model.py:87` · `zflat = z[:, self.li, self.lj]`
- cat · FX 节点 `z_1` · `dlrm_model.py:88` · `return torch.cat([x, zflat], dim=1)`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu`<br>`aclnnCat_ConcatD_ConcatD` × 2<br>`aclnnIndex_IndexAiCore_Index` | 5 | 15.372 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_cat_index_relu_1`<br>`triton_poi_fused_addmm_cat_relu_2` × 4<br>`triton_poi_fused_index_3` | 7 | 14.222 | -1.150 | 1.08× |
| Ascend | `tl_mm_add_relu_9988bf1a_kernel`<br>`aclnnCat_ConcatD_ConcatD`<br>`tl_gather_concat_55e59b49_kernel` | 3 | 10.273 | -5.099 | 1.50× |
| PTO | `tl_mm_add_relu_9f9ba2cc_kernel`<br>`aclnnCat_ConcatD_ConcatD`<br>`tl_gather_concat_0ef7bae7_kernel` | 3 | 10.234 | -5.138 | 1.50× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.214 | — | 0.310 | — | 0.002 | — |
| Triton | 0.212 | -0.002 | 0.334 | +0.024 | 0.001 | 0.000 |
| Ascend | 0.230 | +0.016 | 0.638 | +0.328 | 0.002 | +0.001 |
| PTO | 0.233 | +0.019 | 0.636 | +0.326 | 0.002 | +0.001 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.688 | — | 2.532 | — | 1.688 | — |
| Triton | 1.299 | -0.389 | 1.456 | -1.075 | 1.743 | +0.055 |
| Ascend | 2.872 | +1.184 | 1.272 | -1.260 | 1.418 | -0.270 |
| PTO | 2.794 | +1.107 | 1.264 | -1.268 | 1.383 | -0.305 |

### Group 04 · EmbeddingBag

- EmbeddingBag · 模块 `emb_l.0` · FX 节点 `embedding_bag` · `dlrm_model.py:92`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 12.493 | — | — |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 12.668 | +0.175 | 0.99× |
| Ascend | `tl_embedding_bag_1e5bf208_kernel` | 1 | 6.959 | -5.535 | 1.80× |
| PTO | `tl_embedding_bag_389c13e9_kernel` | 1 | 6.892 | -5.602 | 1.81× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 8.265 | — | 0.919 | — | 0.007 | — |
| Triton | 8.470 | +0.204 | 0.900 | -0.019 | 0.007 | 0.000 |
| Ascend | 2.297 | -5.968 | 0.006 | -0.913 | 0.003 | -0.004 |
| PTO | 2.048 | -6.218 | 0.006 | -0.913 | 0.003 | -0.004 |

### Group 05 · EmbeddingBag

- EmbeddingBag · 模块 `emb_l.1` · FX 节点 `embedding_bag_1` · `dlrm_model.py:92`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 12.677 | — | — |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 12.531 | -0.146 | 1.01× |
| Ascend | `tl_embedding_bag_28c13a5a_kernel` | 1 | 6.838 | -5.839 | 1.85× |
| PTO | `tl_embedding_bag_68932126_kernel` | 1 | 6.857 | -5.820 | 1.85× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 8.337 | — | 0.984 | — | 0.007 | — |
| Triton | 8.271 | -0.066 | 0.993 | +0.009 | 0.007 | 0.000 |
| Ascend | 2.057 | -6.281 | 0.006 | -0.978 | 0.003 | -0.004 |
| PTO | 2.008 | -6.329 | 0.006 | -0.978 | 0.003 | -0.004 |

### Group 06 · EmbeddingBag

- EmbeddingBag · 模块 `emb_l.2` · FX 节点 `embedding_bag_2` · `dlrm_model.py:92`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 12.555 | — | — |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 12.524 | -0.031 | 1.00× |
| Ascend | `tl_embedding_bag_cde24bfa_kernel` | 1 | 6.820 | -5.735 | 1.84× |
| PTO | `tl_embedding_bag_b18f26c8_kernel` | 1 | 6.693 | -5.862 | 1.88× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 8.174 | — | 1.031 | — | 0.007 | — |
| Triton | 8.257 | +0.083 | 0.992 | -0.039 | 0.007 | 0.000 |
| Ascend | 2.226 | -5.948 | 0.006 | -1.026 | 0.003 | -0.004 |
| PTO | 1.991 | -6.183 | 0.006 | -1.025 | 0.003 | -0.004 |

### Group 07 · EmbeddingBag

- EmbeddingBag · 模块 `emb_l.3` · FX 节点 `embedding_bag_3` · `dlrm_model.py:92`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 12.522 | — | — |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 12.554 | +0.033 | 1.00× |
| Ascend | `tl_embedding_bag_edfc61fc_kernel` | 1 | 6.820 | -5.702 | 1.84× |
| PTO | `tl_embedding_bag_8a85a9e0_kernel` | 1 | 6.850 | -5.671 | 1.83× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 8.254 | — | 0.972 | — | 0.007 | — |
| Triton | 8.304 | +0.050 | 0.937 | -0.035 | 0.007 | 0.000 |
| Ascend | 2.207 | -6.047 | 0.006 | -0.967 | 0.003 | -0.004 |
| PTO | 2.005 | -6.250 | 0.006 | -0.967 | 0.003 | -0.004 |

### Group 08 · view

- view · FX 节点 `t` · `dlrm_model.py:85` · `t = torch.cat([x] + ly, dim=1).view(batch_size, -1, self.sparse_feature_size)`

无设备任务。

### Group 09 · transpose

- transpose · FX 节点 `transpose` · `dlrm_model.py:86` · `z = torch.bmm(t, t.transpose(1, 2))`

无设备任务。

### Group 10 · bmm

- bmm · FX 节点 `z` · `dlrm_model.py:86` · `z = torch.bmm(t, t.transpose(1, 2))`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnBatchMatMul_BatchMatMulV3Nd_BatchMatMulV3` | 1 | 3.659 | — | — |
| Triton | `aclnnBatchMatMul_BatchMatMulV3Nd_BatchMatMulV3` | 1 | 3.380 | -0.279 | 1.08× |
| Ascend | `tl_bmm_285531d1_kernel` | 1 | 3.688 | +0.029 | 0.99× |
| PTO | `tl_bmm_9d293b21_kernel` | 1 | 3.554 | -0.104 | 1.03× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.424 | — | 0.476 | — | 0.002 | — |
| Triton | 0.412 | -0.012 | 0.326 | -0.150 | 0.002 | 0.000 |
| Ascend | 0.861 | +0.436 | 1.668 | +1.193 | 0.002 | 0.000 |
| PTO | 0.868 | +0.443 | 1.718 | +1.242 | 0.002 | 0.000 |

### Group 11 · Linear + ReLU

- Linear · 模块 `top_l.0` · FX 节点 `input_7` · `dlrm_model.py:94`
- ReLU · 模块 `top_l.1` · FX 节点 `input_8` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 5.013 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 5.100 | +0.087 | 0.98× |
| Ascend | `tl_mm_add_relu_36f90c53_kernel` | 1 | 2.659 | -2.354 | 1.89× |
| PTO | `tl_mm_add_relu_5a018f89_kernel` | 1 | 2.993 | -2.020 | 1.67× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.134 | — | 0.334 | — | 0.002 | — |
| Triton | 0.133 | -0.001 | 0.335 | +0.002 | 0.002 | 0.000 |
| Ascend | 0.256 | +0.122 | 0.398 | +0.065 | 0.002 | 0.000 |
| PTO | 0.245 | +0.111 | 0.358 | +0.024 | 0.002 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.050 | — | 0.614 | — | 0.287 | — |
| Triton | 0.060 | +0.011 | 0.720 | +0.106 | 0.297 | +0.010 |
| Ascend | 0.054 | +0.005 | 0.101 | -0.514 | 0.304 | +0.017 |
| PTO | 0.041 | -0.008 | 0.098 | -0.516 | 0.307 | +0.019 |

### Group 12 · Linear + ReLU

- Linear · 模块 `top_l.2` · FX 节点 `input_9` · `dlrm_model.py:94`
- ReLU · 模块 `top_l.3` · FX 节点 `input_10` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.390 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_4` | 2 | 4.620 | +0.230 | 0.95× |
| Ascend | `tl_mm_add_relu_dea4ac37_kernel` | 1 | 2.484 | -1.906 | 1.77× |
| PTO | `tl_mm_add_relu_8b88e4f7_kernel` | 1 | 2.488 | -1.902 | 1.76× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.213 | — | 0.291 | — | 0.002 | — |
| Triton | 0.220 | +0.007 | 0.294 | +0.003 | 0.002 | 0.000 |
| Ascend | 0.406 | +0.193 | 0.701 | +0.410 | 0.002 | 0.000 |
| PTO | 0.401 | +0.188 | 0.697 | +0.406 | 0.002 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.051 | — | 0.184 | — | 0.257 | — |
| Triton | 0.062 | +0.011 | 0.289 | +0.105 | 0.132 | -0.125 |
| Ascend | 0.045 | -0.006 | 0.114 | -0.070 | 0.334 | +0.076 |
| PTO | 0.038 | -0.013 | 0.115 | -0.070 | 0.331 | +0.074 |

### Group 13 · Linear + Sigmoid

- Linear · 模块 `top_l.4` · FX 节点 `input_11` · `dlrm_model.py:94`
- Sigmoid · 模块 `top_l.5` · FX 节点 `input_12` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnSigmoid_SigmoidAiCore_Sigmoid` | 2 | 4.529 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_sigmoid_5` | 2 | 4.055 | -0.474 | 1.12× |
| Ascend | `tl_mm_add_sigmoid_7a18b374_kernel` | 1 | 2.356 | -2.173 | 1.92× |
| PTO | `tl_mm_add_sigmoid_2f14ace1_kernel` | 1 | 2.496 | -2.033 | 1.81× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.145 | — | 0.210 | — | 0.002 | — |
| Triton | 0.146 | +0.001 | 0.207 | -0.004 | 0.002 | 0.000 |
| Ascend | 0.173 | +0.028 | 0.698 | +0.487 | 0.002 | 0.000 |
| PTO | 0.179 | +0.034 | 0.719 | +0.508 | 0.002 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.061 | — | 0.533 | — | 0.111 | — |
| Triton | 0.064 | +0.003 | 0.176 | -0.357 | 0.100 | -0.011 |
| Ascend | 0.310 | +0.249 | 0.107 | -0.426 | 0.169 | +0.058 |
| PTO | 0.303 | +0.242 | 0.113 | -0.420 | 0.177 | +0.066 |

## dlrm/cat-b256

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 常规任务数 | 常规耗时 (µs) | 常规加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 17 | 77.032 | 1.00× | 17 | 81.643 | 1.00× | 一致 |
| Triton | 20 | 78.100 | 0.99× | 20 | 84.888 | 0.96× | 一致 |
| Ascend | 11 | 43.351 | 1.78× | 11 | 47.261 | 1.73× | 一致 |
| PTO | 11 | 43.095 | 1.79× | 11 | 46.806 | 1.74× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 170/170 | 100.0% | ok |
| Triton | 200/200 | 100.0% | ok |
| Ascend | 110/110 | 100.0% | ok |
| PTO | 110/110 | 100.0% | ok |

### Group 01 · Linear + ReLU

- Linear · 模块 `bot_l.0` · FX 节点 `input_1` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.1` · FX 节点 `input_2` · `dlrm_model.py:91`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.250 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 4.374 | +0.125 | 0.97× |
| Ascend | `tl_mm_add_relu_d9e87436_kernel` | 1 | 2.353 | -1.896 | 1.81× |
| PTO | `tl_mm_add_relu_213ee466_kernel` | 1 | 2.424 | -1.826 | 1.75× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.110 | — | 0.301 | — | 0.002 | — |
| Triton | 0.112 | +0.002 | 0.324 | +0.022 | 0.002 | 0.000 |
| Ascend | 0.171 | +0.061 | 0.323 | +0.021 | 0.002 | 0.000 |
| PTO | 0.173 | +0.063 | 0.322 | +0.021 | 0.002 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.050 | — | 0.178 | — | 0.353 | — |
| Triton | 0.065 | +0.015 | 0.344 | +0.166 | 0.154 | -0.199 |
| Ascend | 0.052 | +0.002 | 0.100 | -0.078 | 0.269 | -0.085 |
| PTO | 0.053 | +0.003 | 0.100 | -0.077 | 0.268 | -0.085 |

### Group 02 · Linear + ReLU

- Linear · 模块 `bot_l.2` · FX 节点 `input_3` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.3` · FX 节点 `input_4` · `dlrm_model.py:91`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 5.169 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 5.271 | +0.102 | 0.98× |
| Ascend | `tl_mm_add_relu_7ef88bd7_kernel` | 1 | 2.624 | -2.545 | 1.97× |
| PTO | `tl_mm_add_relu_38b39776_kernel` | 1 | 2.565 | -2.603 | 2.01× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.219 | — | 0.388 | — | 0.002 | — |
| Triton | 0.219 | 0.000 | 0.390 | +0.002 | 0.002 | 0.000 |
| Ascend | 0.411 | +0.192 | 0.649 | +0.261 | 0.002 | 0.000 |
| PTO | 0.398 | +0.179 | 0.613 | +0.225 | 0.002 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.047 | — | 0.588 | — | 0.329 | — |
| Triton | 0.060 | +0.013 | 0.707 | +0.120 | 0.297 | -0.032 |
| Ascend | 0.045 | -0.002 | 0.102 | -0.486 | 0.309 | -0.020 |
| PTO | 0.038 | -0.009 | 0.102 | -0.486 | 0.303 | -0.026 |

### Group 03 · Linear + ReLU + cat

- Linear · 模块 `bot_l.4` · FX 节点 `input_5` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.5` · FX 节点 `input_6` · `dlrm_model.py:91`
- cat · FX 节点 `z` · `dlrm_model.py:83` · `return torch.cat([x] + ly, dim=1)`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu`<br>`aclnnCat_ConcatD_ConcatD` | 3 | 8.190 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_1`<br>`triton_poi_fused_addmm_cat_relu_2` × 4 | 6 | 11.107 | +2.916 | 0.74× |
| Ascend | `tl_mm_add_relu_9988bf1a_kernel`<br>`aclnnCat_ConcatD_ConcatD` | 2 | 6.601 | -1.590 | 1.24× |
| PTO | `tl_mm_add_relu_9f9ba2cc_kernel`<br>`aclnnCat_ConcatD_ConcatD` | 2 | 6.477 | -1.713 | 1.26× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.219 | — | 0.313 | — | 0.002 | — |
| Triton | 0.211 | -0.008 | 0.320 | +0.007 | 0.001 | 0.000 |
| Ascend | 0.233 | +0.014 | 0.638 | +0.325 | 0.002 | 0.000 |
| PTO | 0.232 | +0.013 | 0.633 | +0.320 | 0.002 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.047 | — | 1.181 | — | 1.373 | — |
| Triton | 0.053 | +0.006 | 1.383 | +0.202 | 1.146 | -0.227 |
| Ascend | 0.047 | 0.000 | 1.217 | +0.036 | 1.464 | +0.091 |
| PTO | 0.038 | -0.009 | 1.268 | +0.087 | 1.348 | -0.026 |

### Group 04 · EmbeddingBag

- EmbeddingBag · 模块 `emb_l.0` · FX 节点 `embedding_bag` · `dlrm_model.py:92`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 12.496 | — | — |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 12.594 | +0.098 | 0.99× |
| Ascend | `tl_embedding_bag_1e5bf208_kernel` | 1 | 6.931 | -5.566 | 1.80× |
| PTO | `tl_embedding_bag_389c13e9_kernel` | 1 | 6.873 | -5.623 | 1.82× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 8.243 | — | 0.993 | — | 0.007 | — |
| Triton | 8.269 | +0.026 | 0.909 | -0.084 | 0.007 | 0.000 |
| Ascend | 2.315 | -5.928 | 0.006 | -0.987 | 0.003 | -0.004 |
| PTO | 2.154 | -6.089 | 0.006 | -0.987 | 0.003 | -0.004 |

### Group 05 · EmbeddingBag

- EmbeddingBag · 模块 `emb_l.1` · FX 节点 `embedding_bag_1` · `dlrm_model.py:92`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 12.688 | — | — |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 12.492 | -0.197 | 1.02× |
| Ascend | `tl_embedding_bag_28c13a5a_kernel` | 1 | 6.849 | -5.839 | 1.85× |
| PTO | `tl_embedding_bag_68932126_kernel` | 1 | 6.624 | -6.064 | 1.92× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 8.282 | — | 0.959 | — | 0.007 | — |
| Triton | 8.238 | -0.044 | 0.946 | -0.013 | 0.007 | 0.000 |
| Ascend | 2.429 | -5.853 | 0.006 | -0.953 | 0.003 | -0.004 |
| PTO | 2.178 | -6.104 | 0.006 | -0.954 | 0.003 | -0.004 |

### Group 06 · EmbeddingBag

- EmbeddingBag · 模块 `emb_l.2` · FX 节点 `embedding_bag_2` · `dlrm_model.py:92`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 12.440 | — | — |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 12.540 | +0.100 | 0.99× |
| Ascend | `tl_embedding_bag_cde24bfa_kernel` | 1 | 6.819 | -5.621 | 1.82× |
| PTO | `tl_embedding_bag_b18f26c8_kernel` | 1 | 6.765 | -5.675 | 1.84× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 8.196 | — | 0.981 | — | 0.007 | — |
| Triton | 8.246 | +0.050 | 0.991 | +0.009 | 0.007 | 0.000 |
| Ascend | 2.292 | -5.904 | 0.006 | -0.975 | 0.003 | -0.004 |
| PTO | 2.091 | -6.105 | 0.006 | -0.976 | 0.003 | -0.004 |

### Group 07 · EmbeddingBag

- EmbeddingBag · 模块 `emb_l.3` · FX 节点 `embedding_bag_3` · `dlrm_model.py:92`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 12.527 | — | — |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 12.512 | -0.015 | 1.00× |
| Ascend | `tl_embedding_bag_edfc61fc_kernel` | 1 | 6.599 | -5.929 | 1.90× |
| PTO | `tl_embedding_bag_8a85a9e0_kernel` | 1 | 6.582 | -5.946 | 1.90× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 8.128 | — | 1.026 | — | 0.007 | — |
| Triton | 8.277 | +0.150 | 0.889 | -0.137 | 0.007 | 0.000 |
| Ascend | 2.414 | -5.714 | 0.006 | -1.020 | 0.003 | -0.004 |
| PTO | 2.185 | -5.943 | 0.006 | -1.020 | 0.003 | -0.004 |

### Group 08 · Linear + ReLU

- Linear · 模块 `top_l.0` · FX 节点 `input_7` · `dlrm_model.py:94`
- ReLU · 模块 `top_l.1` · FX 节点 `input_8` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 5.311 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 5.522 | +0.211 | 0.96× |
| Ascend | `tl_mm_add_relu_d41bcd7e_kernel` | 1 | 3.493 | -1.818 | 1.52× |
| PTO | `tl_mm_add_relu_5d449ae4_kernel` | 1 | 3.521 | -1.790 | 1.51× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.249 | — | 0.583 | — | 0.001 | — |
| Triton | 0.256 | +0.007 | 0.603 | +0.020 | 0.002 | 0.000 |
| Ascend | 0.757 | +0.507 | 1.784 | +1.201 | 0.002 | +0.001 |
| PTO | 0.751 | +0.502 | 1.781 | +1.198 | 0.002 | +0.001 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.047 | — | 0.583 | — | 0.284 | — |
| Triton | 0.060 | +0.012 | 0.695 | +0.112 | 0.300 | +0.016 |
| Ascend | 0.045 | -0.003 | 0.106 | -0.477 | 0.284 | -0.001 |
| PTO | 0.038 | -0.009 | 0.105 | -0.477 | 0.286 | +0.001 |

### Group 09 · Linear + ReLU

- Linear · 模块 `top_l.2` · FX 节点 `input_9` · `dlrm_model.py:94`
- ReLU · 模块 `top_l.3` · FX 节点 `input_10` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.389 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_3` | 2 | 4.424 | +0.035 | 0.99× |
| Ascend | `tl_mm_add_relu_dea4ac37_kernel` | 1 | 2.494 | -1.895 | 1.76× |
| PTO | `tl_mm_add_relu_8b88e4f7_kernel` | 1 | 2.500 | -1.889 | 1.76× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.217 | — | 0.280 | — | 0.002 | — |
| Triton | 0.215 | -0.002 | 0.273 | -0.007 | 0.002 | 0.000 |
| Ascend | 0.403 | +0.186 | 0.676 | +0.397 | 0.002 | 0.000 |
| PTO | 0.404 | +0.187 | 0.672 | +0.393 | 0.002 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.053 | — | 0.186 | — | 0.257 | — |
| Triton | 0.069 | +0.016 | 0.309 | +0.122 | 0.136 | -0.121 |
| Ascend | 0.045 | -0.008 | 0.112 | -0.074 | 0.274 | +0.017 |
| PTO | 0.038 | -0.015 | 0.111 | -0.075 | 0.271 | +0.015 |

### Group 10 · Linear + Sigmoid

- Linear · 模块 `top_l.4` · FX 节点 `input_11` · `dlrm_model.py:94`
- Sigmoid · 模块 `top_l.5` · FX 节点 `input_12` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnSigmoid_SigmoidAiCore_Sigmoid` | 2 | 4.181 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_sigmoid_4` | 2 | 4.051 | -0.130 | 1.03× |
| Ascend | `tl_mm_add_sigmoid_7a18b374_kernel` | 1 | 2.499 | -1.683 | 1.67× |
| PTO | `tl_mm_add_sigmoid_2f14ace1_kernel` | 1 | 2.474 | -1.707 | 1.69× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.150 | — | 0.210 | — | 0.002 | — |
| Triton | 0.147 | -0.003 | 0.197 | -0.014 | 0.002 | 0.000 |
| Ascend | 0.183 | +0.034 | 0.715 | +0.505 | 0.002 | 0.000 |
| PTO | 0.185 | +0.035 | 0.700 | +0.490 | 0.002 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.063 | — | 0.545 | — | 0.112 | — |
| Triton | 0.067 | +0.004 | 0.178 | -0.367 | 0.099 | -0.013 |
| Ascend | 0.309 | +0.247 | 0.110 | -0.435 | 0.309 | +0.197 |
| PTO | 0.303 | +0.240 | 0.111 | -0.434 | 0.310 | +0.198 |
