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
| Eager | 20 | 81.928 | 1.00× | 20 | 87.802 | 1.00× | 一致 |
| npugraph_ex | 22 | 85.464 | 0.96× | 22 | 92.756 | 0.95× | 一致 |
| Triton | 24 | 84.630 | 0.97× | 24 | 92.465 | 0.95× | 一致 |
| Ascend | 15 | 67.222 | 1.22× | 15 | 72.495 | 1.21× | 一致 |
| PTO | 15 | 67.263 | 1.22× | 15 | 72.883 | 1.20× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 200/200 | 100.0% | ok |
| npugraph_ex | 220/220 | 100.0% | ok |
| Triton | 240/240 | 100.0% | ok |
| Ascend | 150/150 | 100.0% | ok |
| PTO | 150/150 | 100.0% | ok |

- npugraph_ex · 图输入拷贝 9.629 µs/次，计入总耗时，单独统计。
- Triton · 图输入拷贝 9.908 µs/次，计入总耗时，单独统计。
- Ascend · 图输入拷贝 9.994 µs/次，计入总耗时，单独统计。
- PTO · 图输入拷贝 9.998 µs/次，计入总耗时，单独统计。

### Group 01 · Linear + ReLU

- Linear · 模块 `bot_l.0` · FX 节点 `input_1` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.1` · FX 节点 `input_2` · `dlrm_model.py:91`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.197 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceRelu_Relu_Relu` | 2 | 3.906 | -0.292 | 1.07× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 3.988 | -0.209 | 1.05× |
| Ascend | `tl_mm_add_relu_d9e87436_kernel` | 1 | 2.007 | -2.190 | 2.09× |
| PTO | `tl_mm_add_relu_213ee466_kernel` | 1 | 2.078 | -2.119 | 2.02× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.112 | — | 0.358 | — | 0.002 | — |
| npugraph_ex | 0.113 | +0.001 | 0.260 | -0.098 | 0.002 | 0.000 |
| Triton | 0.116 | +0.004 | 0.276 | -0.082 | 0.002 | 0.000 |
| Ascend | 0.158 | +0.046 | 0.269 | -0.089 | 0.002 | 0.000 |
| PTO | 0.160 | +0.048 | 0.270 | -0.088 | 0.002 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.053 | — | 0.185 | — | 0.300 | — |
| npugraph_ex | 0.056 | +0.004 | 0.186 | +0.001 | 0.149 | -0.151 |
| Triton | 0.055 | +0.002 | 0.239 | +0.054 | 0.149 | -0.151 |
| Ascend | 0.053 | 0.000 | 0.101 | -0.084 | 0.296 | -0.004 |
| PTO | 0.046 | -0.006 | 0.100 | -0.085 | 0.291 | -0.009 |

### Group 02 · Linear + ReLU

- Linear · 模块 `bot_l.2` · FX 节点 `input_3` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.3` · FX 节点 `input_4` · `dlrm_model.py:91`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.856 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceRelu_Relu_Relu` | 2 | 4.481 | -0.375 | 1.08× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 4.558 | -0.298 | 1.07× |
| Ascend | `tl_mm_add_relu_7ef88bd7_kernel` | 1 | 2.415 | -2.441 | 2.01× |
| PTO | `tl_mm_add_relu_38b39776_kernel` | 1 | 2.466 | -2.390 | 1.97× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.228 | — | 0.409 | — | 0.002 | — |
| npugraph_ex | 0.219 | -0.009 | 0.381 | -0.028 | 0.002 | 0.000 |
| Triton | 0.223 | -0.005 | 0.379 | -0.030 | 0.002 | 0.000 |
| Ascend | 0.386 | +0.157 | 0.567 | +0.158 | 0.002 | 0.000 |
| PTO | 0.390 | +0.162 | 0.601 | +0.192 | 0.002 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.048 | — | 0.580 | — | 0.339 | — |
| npugraph_ex | 0.048 | 0.000 | 0.596 | +0.016 | 0.309 | -0.029 |
| Triton | 0.052 | +0.003 | 0.652 | +0.072 | 0.319 | -0.020 |
| Ascend | 0.045 | -0.003 | 0.099 | -0.482 | 0.316 | -0.023 |
| PTO | 0.038 | -0.010 | 0.101 | -0.480 | 0.318 | -0.021 |

### Group 03 · Linear + ReLU + cat + getitem + cat

- Linear · 模块 `bot_l.4` · FX 节点 `input_5` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.5` · FX 节点 `input_6` · `dlrm_model.py:91`
- cat · FX 节点 `cat` · `dlrm_model.py:85` · `t = torch.cat([x] + ly, dim=1).view(batch_size, -1, self.sparse_feature_size)`
- getitem · FX 节点 `zflat` · `dlrm_model.py:87` · `zflat = z[:, self.li, self.lj]`
- cat · FX 节点 `z_1` · `dlrm_model.py:88` · `return torch.cat([x, zflat], dim=1)`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu`<br>`aclnnCat_ConcatD_ConcatD` × 2<br>`aclnnIndex_IndexAiCore_Index` | 5 | 13.941 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceRelu_Relu_Relu`<br>`aclnnCat_ConcatD_ConcatD` × 2<br>`aclnnIndex_IndexAiCore_Index` | 5 | 12.259 | -1.682 | 1.14× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_cat_index_relu_1`<br>`triton_poi_fused_addmm_cat_relu_2` × 4<br>`triton_poi_fused_index_3` | 7 | 11.587 | -2.354 | 1.20× |
| Ascend | `tl_mm_add_relu_9988bf1a_kernel`<br>`aclnnCat_ConcatD_ConcatD`<br>`tl_gather_concat_55e59b49_kernel` | 3 | 10.229 | -3.712 | 1.36× |
| PTO | `tl_mm_add_relu_9f9ba2cc_kernel`<br>`aclnnCat_ConcatD_ConcatD`<br>`tl_gather_concat_0ef7bae7_kernel` | 3 | 10.040 | -3.901 | 1.39× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.215 | — | 0.345 | — | 0.002 | — |
| npugraph_ex | 0.219 | +0.005 | 0.293 | -0.052 | 0.002 | 0.000 |
| Triton | 0.221 | +0.007 | 0.301 | -0.044 | 0.002 | 0.000 |
| Ascend | 0.237 | +0.022 | 0.673 | +0.328 | 0.002 | 0.000 |
| PTO | 0.233 | +0.018 | 0.625 | +0.280 | 0.002 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.741 | — | 2.550 | — | 1.683 | — |
| npugraph_ex | 1.887 | +0.147 | 1.665 | -0.885 | 1.745 | +0.062 |
| Triton | 1.300 | -0.441 | 1.518 | -1.032 | 1.866 | +0.183 |
| Ascend | 3.483 | +1.743 | 0.960 | -1.590 | 1.486 | -0.197 |
| PTO | 3.128 | +1.388 | 0.967 | -1.583 | 1.513 | -0.170 |

### Group 04 · EmbeddingBag

- EmbeddingBag · 模块 `emb_l.0` · FX 节点 `embedding_bag` · `dlrm_model.py:92`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 12.149 | — | — |
| npugraph_ex | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 12.138 | -0.011 | 1.00× |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 12.078 | -0.071 | 1.01× |
| Ascend | `tl_embedding_bag_1e5bf208_kernel` | 1 | 9.326 | -2.822 | 1.30× |
| PTO | `tl_embedding_bag_389c13e9_kernel` | 1 | 9.332 | -2.817 | 1.30× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 8.880 | — | 1.011 | — | 0.007 | — |
| npugraph_ex | 9.038 | +0.158 | 0.488 | -0.523 | 0.007 | 0.000 |
| Triton | 9.048 | +0.167 | 0.498 | -0.513 | 0.007 | 0.000 |
| Ascend | 2.604 | -6.277 | 0.006 | -1.005 | 0.003 | -0.004 |
| PTO | 2.498 | -6.383 | 0.006 | -1.005 | 0.003 | -0.004 |

### Group 05 · EmbeddingBag

- EmbeddingBag · 模块 `emb_l.1` · FX 节点 `embedding_bag_1` · `dlrm_model.py:92`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 12.184 | — | — |
| npugraph_ex | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 11.872 | -0.313 | 1.03× |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 11.797 | -0.387 | 1.03× |
| Ascend | `tl_embedding_bag_28c13a5a_kernel` | 1 | 9.413 | -2.771 | 1.29× |
| PTO | `tl_embedding_bag_68932126_kernel` | 1 | 9.450 | -2.735 | 1.29× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 8.828 | — | 1.081 | — | 0.007 | — |
| npugraph_ex | 9.243 | +0.415 | 0.554 | -0.526 | 0.008 | +0.001 |
| Triton | 9.202 | +0.374 | 0.607 | -0.473 | 0.008 | +0.001 |
| Ascend | 2.697 | -6.131 | 0.006 | -1.075 | 0.003 | -0.004 |
| PTO | 2.469 | -6.359 | 0.006 | -1.075 | 0.003 | -0.004 |

### Group 06 · EmbeddingBag

- EmbeddingBag · 模块 `emb_l.2` · FX 节点 `embedding_bag_2` · `dlrm_model.py:92`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 12.175 | — | — |
| npugraph_ex | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 11.990 | -0.184 | 1.02× |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 11.999 | -0.176 | 1.01× |
| Ascend | `tl_embedding_bag_cde24bfa_kernel` | 1 | 9.103 | -3.071 | 1.34× |
| PTO | `tl_embedding_bag_b18f26c8_kernel` | 1 | 9.122 | -3.053 | 1.33× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 8.689 | — | 1.199 | — | 0.007 | — |
| npugraph_ex | 9.345 | +0.656 | 0.617 | -0.582 | 0.008 | +0.001 |
| Triton | 9.328 | +0.638 | 0.599 | -0.600 | 0.008 | +0.001 |
| Ascend | 2.597 | -6.092 | 0.006 | -1.193 | 0.003 | -0.004 |
| PTO | 2.439 | -6.250 | 0.006 | -1.193 | 0.003 | -0.004 |

### Group 07 · EmbeddingBag

- EmbeddingBag · 模块 `emb_l.3` · FX 节点 `embedding_bag_3` · `dlrm_model.py:92`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 12.076 | — | — |
| npugraph_ex | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 11.964 | -0.111 | 1.01× |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 11.971 | -0.105 | 1.01× |
| Ascend | `tl_embedding_bag_edfc61fc_kernel` | 1 | 9.870 | -2.205 | 1.22× |
| PTO | `tl_embedding_bag_8a85a9e0_kernel` | 1 | 10.016 | -2.060 | 1.21× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 8.851 | — | 1.027 | — | 0.007 | — |
| npugraph_ex | 9.322 | +0.471 | 0.596 | -0.431 | 0.008 | +0.001 |
| Triton | 9.299 | +0.448 | 0.601 | -0.427 | 0.008 | +0.001 |
| Ascend | 2.717 | -6.134 | 0.006 | -1.021 | 0.003 | -0.004 |
| PTO | 2.493 | -6.358 | 0.006 | -1.021 | 0.003 | -0.004 |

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
| Eager | `aclnnBatchMatMul_BatchMatMulV3Nd_BatchMatMulV3` | 1 | 3.372 | — | — |
| npugraph_ex | `aclnnBatchMatMul_BatchMatMulV3Nd_BatchMatMulV3` | 1 | 3.226 | -0.146 | 1.05× |
| Triton | `aclnnBatchMatMul_BatchMatMulV3Nd_BatchMatMulV3` | 1 | 3.149 | -0.222 | 1.07× |
| Ascend | `tl_bmm_285531d1_kernel` | 1 | 3.463 | +0.092 | 0.97× |
| PTO | `tl_bmm_9d293b21_kernel` | 1 | 3.552 | +0.180 | 0.95× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.443 | — | 0.480 | — | 0.002 | — |
| npugraph_ex | 0.431 | -0.013 | 0.474 | -0.007 | 0.002 | 0.000 |
| Triton | 0.422 | -0.022 | 0.341 | -0.139 | 0.002 | 0.000 |
| Ascend | 0.867 | +0.423 | 1.633 | +1.153 | 0.002 | 0.000 |
| PTO | 0.888 | +0.445 | 1.720 | +1.240 | 0.002 | 0.000 |

### Group 11 · Linear + ReLU

- Linear · 模块 `top_l.0` · FX 节点 `input_7` · `dlrm_model.py:94`
- ReLU · 模块 `top_l.1` · FX 节点 `input_8` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.624 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceRelu_Relu_Relu` | 2 | 4.431 | -0.193 | 1.04× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 4.470 | -0.154 | 1.03× |
| Ascend | `tl_mm_add_relu_36f90c53_kernel` | 1 | 2.091 | -2.534 | 2.21× |
| PTO | `tl_mm_add_relu_5a018f89_kernel` | 1 | 2.125 | -2.499 | 2.18× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.133 | — | 0.334 | — | 0.002 | — |
| npugraph_ex | 0.137 | +0.004 | 0.316 | -0.018 | 0.002 | 0.000 |
| Triton | 0.132 | -0.001 | 0.330 | -0.004 | 0.002 | 0.000 |
| Ascend | 0.225 | +0.092 | 0.283 | -0.051 | 0.002 | 0.000 |
| PTO | 0.227 | +0.094 | 0.283 | -0.051 | 0.002 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.049 | — | 0.605 | — | 0.282 | — |
| npugraph_ex | 0.050 | +0.001 | 0.619 | +0.014 | 0.317 | +0.035 |
| Triton | 0.055 | +0.006 | 0.697 | +0.092 | 0.332 | +0.050 |
| Ascend | 0.052 | +0.003 | 0.102 | -0.503 | 0.307 | +0.025 |
| PTO | 0.044 | -0.004 | 0.102 | -0.503 | 0.311 | +0.030 |

### Group 12 · Linear + ReLU

- Linear · 模块 `top_l.2` · FX 节点 `input_9` · `dlrm_model.py:94`
- ReLU · 模块 `top_l.3` · FX 节点 `input_10` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.043 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceRelu_Relu_Relu` | 2 | 3.313 | -0.730 | 1.22× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_4` | 2 | 3.659 | -0.384 | 1.10× |
| Ascend | `tl_mm_add_relu_dea4ac37_kernel` | 1 | 2.404 | -1.639 | 1.68× |
| PTO | `tl_mm_add_relu_8b88e4f7_kernel` | 1 | 2.354 | -1.689 | 1.72× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.214 | — | 0.287 | — | 0.002 | — |
| npugraph_ex | 0.225 | +0.012 | 0.286 | 0.000 | 0.002 | 0.000 |
| Triton | 0.219 | +0.005 | 0.283 | -0.004 | 0.002 | 0.000 |
| Ascend | 0.391 | +0.177 | 0.670 | +0.383 | 0.002 | 0.000 |
| PTO | 0.384 | +0.170 | 0.665 | +0.378 | 0.002 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.052 | — | 0.187 | — | 0.265 | — |
| npugraph_ex | 0.058 | +0.006 | 0.206 | +0.019 | 0.167 | -0.099 |
| Triton | 0.066 | +0.015 | 0.227 | +0.041 | 0.138 | -0.128 |
| Ascend | 0.045 | -0.007 | 0.101 | -0.086 | 0.314 | +0.048 |
| PTO | 0.038 | -0.014 | 0.100 | -0.087 | 0.316 | +0.051 |

### Group 13 · Linear + Sigmoid

- Linear · 模块 `top_l.4` · FX 节点 `input_11` · `dlrm_model.py:94`
- Sigmoid · 模块 `top_l.5` · FX 节点 `input_12` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnSigmoid_SigmoidAiCore_Sigmoid` | 2 | 4.185 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceSigmoid_SigmoidAiCore_Sigmoid` | 2 | 3.548 | -0.637 | 1.18× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_sigmoid_5` | 2 | 3.300 | -0.885 | 1.27× |
| Ascend | `tl_mm_add_sigmoid_88c1d792_kernel` | 1 | 2.179 | -2.006 | 1.92× |
| PTO | `tl_mm_add_sigmoid_f84678a9_kernel` | 1 | 2.349 | -1.836 | 1.78× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.150 | — | 0.227 | — | 0.002 | — |
| npugraph_ex | 0.151 | +0.001 | 0.209 | -0.018 | 0.002 | 0.000 |
| Triton | 0.159 | +0.009 | 0.214 | -0.013 | 0.002 | 0.000 |
| Ascend | 0.165 | +0.015 | 0.638 | +0.411 | 0.002 | 0.000 |
| PTO | 0.179 | +0.029 | 0.694 | +0.467 | 0.002 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.062 | — | 0.531 | — | 0.110 | — |
| npugraph_ex | 0.063 | +0.001 | 0.420 | -0.112 | 0.264 | +0.155 |
| Triton | 0.066 | +0.004 | 0.246 | -0.285 | 0.101 | -0.009 |
| Ascend | 0.265 | +0.203 | 0.096 | -0.436 | 0.166 | +0.056 |
| PTO | 0.259 | +0.197 | 0.096 | -0.435 | 0.297 | +0.187 |

## dlrm/cat-b256

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 主报告任务数 | 主报告耗时 (µs) | 主报告加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 17 | 72.374 | 1.00× | 17 | 77.928 | 1.00× | 一致 |
| npugraph_ex | 19 | 77.779 | 0.93× | 19 | 84.011 | 0.93× | 一致 |
| Triton | 22 | 80.211 | 0.90× | 22 | 87.078 | 0.89× | 一致 |
| Ascend | 13 | 61.035 | 1.19× | 13 | 65.453 | 1.19× | 一致 |
| PTO | 13 | 61.074 | 1.19× | 13 | 66.173 | 1.18× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 170/170 | 100.0% | ok |
| npugraph_ex | 190/190 | 100.0% | ok |
| Triton | 220/220 | 100.0% | ok |
| Ascend | 130/130 | 100.0% | ok |
| PTO | 130/130 | 100.0% | ok |

- npugraph_ex · 图输入拷贝 9.651 µs/次，计入总耗时，单独统计。
- Triton · 图输入拷贝 9.782 µs/次，计入总耗时，单独统计。
- Ascend · 图输入拷贝 9.929 µs/次，计入总耗时，单独统计。
- PTO · 图输入拷贝 10.003 µs/次，计入总耗时，单独统计。

### Group 01 · Linear + ReLU

- Linear · 模块 `bot_l.0` · FX 节点 `input_1` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.1` · FX 节点 `input_2` · `dlrm_model.py:91`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.038 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceRelu_Relu_Relu` | 2 | 3.821 | -0.217 | 1.06× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 3.994 | -0.043 | 1.01× |
| Ascend | `tl_mm_add_relu_d9e87436_kernel` | 1 | 2.033 | -2.005 | 1.99× |
| PTO | `tl_mm_add_relu_213ee466_kernel` | 1 | 2.048 | -1.989 | 1.97× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.113 | — | 0.341 | — | 0.002 | — |
| npugraph_ex | 0.114 | 0.000 | 0.264 | -0.078 | 0.002 | 0.000 |
| Triton | 0.111 | -0.003 | 0.258 | -0.083 | 0.002 | 0.000 |
| Ascend | 0.158 | +0.045 | 0.264 | -0.077 | 0.002 | 0.000 |
| PTO | 0.158 | +0.044 | 0.265 | -0.076 | 0.002 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.051 | — | 0.183 | — | 0.354 | — |
| npugraph_ex | 0.053 | +0.002 | 0.190 | +0.007 | 0.152 | -0.201 |
| Triton | 0.055 | +0.003 | 0.235 | +0.052 | 0.143 | -0.210 |
| Ascend | 0.055 | +0.004 | 0.099 | -0.084 | 0.309 | -0.045 |
| PTO | 0.050 | -0.002 | 0.101 | -0.082 | 0.309 | -0.045 |

### Group 02 · Linear + ReLU

- Linear · 模块 `bot_l.2` · FX 节点 `input_3` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.3` · FX 节点 `input_4` · `dlrm_model.py:91`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.785 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceRelu_Relu_Relu` | 2 | 4.428 | -0.358 | 1.08× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 4.542 | -0.244 | 1.05× |
| Ascend | `tl_mm_add_relu_7ef88bd7_kernel` | 1 | 2.451 | -2.335 | 1.95× |
| PTO | `tl_mm_add_relu_38b39776_kernel` | 1 | 2.473 | -2.313 | 1.94× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.222 | — | 0.409 | — | 0.002 | — |
| npugraph_ex | 0.216 | -0.006 | 0.375 | -0.034 | 0.002 | 0.000 |
| Triton | 0.221 | -0.001 | 0.378 | -0.031 | 0.002 | 0.000 |
| Ascend | 0.390 | +0.168 | 0.590 | +0.181 | 0.002 | 0.000 |
| PTO | 0.391 | +0.170 | 0.589 | +0.180 | 0.002 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.047 | — | 0.586 | — | 0.325 | — |
| npugraph_ex | 0.049 | +0.002 | 0.601 | +0.015 | 0.312 | -0.013 |
| Triton | 0.052 | +0.005 | 0.654 | +0.068 | 0.321 | -0.004 |
| Ascend | 0.045 | -0.002 | 0.101 | -0.485 | 0.316 | -0.009 |
| PTO | 0.038 | -0.009 | 0.102 | -0.484 | 0.319 | -0.006 |

### Group 03 · Linear + ReLU + cat

- Linear · 模块 `bot_l.4` · FX 节点 `input_5` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.5` · FX 节点 `input_6` · `dlrm_model.py:91`
- cat · FX 节点 `z` · `dlrm_model.py:83` · `return torch.cat([x] + ly, dim=1)`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu`<br>`aclnnCat_ConcatD_ConcatD` | 3 | 7.577 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceRelu_Relu_Relu`<br>`aclnnCat_ConcatD_ConcatD` | 3 | 6.717 | -0.860 | 1.13× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_1`<br>`triton_poi_fused_addmm_cat_relu_2` × 4 | 6 | 9.345 | +1.768 | 0.81× |
| Ascend | `tl_mm_add_relu_9988bf1a_kernel`<br>`aclnnCat_ConcatD_ConcatD` | 2 | 5.755 | -1.823 | 1.32× |
| PTO | `tl_mm_add_relu_9f9ba2cc_kernel`<br>`aclnnCat_ConcatD_ConcatD` | 2 | 5.772 | -1.805 | 1.31× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.219 | — | 0.356 | — | 0.002 | — |
| npugraph_ex | 0.217 | -0.002 | 0.297 | -0.058 | 0.002 | 0.000 |
| Triton | 0.221 | +0.002 | 0.304 | -0.051 | 0.002 | 0.000 |
| Ascend | 0.240 | +0.020 | 0.668 | +0.312 | 0.002 | 0.000 |
| PTO | 0.236 | +0.016 | 0.647 | +0.291 | 0.002 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.048 | — | 1.292 | — | 1.305 | — |
| npugraph_ex | 0.057 | +0.009 | 0.928 | -0.364 | 1.435 | +0.130 |
| Triton | 0.060 | +0.013 | 1.564 | +0.272 | 1.721 | +0.416 |
| Ascend | 0.046 | -0.001 | 0.930 | -0.362 | 1.597 | +0.293 |
| PTO | 0.038 | -0.010 | 0.955 | -0.337 | 1.551 | +0.246 |

### Group 04 · EmbeddingBag

- EmbeddingBag · 模块 `emb_l.0` · FX 节点 `embedding_bag` · `dlrm_model.py:92`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 12.084 | — | — |
| npugraph_ex | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 12.220 | +0.137 | 0.99× |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 12.270 | +0.186 | 0.98× |
| Ascend | `tl_embedding_bag_1e5bf208_kernel` | 1 | 9.327 | -2.757 | 1.30× |
| PTO | `tl_embedding_bag_389c13e9_kernel` | 1 | 9.306 | -2.778 | 1.30× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 8.810 | — | 1.099 | — | 0.007 | — |
| npugraph_ex | 9.108 | +0.298 | 0.515 | -0.584 | 0.007 | 0.000 |
| Triton | 9.162 | +0.351 | 0.481 | -0.618 | 0.007 | 0.000 |
| Ascend | 2.627 | -6.184 | 0.006 | -1.093 | 0.003 | -0.004 |
| PTO | 2.527 | -6.283 | 0.006 | -1.093 | 0.003 | -0.004 |

### Group 05 · EmbeddingBag

- EmbeddingBag · 模块 `emb_l.1` · FX 节点 `embedding_bag_1` · `dlrm_model.py:92`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 12.292 | — | — |
| npugraph_ex | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 11.903 | -0.389 | 1.03× |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 11.822 | -0.470 | 1.04× |
| Ascend | `tl_embedding_bag_28c13a5a_kernel` | 1 | 9.407 | -2.886 | 1.31× |
| PTO | `tl_embedding_bag_68932126_kernel` | 1 | 9.396 | -2.896 | 1.31× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 8.805 | — | 1.090 | — | 0.007 | — |
| npugraph_ex | 9.257 | +0.452 | 0.582 | -0.508 | 0.008 | +0.001 |
| Triton | 9.174 | +0.369 | 0.619 | -0.471 | 0.008 | +0.001 |
| Ascend | 2.656 | -6.149 | 0.006 | -1.084 | 0.003 | -0.004 |
| PTO | 2.456 | -6.349 | 0.006 | -1.084 | 0.003 | -0.004 |

### Group 06 · EmbeddingBag

- EmbeddingBag · 模块 `emb_l.2` · FX 节点 `embedding_bag_2` · `dlrm_model.py:92`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 12.053 | — | — |
| npugraph_ex | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 11.988 | -0.065 | 1.01× |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 11.937 | -0.115 | 1.01× |
| Ascend | `tl_embedding_bag_cde24bfa_kernel` | 1 | 9.001 | -3.052 | 1.34× |
| PTO | `tl_embedding_bag_b18f26c8_kernel` | 1 | 9.046 | -3.006 | 1.33× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 8.828 | — | 1.075 | — | 0.007 | — |
| npugraph_ex | 9.332 | +0.503 | 0.602 | -0.474 | 0.008 | +0.001 |
| Triton | 9.260 | +0.432 | 0.586 | -0.489 | 0.008 | +0.001 |
| Ascend | 2.597 | -6.231 | 0.006 | -1.069 | 0.003 | -0.004 |
| PTO | 2.438 | -6.390 | 0.006 | -1.069 | 0.003 | -0.004 |

### Group 07 · EmbeddingBag

- EmbeddingBag · 模块 `emb_l.3` · FX 节点 `embedding_bag_3` · `dlrm_model.py:92`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 12.129 | — | — |
| npugraph_ex | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 11.945 | -0.185 | 1.02× |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 1 | 11.995 | -0.134 | 1.01× |
| Ascend | `tl_embedding_bag_edfc61fc_kernel` | 1 | 9.881 | -2.249 | 1.23× |
| PTO | `tl_embedding_bag_8a85a9e0_kernel` | 1 | 10.086 | -2.043 | 1.20× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 8.723 | — | 1.158 | — | 0.007 | — |
| npugraph_ex | 9.284 | +0.561 | 0.593 | -0.565 | 0.008 | +0.001 |
| Triton | 9.347 | +0.624 | 0.610 | -0.548 | 0.008 | +0.001 |
| Ascend | 2.710 | -6.013 | 0.006 | -1.152 | 0.003 | -0.004 |
| PTO | 2.503 | -6.221 | 0.006 | -1.152 | 0.003 | -0.004 |

### Group 08 · Linear + ReLU

- Linear · 模块 `top_l.0` · FX 节点 `input_7` · `dlrm_model.py:94`
- ReLU · 模块 `top_l.1` · FX 节点 `input_8` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 5.009 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceRelu_Relu_Relu` | 2 | 4.448 | -0.561 | 1.13× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 4.469 | -0.540 | 1.12× |
| Ascend | `tl_mm_add_relu_d41bcd7e_kernel` | 1 | 3.126 | -1.883 | 1.60× |
| PTO | `tl_mm_add_relu_5d449ae4_kernel` | 1 | 3.316 | -1.693 | 1.51× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.251 | — | 0.600 | — | 0.002 | — |
| npugraph_ex | 0.264 | +0.013 | 0.625 | +0.025 | 0.002 | +0.001 |
| Triton | 0.255 | +0.005 | 0.617 | +0.018 | 0.002 | +0.001 |
| Ascend | 0.721 | +0.470 | 1.625 | +1.026 | 0.002 | +0.001 |
| PTO | 0.759 | +0.508 | 1.740 | +1.140 | 0.002 | +0.001 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.048 | — | 0.585 | — | 0.288 | — |
| npugraph_ex | 0.051 | +0.003 | 0.623 | +0.038 | 0.324 | +0.036 |
| Triton | 0.055 | +0.007 | 0.690 | +0.105 | 0.328 | +0.041 |
| Ascend | 0.045 | -0.003 | 0.100 | -0.485 | 0.279 | -0.009 |
| PTO | 0.038 | -0.010 | 0.098 | -0.487 | 0.277 | -0.011 |

### Group 09 · Linear + ReLU

- Linear · 模块 `top_l.2` · FX 节点 `input_9` · `dlrm_model.py:94`
- ReLU · 模块 `top_l.3` · FX 节点 `input_10` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.047 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceRelu_Relu_Relu` | 2 | 3.315 | -0.732 | 1.22× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_3` | 2 | 3.595 | -0.452 | 1.13× |
| Ascend | `tl_mm_add_relu_dea4ac37_kernel` | 1 | 2.347 | -1.700 | 1.72× |
| PTO | `tl_mm_add_relu_8b88e4f7_kernel` | 1 | 2.349 | -1.698 | 1.72× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.215 | — | 0.292 | — | 0.002 | — |
| npugraph_ex | 0.222 | +0.007 | 0.275 | -0.016 | 0.002 | +0.001 |
| Triton | 0.223 | +0.008 | 0.277 | -0.015 | 0.002 | +0.001 |
| Ascend | 0.383 | +0.168 | 0.648 | +0.356 | 0.002 | +0.001 |
| PTO | 0.383 | +0.168 | 0.649 | +0.358 | 0.002 | +0.001 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.053 | — | 0.190 | — | 0.264 | — |
| npugraph_ex | 0.060 | +0.007 | 0.206 | +0.016 | 0.163 | -0.101 |
| Triton | 0.064 | +0.011 | 0.226 | +0.036 | 0.136 | -0.129 |
| Ascend | 0.045 | -0.008 | 0.110 | -0.080 | 0.297 | +0.033 |
| PTO | 0.038 | -0.015 | 0.109 | -0.081 | 0.298 | +0.033 |

### Group 10 · Linear + Sigmoid

- Linear · 模块 `top_l.4` · FX 节点 `input_11` · `dlrm_model.py:94`
- Sigmoid · 模块 `top_l.5` · FX 节点 `input_12` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnSigmoid_SigmoidAiCore_Sigmoid` | 2 | 3.913 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceSigmoid_SigmoidAiCore_Sigmoid` | 2 | 3.574 | -0.340 | 1.09× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_sigmoid_4` | 2 | 3.327 | -0.586 | 1.18× |
| Ascend | `tl_mm_add_sigmoid_88c1d792_kernel` | 1 | 2.197 | -1.716 | 1.78× |
| PTO | `tl_mm_add_sigmoid_f84678a9_kernel` | 1 | 2.377 | -1.537 | 1.65× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.153 | — | 0.220 | — | 0.002 | — |
| npugraph_ex | 0.158 | +0.005 | 0.214 | -0.007 | 0.002 | 0.000 |
| Triton | 0.154 | +0.002 | 0.207 | -0.013 | 0.002 | 0.000 |
| Ascend | 0.166 | +0.013 | 0.636 | +0.416 | 0.002 | 0.000 |
| PTO | 0.182 | +0.029 | 0.697 | +0.477 | 0.002 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.064 | — | 0.584 | — | 0.108 | — |
| npugraph_ex | 0.063 | -0.001 | 0.424 | -0.161 | 0.255 | +0.147 |
| Triton | 0.068 | +0.004 | 0.260 | -0.324 | 0.106 | -0.002 |
| Ascend | 0.265 | +0.201 | 0.101 | -0.483 | 0.178 | +0.070 |
| PTO | 0.262 | +0.198 | 0.103 | -0.482 | 0.302 | +0.194 |
