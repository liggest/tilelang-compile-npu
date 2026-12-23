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
| Eager | 20 | 86.176 | 1.00× | 20 | 92.582 | 1.00× | 一致 |
| npugraph_ex | 22 | 99.928 | 0.86× | 22 | 107.198 | 0.86× | 一致 |
| Triton | 24 | 99.104 | 0.87× | 24 | 107.180 | 0.86× | 一致 |
| Ascend | 12 | 62.751 | 1.37× | 12 | 66.906 | 1.38× | 一致 |
| PTO | 12 | 61.475 | 1.40× | 12 | 65.413 | 1.42× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 200/200 | 100.0% | ok |
| npugraph_ex | 220/220 | 100.0% | ok |
| Triton | 240/240 | 100.0% | ok |
| Ascend | 120/120 | 100.0% | ok |
| PTO | 120/120 | 100.0% | ok |

- npugraph_ex · 图输入拷贝 18.520 µs/次，计入总耗时，单独统计。
- Triton · 图输入拷贝 18.976 µs/次，计入总耗时，单独统计。
- Ascend · 图输入拷贝 18.409 µs/次，计入总耗时，单独统计。
- PTO · 图输入拷贝 18.112 µs/次，计入总耗时，单独统计。

### Group 01 · Linear + ReLU

- Linear · 模块 `bot_l.0` · FX 节点 `input_1` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.1` · FX 节点 `input_2` · `dlrm_model.py:91`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.435 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceRelu_Relu_Relu` | 2 | 4.276 | -0.159 | 1.04× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 4.385 | -0.050 | 1.01× |
| Ascend | `tl_mm_add_relu_d9e87436_kernel` | 1 | 2.133 | -2.302 | 2.08× |
| PTO | `tl_mm_add_relu_213ee466_kernel` | 1 | 2.093 | -2.341 | 2.12× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.111 | — | 0.598 | — | 0.042 | — | 0.339 | — | 0.002 | — | 1.793 | — |
| npugraph_ex | 0.110 | -0.001 | 0.495 | -0.103 | 0.042 | 0.000 | 0.258 | -0.080 | 0.002 | 0.000 | 1.457 | -0.336 |
| Triton | 0.115 | +0.004 | 0.411 | -0.187 | 0.040 | -0.002 | 0.261 | -0.078 | 0.002 | 0.000 | 1.505 | -0.289 |
| Ascend | 0.163 | +0.052 | 0.066 | -0.531 | 0.061 | +0.018 | 0.283 | -0.055 | 0.002 | 0.000 | 0.382 | -1.412 |
| PTO | 0.160 | +0.049 | 0.066 | -0.532 | 0.057 | +0.015 | 0.270 | -0.069 | 0.002 | 0.000 | 0.378 | -1.415 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.053 | — | 0.182 | — | 0.302 | — | 0.989 | — |
| npugraph_ex | 0.054 | +0.001 | 0.186 | +0.004 | 0.150 | -0.151 | 0.509 | -0.480 |
| Triton | 0.063 | +0.011 | 0.257 | +0.075 | 0.160 | -0.141 | 0.695 | -0.294 |
| Ascend | 0.053 | +0.001 | 0.102 | -0.081 | 0.301 | -0.001 | 0.248 | -0.741 |
| PTO | 0.048 | -0.004 | 0.101 | -0.082 | 0.302 | 0.000 | 0.259 | -0.730 |

### Group 02 · Linear + ReLU

- Linear · 模块 `bot_l.2` · FX 节点 `input_3` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.3` · FX 节点 `input_4` · `dlrm_model.py:91`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 5.182 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceRelu_Relu_Relu` | 2 | 4.864 | -0.318 | 1.07× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 5.111 | -0.071 | 1.01× |
| Ascend | `tl_mm_add_relu_7ef88bd7_kernel` | 1 | 2.433 | -2.749 | 2.13× |
| PTO | `tl_mm_add_relu_38b39776_kernel` | 1 | 2.457 | -2.725 | 2.11× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.223 | — | 0.935 | — | 0.070 | — | 0.415 | — | 0.002 | — | 1.993 | — |
| npugraph_ex | 0.219 | -0.004 | 0.786 | -0.149 | 0.069 | -0.001 | 0.387 | -0.028 | 0.002 | 0.000 | 1.567 | -0.426 |
| Triton | 0.220 | -0.002 | 0.797 | -0.138 | 0.069 | -0.001 | 0.397 | -0.019 | 0.002 | 0.000 | 1.553 | -0.440 |
| Ascend | 0.389 | +0.166 | 0.056 | -0.879 | 0.097 | +0.026 | 0.587 | +0.171 | 0.002 | 0.000 | 0.324 | -1.669 |
| PTO | 0.392 | +0.169 | 0.057 | -0.878 | 0.096 | +0.025 | 0.589 | +0.173 | 0.002 | 0.000 | 0.335 | -1.658 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.047 | — | 0.583 | — | 0.331 | — | 0.853 | — |
| npugraph_ex | 0.048 | +0.001 | 0.593 | +0.010 | 0.307 | -0.024 | 0.552 | -0.301 |
| Triton | 0.061 | +0.014 | 0.679 | +0.097 | 0.300 | -0.031 | 0.680 | -0.173 |
| Ascend | 0.044 | -0.002 | 0.100 | -0.483 | 0.302 | -0.029 | 0.237 | -0.616 |
| PTO | 0.038 | -0.009 | 0.098 | -0.484 | 0.304 | -0.026 | 0.262 | -0.591 |

### Group 03 · Linear + ReLU + cat + getitem + cat

- Linear · 模块 `bot_l.4` · FX 节点 `input_5` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.5` · FX 节点 `input_6` · `dlrm_model.py:91`
- cat · FX 节点 `cat` · `dlrm_model.py:85` · `t = torch.cat([x] + ly, dim=1).view(batch_size, -1, self.sparse_feature_size)`
- getitem · FX 节点 `zflat` · `dlrm_model.py:87` · `zflat = z[:, self.li, self.lj]`
- cat · FX 节点 `z_1` · `dlrm_model.py:88` · `return torch.cat([x, zflat], dim=1)`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu`<br>`aclnnCat_ConcatD_ConcatD` × 2<br>`aclnnIndex_IndexAiCore_Index` | 5 | 15.492 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceRelu_Relu_Relu`<br>`aclnnCat_ConcatD_ConcatD` × 2<br>`aclnnIndex_IndexAiCore_Index` | 5 | 14.156 | -1.336 | 1.09× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_cat_index_relu_1`<br>`triton_poi_fused_addmm_cat_relu_2` × 4<br>`triton_poi_fused_index_3` | 7 | 12.953 | -2.538 | 1.20× |
| Ascend | `tl_mm_add_relu_9988bf1a_kernel`<br>`aclnnCat_ConcatD_ConcatD`<br>`tl_gather_concat_55e59b49_kernel` | 3 | 10.880 | -4.612 | 1.42× |
| PTO | `tl_mm_add_relu_9f9ba2cc_kernel`<br>`aclnnCat_ConcatD_ConcatD`<br>`tl_gather_concat_0ef7bae7_kernel` | 3 | 10.499 | -4.992 | 1.48× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.210 | — | 0.749 | — | 0.047 | — | 0.323 | — | 0.001 | — | 1.742 | — |
| npugraph_ex | 0.211 | +0.001 | 0.743 | -0.006 | 0.047 | 0.000 | 0.297 | -0.026 | 0.001 | 0.000 | 1.417 | -0.325 |
| Triton | 0.214 | +0.004 | 0.724 | -0.026 | 0.047 | 0.000 | 0.291 | -0.032 | 0.002 | +0.001 | 1.412 | -0.330 |
| Ascend | 0.223 | +0.013 | 0.052 | -0.697 | 0.079 | +0.032 | 0.608 | +0.285 | 0.002 | +0.001 | 0.241 | -1.500 |
| PTO | 0.223 | +0.013 | 0.053 | -0.696 | 0.077 | +0.030 | 0.625 | +0.302 | 0.002 | +0.001 | 0.243 | -1.499 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.743 | — | 2.543 | — | 1.649 | — | 6.601 | — |
| npugraph_ex | 1.832 | +0.089 | 1.663 | -0.880 | 1.736 | +0.087 | 6.022 | -0.578 |
| Triton | 1.252 | -0.491 | 1.388 | -1.155 | 1.645 | -0.003 | 3.715 | -2.886 |
| Ascend | 3.562 | +1.818 | 0.941 | -1.602 | 1.520 | -0.129 | 2.405 | -4.196 |
| PTO | 3.156 | +1.413 | 0.943 | -1.600 | 1.411 | -0.237 | 2.321 | -4.280 |

### Group 04 · EmbeddingBag + EmbeddingBag + EmbeddingBag + EmbeddingBag

- EmbeddingBag · 模块 `emb_l.0` · FX 节点 `embedding_bag` · `dlrm_model.py:92`
- EmbeddingBag · 模块 `emb_l.1` · FX 节点 `embedding_bag_1` · `dlrm_model.py:92`
- EmbeddingBag · 模块 `emb_l.2` · FX 节点 `embedding_bag_2` · `dlrm_model.py:92`
- EmbeddingBag · 模块 `emb_l.3` · FX 节点 `embedding_bag_3` · `dlrm_model.py:92`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` × 4 | 4 | 50.149 | — | — |
| npugraph_ex | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` × 4 | 4 | 49.402 | -0.747 | 1.02× |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` × 4 | 4 | 49.352 | -0.797 | 1.02× |
| Ascend | `tl_embedding_bag_ee3f7fe4_kernel` | 1 | 23.082 | -27.067 | 2.17× |
| PTO | `tl_embedding_bag_9a60631b_kernel` | 1 | 22.430 | -27.719 | 2.24× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 32.978 | — | 3.828 | — | 0.028 | — | 13.828 | — |
| npugraph_ex | 34.596 | +1.618 | 1.657 | -2.171 | 0.028 | 0.000 | 12.934 | -0.894 |
| Triton | 34.629 | +1.650 | 1.758 | -2.070 | 0.028 | 0.000 | 12.765 | -1.064 |
| Ascend | 4.853 | -28.125 | 0.006 | -3.822 | 0.003 | -0.025 | 21.026 | +7.198 |
| PTO | 4.639 | -28.339 | 0.006 | -3.822 | 0.003 | -0.025 | 20.415 | +6.587 |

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
| Eager | `aclnnBatchMatMul_BatchMatMulV3Nd_BatchMatMulV3` | 1 | 3.594 | — | — |
| npugraph_ex | `aclnnBatchMatMul_BatchMatMulV3Nd_BatchMatMulV3` | 1 | 3.557 | -0.037 | 1.01× |
| Triton | `aclnnBatchMatMul_BatchMatMulV3Nd_BatchMatMulV3` | 1 | 3.564 | -0.030 | 1.01× |
| Ascend | `tl_bmm_285531d1_kernel` | 1 | 3.157 | -0.437 | 1.14× |
| PTO | `tl_bmm_9d293b21_kernel` | 1 | 3.078 | -0.516 | 1.17× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.421 | — | 0.454 | — | 0.133 | — | 0.456 | — | 0.002 | — | 2.418 | — |
| npugraph_ex | 0.408 | -0.013 | 0.440 | -0.014 | 0.141 | +0.008 | 0.447 | -0.009 | 0.002 | 0.000 | 1.995 | -0.423 |
| Triton | 0.401 | -0.019 | 0.457 | +0.003 | 0.139 | +0.006 | 0.316 | -0.140 | 0.002 | 0.000 | 1.949 | -0.469 |
| Ascend | 0.891 | +0.470 | 1.625 | +1.171 | 0.358 | +0.225 | 1.570 | +1.113 | 0.002 | 0.000 | 0.318 | -2.100 |
| PTO | 0.899 | +0.478 | 1.637 | +1.183 | 0.349 | +0.216 | 1.576 | +1.120 | 0.002 | 0.000 | 0.388 | -2.029 |

### Group 08 · Linear + ReLU

- Linear · 模块 `top_l.0` · FX 节点 `input_7` · `dlrm_model.py:94`
- ReLU · 模块 `top_l.1` · FX 节点 `input_8` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.952 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceRelu_Relu_Relu` | 2 | 4.741 | -0.211 | 1.04× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 4.867 | -0.084 | 1.02× |
| Ascend | `tl_mm_add_relu_36f90c53_kernel` | 1 | 2.139 | -2.813 | 2.31× |
| PTO | `tl_mm_add_relu_5a018f89_kernel` | 1 | 2.114 | -2.838 | 2.34× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.133 | — | 0.764 | — | 0.048 | — | 0.337 | — | 0.002 | — | 1.954 | — |
| npugraph_ex | 0.134 | +0.001 | 0.616 | -0.148 | 0.049 | +0.001 | 0.319 | -0.018 | 0.002 | 0.000 | 1.595 | -0.359 |
| Triton | 0.131 | -0.002 | 0.612 | -0.151 | 0.046 | -0.002 | 0.306 | -0.031 | 0.002 | 0.000 | 1.559 | -0.395 |
| Ascend | 0.229 | +0.096 | 0.064 | -0.700 | 0.080 | +0.032 | 0.285 | -0.052 | 0.002 | 0.000 | 0.377 | -1.576 |
| PTO | 0.226 | +0.093 | 0.064 | -0.700 | 0.077 | +0.029 | 0.282 | -0.055 | 0.002 | 0.000 | 0.388 | -1.566 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.049 | — | 0.596 | — | 0.281 | — | 0.842 | — |
| npugraph_ex | 0.047 | -0.002 | 0.588 | -0.008 | 0.303 | +0.022 | 0.524 | -0.317 |
| Triton | 0.061 | +0.013 | 0.655 | +0.059 | 0.298 | +0.017 | 0.689 | -0.153 |
| Ascend | 0.050 | +0.002 | 0.102 | -0.494 | 0.296 | +0.014 | 0.228 | -0.614 |
| PTO | 0.045 | -0.003 | 0.104 | -0.492 | 0.295 | +0.014 | 0.269 | -0.573 |

### Group 09 · Linear + ReLU

- Linear · 模块 `top_l.2` · FX 节点 `input_9` · `dlrm_model.py:94`
- ReLU · 模块 `top_l.3` · FX 节点 `input_10` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.344 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceRelu_Relu_Relu` | 2 | 3.670 | -0.674 | 1.18× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_4` | 2 | 4.167 | -0.177 | 1.04× |
| Ascend | `tl_mm_add_relu_dea4ac37_kernel` | 1 | 2.301 | -2.043 | 1.89× |
| PTO | `tl_mm_add_relu_8b88e4f7_kernel` | 1 | 2.282 | -2.062 | 1.90× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.212 | — | 0.821 | — | 0.059 | — | 0.286 | — | 0.002 | — | 1.719 | — |
| npugraph_ex | 0.216 | +0.004 | 0.798 | -0.022 | 0.060 | +0.001 | 0.282 | -0.004 | 0.002 | 0.000 | 1.450 | -0.269 |
| Triton | 0.216 | +0.004 | 0.816 | -0.005 | 0.059 | 0.000 | 0.279 | -0.007 | 0.002 | 0.000 | 1.461 | -0.259 |
| Ascend | 0.379 | +0.167 | 0.054 | -0.766 | 0.092 | +0.033 | 0.651 | +0.365 | 0.002 | +0.001 | 0.238 | -1.482 |
| PTO | 0.377 | +0.165 | 0.055 | -0.766 | 0.090 | +0.031 | 0.646 | +0.360 | 0.002 | +0.001 | 0.243 | -1.477 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.051 | — | 0.182 | — | 0.263 | — | 0.823 | — |
| npugraph_ex | 0.056 | +0.005 | 0.199 | +0.018 | 0.161 | -0.102 | 0.582 | -0.241 |
| Triton | 0.062 | +0.011 | 0.220 | +0.039 | 0.133 | -0.130 | 0.691 | -0.132 |
| Ascend | 0.045 | -0.006 | 0.098 | -0.083 | 0.301 | +0.039 | 0.199 | -0.625 |
| PTO | 0.038 | -0.013 | 0.101 | -0.081 | 0.300 | +0.037 | 0.221 | -0.603 |

### Group 10 · Linear + Sigmoid

- Linear · 模块 `top_l.4` · FX 节点 `input_11` · `dlrm_model.py:94`
- Sigmoid · 模块 `top_l.5` · FX 节点 `input_12` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnSigmoid_SigmoidAiCore_Sigmoid` | 2 | 4.435 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceSigmoid_SigmoidAiCore_Sigmoid` | 2 | 4.012 | -0.422 | 1.11× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_sigmoid_5` | 2 | 3.805 | -0.630 | 1.17× |
| Ascend | `tl_mm_add_sigmoid_88c1d792_kernel` | 1 | 2.372 | -2.062 | 1.87× |
| PTO | `tl_mm_add_sigmoid_f84678a9_kernel` | 1 | 2.348 | -2.087 | 1.89× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.144 | — | 0.490 | — | 0.037 | — | 0.208 | — | 0.002 | — | 1.778 | — |
| npugraph_ex | 0.145 | +0.001 | 0.468 | -0.022 | 0.037 | 0.000 | 0.195 | -0.013 | 0.002 | 0.000 | 1.494 | -0.284 |
| Triton | 0.150 | +0.007 | 0.493 | +0.003 | 0.037 | 0.000 | 0.204 | -0.004 | 0.002 | 0.000 | 1.522 | -0.255 |
| Ascend | 0.180 | +0.036 | 0.064 | -0.426 | 0.055 | +0.018 | 0.697 | +0.489 | 0.002 | 0.000 | 0.328 | -1.450 |
| PTO | 0.178 | +0.035 | 0.065 | -0.425 | 0.052 | +0.015 | 0.682 | +0.475 | 0.002 | 0.000 | 0.326 | -1.452 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.061 | — | 0.529 | — | 0.090 | — | 0.988 | — |
| npugraph_ex | 0.062 | +0.001 | 0.386 | -0.143 | 0.241 | +0.151 | 0.857 | -0.130 |
| Triton | 0.063 | +0.002 | 0.240 | -0.289 | 0.099 | +0.008 | 0.643 | -0.345 |
| Ascend | 0.262 | +0.200 | 0.096 | -0.433 | 0.306 | +0.216 | 0.288 | -0.700 |
| PTO | 0.259 | +0.198 | 0.098 | -0.430 | 0.301 | +0.211 | 0.279 | -0.709 |

## dlrm/cat-b256

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 主报告任务数 | 主报告耗时 (µs) | 主报告加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 17 | 76.313 | 1.00× | 17 | 81.772 | 1.00× | 一致 |
| npugraph_ex | 19 | 91.069 | 0.84× | 19 | 97.083 | 0.84× | 一致 |
| Triton | 22 | 94.268 | 0.81× | 22 | 101.525 | 0.81× | 一致 |
| Ascend | 10 | 57.639 | 1.32× | 10 | 59.490 | 1.37× | 一致 |
| PTO | 10 | 54.509 | 1.40× | 10 | 58.394 | 1.40× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 170/170 | 100.0% | ok |
| npugraph_ex | 190/190 | 100.0% | ok |
| Triton | 220/220 | 100.0% | ok |
| Ascend | 100/100 | 100.0% | ok |
| PTO | 100/100 | 100.0% | ok |

- npugraph_ex · 图输入拷贝 18.420 µs/次，计入总耗时，单独统计。
- Triton · 图输入拷贝 18.852 µs/次，计入总耗时，单独统计。
- Ascend · 图输入拷贝 18.948 µs/次，计入总耗时，单独统计。
- PTO · 图输入拷贝 18.745 µs/次，计入总耗时，单独统计。

### Group 01 · Linear + ReLU

- Linear · 模块 `bot_l.0` · FX 节点 `input_1` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.1` · FX 节点 `input_2` · `dlrm_model.py:91`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.310 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceRelu_Relu_Relu` | 2 | 4.102 | -0.207 | 1.05× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 4.358 | +0.048 | 0.99× |
| Ascend | `tl_mm_add_relu_d9e87436_kernel` | 1 | 2.055 | -2.255 | 2.10× |
| PTO | `tl_mm_add_relu_213ee466_kernel` | 1 | 2.004 | -2.305 | 2.15× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.109 | — | 0.564 | — | 0.042 | — | 0.323 | — | 0.002 | — | 1.776 | — |
| npugraph_ex | 0.109 | 0.000 | 0.361 | -0.203 | 0.042 | 0.000 | 0.258 | -0.065 | 0.002 | 0.000 | 1.444 | -0.332 |
| Triton | 0.108 | -0.001 | 0.534 | -0.030 | 0.038 | -0.004 | 0.247 | -0.076 | 0.002 | 0.000 | 1.409 | -0.366 |
| Ascend | 0.156 | +0.047 | 0.064 | -0.500 | 0.058 | +0.017 | 0.260 | -0.062 | 0.002 | 0.000 | 0.366 | -1.410 |
| PTO | 0.155 | +0.046 | 0.064 | -0.500 | 0.056 | +0.015 | 0.256 | -0.067 | 0.002 | 0.000 | 0.386 | -1.390 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.051 | — | 0.178 | — | 0.356 | — | 0.893 | — |
| npugraph_ex | 0.054 | +0.004 | 0.184 | +0.006 | 0.147 | -0.209 | 0.509 | -0.384 |
| Triton | 0.063 | +0.013 | 0.255 | +0.076 | 0.149 | -0.207 | 0.695 | -0.198 |
| Ascend | 0.054 | +0.003 | 0.100 | -0.079 | 0.304 | -0.052 | 0.234 | -0.659 |
| PTO | 0.046 | -0.004 | 0.098 | -0.081 | 0.303 | -0.053 | 0.257 | -0.636 |

### Group 02 · Linear + ReLU

- Linear · 模块 `bot_l.2` · FX 节点 `input_3` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.3` · FX 节点 `input_4` · `dlrm_model.py:91`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 5.087 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceRelu_Relu_Relu` | 2 | 4.892 | -0.194 | 1.04× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 5.089 | +0.002 | 1.00× |
| Ascend | `tl_mm_add_relu_7ef88bd7_kernel` | 1 | 2.457 | -2.630 | 2.07× |
| PTO | `tl_mm_add_relu_38b39776_kernel` | 1 | 2.390 | -2.697 | 2.13× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.219 | — | 0.904 | — | 0.069 | — | 0.398 | — | 0.002 | — | 1.914 | — |
| npugraph_ex | 0.218 | -0.002 | 0.816 | -0.089 | 0.069 | -0.001 | 0.391 | -0.007 | 0.002 | 0.000 | 1.546 | -0.369 |
| Triton | 0.219 | 0.000 | 0.794 | -0.110 | 0.068 | -0.001 | 0.396 | -0.002 | 0.002 | 0.000 | 1.547 | -0.367 |
| Ascend | 0.392 | +0.173 | 0.056 | -0.848 | 0.098 | +0.029 | 0.580 | +0.183 | 0.002 | 0.000 | 0.315 | -1.599 |
| PTO | 0.391 | +0.172 | 0.057 | -0.847 | 0.096 | +0.027 | 0.569 | +0.171 | 0.002 | 0.000 | 0.323 | -1.592 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.047 | — | 0.576 | — | 0.331 | — | 0.874 | — |
| npugraph_ex | 0.049 | +0.002 | 0.603 | +0.026 | 0.314 | -0.017 | 0.563 | -0.311 |
| Triton | 0.059 | +0.013 | 0.668 | +0.092 | 0.298 | -0.033 | 0.664 | -0.210 |
| Ascend | 0.045 | -0.002 | 0.100 | -0.476 | 0.315 | -0.016 | 0.237 | -0.638 |
| PTO | 0.038 | -0.009 | 0.101 | -0.475 | 0.315 | -0.016 | 0.262 | -0.612 |

### Group 03 · Linear + ReLU + cat

- Linear · 模块 `bot_l.4` · FX 节点 `input_5` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.5` · FX 节点 `input_6` · `dlrm_model.py:91`
- cat · FX 节点 `z` · `dlrm_model.py:83` · `return torch.cat([x] + ly, dim=1)`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu`<br>`aclnnCat_ConcatD_ConcatD` | 3 | 8.332 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceRelu_Relu_Relu`<br>`aclnnCat_ConcatD_ConcatD` | 3 | 7.689 | -0.643 | 1.08× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_1`<br>`triton_poi_fused_addmm_cat_relu_2` × 4 | 6 | 10.851 | +2.519 | 0.77× |
| Ascend | `tl_mm_add_relu_9988bf1a_kernel`<br>`aclnnCat_ConcatD_ConcatD` | 2 | 6.324 | -2.008 | 1.32× |
| PTO | `tl_mm_add_relu_9f9ba2cc_kernel`<br>`aclnnCat_ConcatD_ConcatD` | 2 | 6.268 | -2.064 | 1.33× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.216 | — | 0.684 | — | 0.048 | — | 0.318 | — | 0.002 | — | 1.765 | — |
| npugraph_ex | 0.212 | -0.004 | 0.725 | +0.041 | 0.047 | -0.001 | 0.287 | -0.030 | 0.001 | -0.001 | 1.421 | -0.345 |
| Triton | 0.215 | -0.001 | 0.768 | +0.084 | 0.047 | -0.001 | 0.304 | -0.014 | 0.002 | 0.000 | 1.423 | -0.343 |
| Ascend | 0.231 | +0.015 | 0.054 | -0.630 | 0.081 | +0.033 | 0.643 | +0.325 | 0.002 | 0.000 | 0.261 | -1.504 |
| PTO | 0.228 | +0.012 | 0.054 | -0.630 | 0.079 | +0.031 | 0.635 | +0.318 | 0.002 | 0.000 | 0.262 | -1.504 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.047 | — | 1.229 | — | 1.414 | — | 2.784 | — |
| npugraph_ex | 0.054 | +0.007 | 0.863 | -0.365 | 1.385 | -0.029 | 2.580 | -0.205 |
| Triton | 0.126 | +0.079 | 1.363 | +0.135 | 1.573 | +0.158 | 3.182 | +0.397 |
| Ascend | 0.047 | 0.000 | 0.945 | -0.284 | 1.481 | +0.067 | 2.168 | -0.616 |
| PTO | 0.038 | -0.009 | 0.933 | -0.295 | 1.431 | +0.017 | 2.123 | -0.661 |

### Group 04 · EmbeddingBag + EmbeddingBag + EmbeddingBag + EmbeddingBag

- EmbeddingBag · 模块 `emb_l.0` · FX 节点 `embedding_bag` · `dlrm_model.py:92`
- EmbeddingBag · 模块 `emb_l.1` · FX 节点 `embedding_bag_1` · `dlrm_model.py:92`
- EmbeddingBag · 模块 `emb_l.2` · FX 节点 `embedding_bag_2` · `dlrm_model.py:92`
- EmbeddingBag · 模块 `emb_l.3` · FX 节点 `embedding_bag_3` · `dlrm_model.py:92`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` × 4 | 4 | 50.272 | — | — |
| npugraph_ex | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` × 4 | 4 | 49.524 | -0.748 | 1.02× |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` × 4 | 4 | 49.392 | -0.880 | 1.02× |
| Ascend | `tl_embedding_bag_ee3f7fe4_kernel` | 1 | 21.845 | -28.427 | 2.30× |
| PTO | `tl_embedding_bag_9a60631b_kernel` | 1 | 21.345 | -28.927 | 2.36× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 33.007 | — | 3.851 | — | 0.028 | — | 13.931 | — |
| npugraph_ex | 34.684 | +1.677 | 1.695 | -2.157 | 0.028 | 0.000 | 12.923 | -1.008 |
| Triton | 34.617 | +1.610 | 1.664 | -2.187 | 0.028 | 0.000 | 12.862 | -1.069 |
| Ascend | 4.657 | -28.350 | 0.006 | -3.845 | 0.003 | -0.025 | 19.864 | +5.933 |
| PTO | 4.519 | -28.488 | 0.006 | -3.845 | 0.003 | -0.025 | 19.361 | +5.430 |

### Group 05 · Linear + ReLU

- Linear · 模块 `top_l.0` · FX 节点 `input_7` · `dlrm_model.py:94`
- ReLU · 模块 `top_l.1` · FX 节点 `input_8` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 5.243 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceRelu_Relu_Relu` | 2 | 4.808 | -0.435 | 1.09× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 4.971 | -0.272 | 1.05× |
| Ascend | `tl_mm_add_relu_d41bcd7e_kernel` | 1 | 3.163 | -2.080 | 1.66× |
| PTO | `tl_mm_add_relu_5d449ae4_kernel` | 1 | 3.192 | -2.051 | 1.64× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.247 | — | 1.118 | — | 0.078 | — | 0.586 | — | 0.001 | — | 1.867 | — |
| npugraph_ex | 0.257 | +0.010 | 1.187 | +0.069 | 0.081 | +0.003 | 0.616 | +0.030 | 0.002 | +0.001 | 1.634 | -0.234 |
| Triton | 0.247 | 0.000 | 1.204 | +0.086 | 0.077 | -0.001 | 0.612 | +0.026 | 0.001 | 0.000 | 1.565 | -0.302 |
| Ascend | 0.735 | +0.489 | 0.054 | -1.064 | 0.263 | +0.185 | 1.656 | +1.070 | 0.002 | +0.001 | 0.338 | -1.529 |
| PTO | 0.738 | +0.492 | 0.055 | -1.063 | 0.262 | +0.185 | 1.658 | +1.072 | 0.002 | +0.001 | 0.325 | -1.542 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.048 | — | 0.593 | — | 0.286 | — | 0.883 | — |
| npugraph_ex | 0.049 | +0.001 | 0.605 | +0.012 | 0.312 | +0.027 | 0.565 | -0.318 |
| Triton | 0.062 | +0.015 | 0.672 | +0.079 | 0.307 | +0.021 | 0.700 | -0.183 |
| Ascend | 0.045 | -0.003 | 0.097 | -0.497 | 0.312 | +0.026 | 0.238 | -0.645 |
| PTO | 0.038 | -0.010 | 0.098 | -0.496 | 0.312 | +0.027 | 0.269 | -0.614 |

### Group 06 · Linear + ReLU

- Linear · 模块 `top_l.2` · FX 节点 `input_9` · `dlrm_model.py:94`
- ReLU · 模块 `top_l.3` · FX 节点 `input_10` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.317 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceRelu_Relu_Relu` | 2 | 3.623 | -0.695 | 1.19× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_3` | 2 | 4.087 | -0.230 | 1.06× |
| Ascend | `tl_mm_add_relu_dea4ac37_kernel` | 1 | 2.320 | -1.997 | 1.86× |
| PTO | `tl_mm_add_relu_8b88e4f7_kernel` | 1 | 2.245 | -2.073 | 1.92× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.212 | — | 0.768 | — | 0.059 | — | 0.276 | — | 0.002 | — | 1.776 | — |
| npugraph_ex | 0.212 | -0.001 | 0.790 | +0.022 | 0.059 | 0.000 | 0.265 | -0.011 | 0.001 | 0.000 | 1.429 | -0.347 |
| Triton | 0.216 | +0.003 | 0.786 | +0.018 | 0.059 | 0.000 | 0.266 | -0.010 | 0.002 | 0.000 | 1.454 | -0.323 |
| Ascend | 0.381 | +0.169 | 0.055 | -0.713 | 0.092 | +0.033 | 0.648 | +0.371 | 0.002 | 0.000 | 0.249 | -1.528 |
| PTO | 0.372 | +0.160 | 0.054 | -0.713 | 0.089 | +0.030 | 0.636 | +0.360 | 0.002 | 0.000 | 0.248 | -1.528 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.053 | — | 0.186 | — | 0.253 | — | 0.836 | — |
| npugraph_ex | 0.054 | +0.001 | 0.194 | +0.007 | 0.160 | -0.093 | 0.550 | -0.285 |
| Triton | 0.062 | +0.009 | 0.216 | +0.030 | 0.131 | -0.122 | 0.689 | -0.147 |
| Ascend | 0.045 | -0.008 | 0.106 | -0.080 | 0.298 | +0.044 | 0.197 | -0.639 |
| PTO | 0.038 | -0.015 | 0.108 | -0.078 | 0.299 | +0.046 | 0.221 | -0.615 |

### Group 07 · Linear + Sigmoid

- Linear · 模块 `top_l.4` · FX 节点 `input_11` · `dlrm_model.py:94`
- Sigmoid · 模块 `top_l.5` · FX 节点 `input_12` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnSigmoid_SigmoidAiCore_Sigmoid` | 2 | 4.211 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnInplaceSigmoid_SigmoidAiCore_Sigmoid` | 2 | 4.025 | -0.186 | 1.05× |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_sigmoid_4` | 2 | 3.925 | -0.285 | 1.07× |
| Ascend | `tl_mm_add_sigmoid_88c1d792_kernel` | 1 | 2.378 | -1.833 | 1.77× |
| PTO | `tl_mm_add_sigmoid_f84678a9_kernel` | 1 | 2.204 | -2.006 | 1.91× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.150 | — | 0.473 | — | 0.038 | — | 0.207 | — | 0.002 | — | 1.814 | — |
| npugraph_ex | 0.149 | -0.001 | 0.486 | +0.013 | 0.038 | 0.000 | 0.207 | 0.000 | 0.002 | 0.000 | 1.528 | -0.287 |
| Triton | 0.151 | +0.001 | 0.493 | +0.020 | 0.037 | -0.001 | 0.202 | -0.005 | 0.002 | 0.000 | 1.546 | -0.269 |
| Ascend | 0.180 | +0.031 | 0.064 | -0.409 | 0.055 | +0.016 | 0.701 | +0.494 | 0.002 | 0.000 | 0.327 | -1.487 |
| PTO | 0.169 | +0.020 | 0.061 | -0.412 | 0.049 | +0.011 | 0.652 | +0.445 | 0.002 | 0.000 | 0.308 | -1.506 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.063 | — | 0.530 | — | 0.104 | — | 0.859 | — |
| npugraph_ex | 0.062 | -0.001 | 0.388 | -0.142 | 0.213 | +0.109 | 0.857 | -0.002 |
| Triton | 0.064 | +0.001 | 0.254 | -0.276 | 0.101 | -0.003 | 0.713 | -0.146 |
| Ascend | 0.263 | +0.200 | 0.099 | -0.431 | 0.302 | +0.198 | 0.286 | -0.573 |
| PTO | 0.256 | +0.193 | 0.098 | -0.432 | 0.168 | +0.064 | 0.278 | -0.581 |
