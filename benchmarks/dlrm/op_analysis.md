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
| Eager | 20 | 86.600 | 1.00× | 20 | 91.900 | 1.00× | 一致 |
| Triton | 22 | 83.959 | 1.03× | 22 | 90.500 | 1.02× | 一致 |
| Ascend | 10 | 39.917 | 2.17× | 10 | 42.540 | 2.16× | 一致 |
| PTO | 10 | 40.223 | 2.15× | 10 | 43.843 | 2.10× | 一致 |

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
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.357 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 4.333 | -0.024 | 1.01× |
| Ascend | `tl_mm_add_relu_d9e87436_kernel` | 1 | 2.203 | -2.153 | 1.98× |
| PTO | `tl_mm_add_relu_213ee466_kernel` | 1 | 2.348 | -2.009 | 1.86× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.109 | — | 0.595 | — | 0.042 | — | 0.343 | — | 0.002 | — | 1.716 | — |
| Triton | 0.110 | +0.001 | 0.512 | -0.083 | 0.038 | -0.003 | 0.307 | -0.037 | 0.002 | 0.000 | 1.875 | +0.159 |
| Ascend | 0.163 | +0.054 | 0.066 | -0.528 | 0.061 | +0.019 | 0.313 | -0.030 | 0.002 | 0.000 | 0.612 | -1.104 |
| PTO | 0.166 | +0.056 | 0.069 | -0.526 | 0.060 | +0.018 | 0.308 | -0.035 | 0.002 | 0.000 | 0.840 | -0.876 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.052 | — | 0.187 | — | 0.289 | — | 0.954 | — |
| Triton | 0.066 | +0.014 | 0.285 | +0.098 | 0.163 | -0.126 | 0.953 | -0.002 |
| Ascend | 0.063 | +0.011 | 0.102 | -0.085 | 0.271 | -0.017 | 0.328 | -0.626 |
| PTO | 0.045 | -0.007 | 0.107 | -0.080 | 0.270 | -0.019 | 0.544 | -0.411 |

### Group 02 · Linear + ReLU

- Linear · 模块 `bot_l.2` · FX 节点 `input_3` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.3` · FX 节点 `input_4` · `dlrm_model.py:91`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 5.099 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 5.378 | +0.279 | 0.95× |
| Ascend | `tl_mm_add_relu_7ef88bd7_kernel` | 1 | 2.594 | -2.506 | 1.97× |
| PTO | `tl_mm_add_relu_38b39776_kernel` | 1 | 3.248 | -1.852 | 1.57× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.223 | — | 0.922 | — | 0.071 | — | 0.403 | — | 0.002 | — | 1.959 | — |
| Triton | 0.226 | +0.002 | 0.940 | +0.018 | 0.070 | 0.000 | 0.399 | -0.004 | 0.002 | 0.000 | 2.077 | +0.117 |
| Ascend | 0.406 | +0.183 | 0.058 | -0.864 | 0.100 | +0.029 | 0.665 | +0.262 | 0.002 | 0.000 | 0.669 | -1.290 |
| PTO | 0.430 | +0.206 | 0.063 | -0.859 | 0.105 | +0.035 | 0.627 | +0.224 | 0.002 | 0.000 | 1.366 | -0.594 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.047 | — | 0.553 | — | 0.324 | — | 0.847 | — |
| Triton | 0.059 | +0.012 | 0.638 | +0.085 | 0.285 | -0.038 | 0.879 | +0.031 |
| Ascend | 0.045 | -0.002 | 0.102 | -0.451 | 0.308 | -0.016 | 0.418 | -0.429 |
| PTO | 0.038 | -0.009 | 0.102 | -0.451 | 0.304 | -0.020 | 1.025 | +0.177 |

### Group 03 · Linear + ReLU + cat + getitem + cat

- Linear · 模块 `bot_l.4` · FX 节点 `input_5` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.5` · FX 节点 `input_6` · `dlrm_model.py:91`
- cat · FX 节点 `cat` · `dlrm_model.py:85` · `t = torch.cat([x] + ly, dim=1).view(batch_size, -1, self.sparse_feature_size)`
- getitem · FX 节点 `zflat` · `dlrm_model.py:87` · `zflat = z[:, self.li, self.lj]`
- cat · FX 节点 `z_1` · `dlrm_model.py:88` · `return torch.cat([x, zflat], dim=1)`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu`<br>`aclnnCat_ConcatD_ConcatD` × 2<br>`aclnnIndex_IndexAiCore_Index` | 5 | 15.060 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_cat_index_relu_1`<br>`triton_poi_fused_addmm_cat_relu_2` × 4<br>`triton_poi_fused_index_3` | 7 | 13.477 | -1.583 | 1.12× |
| Ascend | `tl_mm_add_relu_9988bf1a_kernel`<br>`aclnnCat_ConcatD_ConcatD`<br>`tl_gather_concat_55e59b49_kernel` | 3 | 10.174 | -4.886 | 1.48× |
| PTO | `tl_mm_add_relu_9f9ba2cc_kernel`<br>`aclnnCat_ConcatD_ConcatD`<br>`tl_gather_concat_0ef7bae7_kernel` | 3 | 10.263 | -4.797 | 1.47× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.209 | — | 0.753 | — | 0.047 | — | 0.317 | — | 0.001 | — | 1.692 | — |
| Triton | 0.217 | +0.007 | 0.640 | -0.113 | 0.047 | +0.001 | 0.324 | +0.007 | 0.002 | 0.000 | 1.875 | +0.183 |
| Ascend | 0.224 | +0.015 | 0.053 | -0.700 | 0.079 | +0.032 | 0.614 | +0.298 | 0.002 | +0.001 | 0.447 | -1.245 |
| PTO | 0.229 | +0.020 | 0.055 | -0.698 | 0.079 | +0.032 | 0.613 | +0.296 | 0.002 | +0.001 | 0.518 | -1.174 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.754 | — | 2.384 | — | 1.618 | — | 6.434 | — |
| Triton | 1.227 | -0.527 | 1.406 | -0.978 | 1.562 | -0.056 | 5.001 | -1.433 |
| Ascend | 2.914 | +1.161 | 1.303 | -1.081 | 1.371 | -0.247 | 3.084 | -3.350 |
| PTO | 2.901 | +1.148 | 1.268 | -1.116 | 1.432 | -0.186 | 3.042 | -3.391 |

### Group 04 · EmbeddingBag + EmbeddingBag + EmbeddingBag + EmbeddingBag

- EmbeddingBag · 模块 `emb_l.0` · FX 节点 `embedding_bag` · `dlrm_model.py:92`
- EmbeddingBag · 模块 `emb_l.1` · FX 节点 `embedding_bag_1` · `dlrm_model.py:92`
- EmbeddingBag · 模块 `emb_l.2` · FX 节点 `embedding_bag_2` · `dlrm_model.py:92`
- EmbeddingBag · 模块 `emb_l.3` · FX 节点 `embedding_bag_3` · `dlrm_model.py:92`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` × 4 | 4 | 50.171 | — | — |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` × 4 | 4 | 50.205 | +0.034 | 1.00× |
| Ascend | `tl_embedding_bag_ee3f7fe4_kernel` | 1 | 17.347 | -32.825 | 2.89× |
| PTO | `tl_embedding_bag_9a60631b_kernel` | 1 | 16.900 | -33.272 | 2.97× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 32.932 | — | 3.697 | — | 0.028 | — | 13.973 | — |
| Triton | 33.477 | +0.544 | 3.806 | +0.109 | 0.028 | 0.000 | 13.332 | -0.641 |
| Ascend | 4.775 | -28.158 | 0.006 | -3.691 | 0.003 | -0.025 | 16.321 | +2.348 |
| PTO | 4.620 | -28.313 | 0.006 | -3.691 | 0.003 | -0.025 | 15.699 | +1.726 |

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
| Eager | `aclnnBatchMatMul_BatchMatMulV3Nd_BatchMatMulV3` | 1 | 3.566 | — | — |
| Triton | `aclnnBatchMatMul_BatchMatMulV3Nd_BatchMatMulV3` | 1 | 3.489 | -0.076 | 1.02× |
| Ascend | `tl_bmm_285531d1_kernel` | 1 | 3.255 | -0.311 | 1.10× |
| PTO | `tl_bmm_9d293b21_kernel` | 1 | 3.216 | -0.350 | 1.11× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.410 | — | 0.463 | — | 0.128 | — | 0.522 | — | 0.002 | — | 2.344 | — |
| Triton | 0.417 | +0.007 | 0.499 | +0.037 | 0.132 | +0.004 | 0.342 | -0.180 | 0.002 | 0.000 | 2.357 | +0.013 |
| Ascend | 0.795 | +0.385 | 1.590 | +1.128 | 0.337 | +0.209 | 1.565 | +1.043 | 0.002 | 0.000 | 0.784 | -1.560 |
| PTO | 0.832 | +0.422 | 1.645 | +1.183 | 0.345 | +0.216 | 1.660 | +1.137 | 0.002 | 0.000 | 0.915 | -1.429 |

### Group 08 · Linear + ReLU

- Linear · 模块 `top_l.0` · FX 节点 `input_7` · `dlrm_model.py:94`
- ReLU · 模块 `top_l.1` · FX 节点 `input_8` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.916 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 5.069 | +0.153 | 0.97× |
| Ascend | `tl_mm_add_relu_36f90c53_kernel` | 1 | 2.475 | -2.441 | 1.99× |
| PTO | `tl_mm_add_relu_5a018f89_kernel` | 1 | 3.040 | -1.876 | 1.62× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.132 | — | 0.750 | — | 0.048 | — | 0.327 | — | 0.002 | — | 1.913 | — |
| Triton | 0.138 | +0.007 | 0.766 | +0.016 | 0.048 | +0.001 | 0.345 | +0.018 | 0.002 | 0.000 | 1.937 | +0.024 |
| Ascend | 0.248 | +0.116 | 0.069 | -0.681 | 0.086 | +0.038 | 0.403 | +0.076 | 0.002 | 0.000 | 0.852 | -1.061 |
| PTO | 0.242 | +0.111 | 0.068 | -0.682 | 0.082 | +0.034 | 0.331 | +0.004 | 0.002 | 0.000 | 1.553 | -0.360 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.049 | — | 0.587 | — | 0.283 | — | 0.867 | — |
| Triton | 0.059 | +0.011 | 0.623 | +0.037 | 0.289 | +0.006 | 0.918 | +0.051 |
| Ascend | 0.057 | +0.009 | 0.103 | -0.484 | 0.303 | +0.020 | 0.417 | -0.449 |
| PTO | 0.040 | -0.008 | 0.097 | -0.490 | 0.298 | +0.015 | 1.000 | +0.133 |

### Group 09 · Linear + ReLU

- Linear · 模块 `top_l.2` · FX 节点 `input_9` · `dlrm_model.py:94`
- ReLU · 模块 `top_l.3` · FX 节点 `input_10` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.263 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_4` | 2 | 4.441 | +0.178 | 0.96× |
| Ascend | `tl_mm_add_relu_dea4ac37_kernel` | 1 | 2.307 | -1.957 | 1.85× |
| PTO | `tl_mm_add_relu_8b88e4f7_kernel` | 1 | 2.422 | -1.841 | 1.76× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.212 | — | 0.825 | — | 0.059 | — | 0.288 | — | 0.001 | — | 1.669 | — |
| Triton | 0.216 | +0.005 | 0.785 | -0.040 | 0.059 | 0.000 | 0.293 | +0.005 | 0.002 | 0.000 | 1.696 | +0.027 |
| Ascend | 0.376 | +0.164 | 0.054 | -0.771 | 0.091 | +0.032 | 0.641 | +0.353 | 0.002 | +0.001 | 0.469 | -1.200 |
| PTO | 0.392 | +0.181 | 0.057 | -0.768 | 0.094 | +0.035 | 0.669 | +0.380 | 0.002 | +0.001 | 0.520 | -1.149 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.050 | — | 0.183 | — | 0.246 | — | 0.850 | — |
| Triton | 0.062 | +0.012 | 0.221 | +0.038 | 0.133 | -0.113 | 1.004 | +0.154 |
| Ascend | 0.045 | -0.006 | 0.122 | -0.061 | 0.312 | +0.066 | 0.314 | -0.536 |
| PTO | 0.038 | -0.012 | 0.110 | -0.073 | 0.315 | +0.069 | 0.353 | -0.497 |

### Group 10 · Linear + Sigmoid

- Linear · 模块 `top_l.4` · FX 节点 `input_11` · `dlrm_model.py:94`
- Sigmoid · 模块 `top_l.5` · FX 节点 `input_12` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnSigmoid_SigmoidAiCore_Sigmoid` | 2 | 4.467 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_sigmoid_5` | 2 | 4.107 | -0.359 | 1.09× |
| Ascend | `tl_mm_add_sigmoid_88c1d792_kernel` | 1 | 2.185 | -2.282 | 2.04× |
| PTO | `tl_mm_add_sigmoid_f84678a9_kernel` | 1 | 2.406 | -2.061 | 1.86× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.144 | — | 0.490 | — | 0.037 | — | 0.207 | — | 0.002 | — | 1.743 | — |
| Triton | 0.145 | +0.001 | 0.505 | +0.015 | 0.035 | -0.002 | 0.203 | -0.004 | 0.002 | 0.000 | 1.767 | +0.024 |
| Ascend | 0.167 | +0.022 | 0.059 | -0.431 | 0.050 | +0.013 | 0.658 | +0.451 | 0.002 | 0.000 | 0.570 | -1.173 |
| PTO | 0.181 | +0.037 | 0.066 | -0.425 | 0.053 | +0.016 | 0.703 | +0.496 | 0.002 | 0.000 | 0.705 | -1.038 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.061 | — | 0.517 | — | 0.110 | — | 1.005 | — |
| Triton | 0.070 | +0.009 | 0.176 | -0.341 | 0.097 | -0.012 | 0.892 | -0.113 |
| Ascend | 0.254 | +0.193 | 0.108 | -0.409 | 0.235 | +0.125 | 0.358 | -0.647 |
| PTO | 0.251 | +0.190 | 0.114 | -0.403 | 0.240 | +0.131 | 0.416 | -0.588 |

## dlrm/cat-b256

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 常规任务数 | 常规耗时 (µs) | 常规加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 17 | 76.857 | 1.00× | 17 | 82.347 | 1.00× | 一致 |
| Triton | 20 | 79.071 | 0.97× | 20 | 85.367 | 0.96× | 一致 |
| Ascend | 8 | 34.311 | 2.24× | 8 | 38.707 | 2.13× | 一致 |
| PTO | 8 | 33.224 | 2.31× | 8 | 36.764 | 2.24× | 一致 |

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
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.481 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 4.349 | -0.132 | 1.03× |
| Ascend | `tl_mm_add_relu_d9e87436_kernel` | 1 | 2.628 | -1.853 | 1.70× |
| PTO | `tl_mm_add_relu_213ee466_kernel` | 1 | 2.462 | -2.018 | 1.82× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.109 | — | 0.590 | — | 0.042 | — | 0.354 | — | 0.002 | — | 1.733 | — |
| Triton | 0.108 | -0.001 | 0.645 | +0.054 | 0.037 | -0.004 | 0.316 | -0.039 | 0.002 | 0.000 | 1.773 | +0.040 |
| Ascend | 0.175 | +0.066 | 0.071 | -0.519 | 0.065 | +0.024 | 0.328 | -0.027 | 0.002 | 0.000 | 1.055 | -0.677 |
| PTO | 0.166 | +0.057 | 0.069 | -0.522 | 0.060 | +0.018 | 0.298 | -0.057 | 0.002 | 0.000 | 0.969 | -0.764 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.058 | — | 0.181 | — | 0.339 | — | 0.864 | — |
| Triton | 0.064 | +0.007 | 0.285 | +0.104 | 0.162 | -0.178 | 0.945 | +0.081 |
| Ascend | 0.050 | -0.008 | 0.110 | -0.070 | 0.253 | -0.086 | 0.687 | -0.177 |
| PTO | 0.043 | -0.014 | 0.107 | -0.074 | 0.254 | -0.085 | 0.759 | -0.105 |

### Group 02 · Linear + ReLU

- Linear · 模块 `bot_l.2` · FX 节点 `input_3` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.3` · FX 节点 `input_4` · `dlrm_model.py:91`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 5.116 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 5.215 | +0.099 | 0.98× |
| Ascend | `tl_mm_add_relu_7ef88bd7_kernel` | 1 | 2.669 | -2.447 | 1.92× |
| PTO | `tl_mm_add_relu_38b39776_kernel` | 1 | 2.649 | -2.467 | 1.93× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.223 | — | 0.918 | — | 0.071 | — | 0.415 | — | 0.002 | — | 1.946 | — |
| Triton | 0.224 | 0.000 | 0.920 | +0.002 | 0.070 | -0.001 | 0.396 | -0.019 | 0.002 | 0.000 | 1.975 | +0.029 |
| Ascend | 0.410 | +0.187 | 0.059 | -0.860 | 0.102 | +0.031 | 0.631 | +0.216 | 0.002 | 0.000 | 0.716 | -1.230 |
| PTO | 0.407 | +0.183 | 0.059 | -0.859 | 0.099 | +0.029 | 0.608 | +0.193 | 0.002 | 0.000 | 0.773 | -1.174 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.047 | — | 0.563 | — | 0.318 | — | 0.867 | — |
| Triton | 0.059 | +0.012 | 0.626 | +0.063 | 0.283 | -0.035 | 0.887 | +0.021 |
| Ascend | 0.045 | -0.002 | 0.111 | -0.452 | 0.297 | -0.020 | 0.471 | -0.396 |
| PTO | 0.038 | -0.009 | 0.114 | -0.450 | 0.305 | -0.012 | 0.577 | -0.290 |

### Group 03 · Linear + ReLU + cat

- Linear · 模块 `bot_l.4` · FX 节点 `input_5` · `dlrm_model.py:91`
- ReLU · 模块 `bot_l.5` · FX 节点 `input_6` · `dlrm_model.py:91`
- cat · FX 节点 `z` · `dlrm_model.py:83` · `return torch.cat([x] + ly, dim=1)`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu`<br>`aclnnCat_ConcatD_ConcatD` | 3 | 8.242 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_1`<br>`triton_poi_fused_addmm_cat_relu_2` × 4 | 6 | 11.491 | +3.249 | 0.72× |
| Ascend | `tl_mm_add_relu_9988bf1a_kernel`<br>`aclnnCat_ConcatD_ConcatD` | 2 | 6.625 | -1.617 | 1.24× |
| PTO | `tl_mm_add_relu_9f9ba2cc_kernel`<br>`aclnnCat_ConcatD_ConcatD` | 2 | 6.520 | -1.722 | 1.26× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.214 | — | 0.727 | — | 0.047 | — | 0.352 | — | 0.001 | — | 1.711 | — |
| Triton | 0.209 | -0.005 | 0.767 | +0.041 | 0.045 | -0.002 | 0.317 | -0.035 | 0.001 | 0.000 | 1.732 | +0.022 |
| Ascend | 0.239 | +0.026 | 0.056 | -0.670 | 0.084 | +0.037 | 0.650 | +0.298 | 0.002 | +0.001 | 0.540 | -1.170 |
| PTO | 0.230 | +0.016 | 0.055 | -0.672 | 0.079 | +0.032 | 0.627 | +0.275 | 0.002 | +0.001 | 0.570 | -1.141 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.047 | — | 1.207 | — | 1.406 | — | 2.704 | — |
| Triton | 0.051 | +0.003 | 1.346 | +0.139 | 1.451 | +0.045 | 4.591 | +1.886 |
| Ascend | 0.047 | 0.000 | 1.274 | +0.067 | 1.358 | -0.048 | 2.451 | -0.254 |
| PTO | 0.038 | -0.009 | 1.272 | +0.064 | 1.436 | +0.030 | 2.389 | -0.316 |

### Group 04 · EmbeddingBag + EmbeddingBag + EmbeddingBag + EmbeddingBag

- EmbeddingBag · 模块 `emb_l.0` · FX 节点 `embedding_bag` · `dlrm_model.py:92`
- EmbeddingBag · 模块 `emb_l.1` · FX 节点 `embedding_bag_1` · `dlrm_model.py:92`
- EmbeddingBag · 模块 `emb_l.2` · FX 节点 `embedding_bag_2` · `dlrm_model.py:92`
- EmbeddingBag · 模块 `emb_l.3` · FX 节点 `embedding_bag_3` · `dlrm_model.py:92`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` × 4 | 4 | 50.531 | — | — |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` × 4 | 4 | 50.289 | -0.242 | 1.00× |
| Ascend | `tl_embedding_bag_ee3f7fe4_kernel` | 1 | 18.289 | -32.242 | 2.76× |
| PTO | `tl_embedding_bag_9a60631b_kernel` | 1 | 17.054 | -33.477 | 2.96× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 32.851 | — | 4.016 | — | 0.028 | — | 14.022 | — |
| Triton | 33.333 | +0.483 | 3.845 | -0.172 | 0.028 | 0.000 | 13.473 | -0.549 |
| Ascend | 4.882 | -27.969 | 0.006 | -4.010 | 0.003 | -0.025 | 17.077 | +3.056 |
| PTO | 4.652 | -28.199 | 0.006 | -4.010 | 0.003 | -0.025 | 15.854 | +1.832 |

### Group 05 · Linear + ReLU

- Linear · 模块 `top_l.0` · FX 节点 `input_7` · `dlrm_model.py:94`
- ReLU · 模块 `top_l.1` · FX 节点 `input_8` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 5.356 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_0` | 2 | 5.427 | +0.071 | 0.99× |
| Ascend | `tl_mm_add_relu_d41bcd7e_kernel` | 1 | 3.518 | -1.838 | 1.52× |
| PTO | `tl_mm_add_relu_5d449ae4_kernel` | 1 | 3.429 | -1.927 | 1.56× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.253 | — | 1.218 | — | 0.080 | — | 0.647 | — | 0.001 | — | 1.936 | — |
| Triton | 0.252 | -0.001 | 1.195 | -0.022 | 0.079 | -0.001 | 0.602 | -0.046 | 0.002 | 0.000 | 1.922 | -0.013 |
| Ascend | 0.746 | +0.492 | 0.055 | -1.163 | 0.267 | +0.187 | 1.807 | +1.159 | 0.002 | +0.001 | 0.755 | -1.181 |
| PTO | 0.751 | +0.498 | 0.056 | -1.162 | 0.267 | +0.187 | 1.776 | +1.128 | 0.002 | +0.001 | 0.727 | -1.209 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.047 | — | 0.562 | — | 0.276 | — | 0.878 | — |
| Triton | 0.060 | +0.013 | 0.636 | +0.074 | 0.282 | +0.006 | 0.885 | +0.007 |
| Ascend | 0.045 | -0.002 | 0.112 | -0.450 | 0.299 | +0.022 | 0.520 | -0.358 |
| PTO | 0.038 | -0.009 | 0.105 | -0.457 | 0.301 | +0.025 | 0.530 | -0.348 |

### Group 06 · Linear + ReLU

- Linear · 模块 `top_l.2` · FX 节点 `input_9` · `dlrm_model.py:94`
- ReLU · 模块 `top_l.3` · FX 节点 `input_10` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnRelu_Relu_Relu` | 2 | 4.238 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_relu_3` | 2 | 4.474 | +0.236 | 0.95× |
| Ascend | `tl_mm_add_relu_dea4ac37_kernel` | 1 | 2.539 | -1.699 | 1.67× |
| PTO | `tl_mm_add_relu_8b88e4f7_kernel` | 1 | 2.378 | -1.860 | 1.78× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.209 | — | 0.779 | — | 0.058 | — | 0.306 | — | 0.001 | — | 1.698 | — |
| Triton | 0.214 | +0.005 | 0.790 | +0.010 | 0.059 | +0.001 | 0.271 | -0.035 | 0.002 | 0.000 | 1.804 | +0.107 |
| Ascend | 0.404 | +0.195 | 0.058 | -0.721 | 0.098 | +0.040 | 0.653 | +0.346 | 0.002 | +0.001 | 0.609 | -1.089 |
| PTO | 0.386 | +0.177 | 0.056 | -0.723 | 0.092 | +0.034 | 0.634 | +0.328 | 0.002 | +0.001 | 0.554 | -1.143 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.052 | — | 0.189 | — | 0.255 | — | 0.857 | — |
| Triton | 0.065 | +0.013 | 0.234 | +0.045 | 0.137 | -0.118 | 0.960 | +0.103 |
| Ascend | 0.045 | -0.007 | 0.117 | -0.072 | 0.272 | +0.016 | 0.444 | -0.414 |
| PTO | 0.038 | -0.014 | 0.114 | -0.075 | 0.273 | +0.018 | 0.461 | -0.397 |

### Group 07 · Linear + Sigmoid

- Linear · 模块 `top_l.4` · FX 节点 `input_11` · `dlrm_model.py:94`
- Sigmoid · 模块 `top_l.5` · FX 节点 `input_12` · `dlrm_model.py:94`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnSigmoid_SigmoidAiCore_Sigmoid` | 2 | 4.384 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_sigmoid_4` | 2 | 4.122 | -0.262 | 1.06× |
| Ascend | `tl_mm_add_sigmoid_88c1d792_kernel` | 1 | 2.439 | -1.945 | 1.80× |
| PTO | `tl_mm_add_sigmoid_f84678a9_kernel` | 1 | 2.272 | -2.112 | 1.93× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.149 | — | 0.508 | — | 0.038 | — | 0.225 | — | 0.002 | — | 1.786 | — |
| Triton | 0.147 | -0.002 | 0.479 | -0.029 | 0.036 | -0.002 | 0.198 | -0.028 | 0.002 | 0.000 | 1.851 | +0.065 |
| Ascend | 0.177 | +0.028 | 0.063 | -0.445 | 0.054 | +0.015 | 0.679 | +0.454 | 0.002 | 0.000 | 0.679 | -1.108 |
| PTO | 0.174 | +0.025 | 0.063 | -0.445 | 0.051 | +0.013 | 0.665 | +0.440 | 0.002 | 0.000 | 0.567 | -1.219 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.063 | — | 0.565 | — | 0.126 | — | 0.890 | — |
| Triton | 0.062 | -0.001 | 0.180 | -0.384 | 0.104 | -0.022 | 0.942 | +0.052 |
| Ascend | 0.254 | +0.191 | 0.121 | -0.443 | 0.181 | +0.054 | 0.419 | -0.472 |
| PTO | 0.251 | +0.188 | 0.112 | -0.453 | 0.170 | +0.044 | 0.368 | -0.522 |
