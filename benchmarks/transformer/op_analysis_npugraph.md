# 算子组与流水线分析 · ACLGraph

[ACLGraph 性能报告](report_npugraph.md)

主报告列对应本次 ACLGraph 性能测量。诊断列和下方各组来自另一次带标记和流水线计数的采集。任务序列按 kernel 名称和核类型逐条核对，即使一致，两次耗时也会有差异。

总耗时按每次 forward 累加全部设备任务，包含未匹配任务。加速比 = 同一轮采集的 Eager 耗时 / 后端耗时，Δ = 后端 − Eager。流水线可并发，各单元耗时不能相加推算设备耗时。

每组列出原始算子、模块或源码位置。FX 节点名用于区分图中的调用实例，可能与源码变量名不同。

— 表示不适用或基准项，N/A 表示缺少数据。归属不全时仅列已匹配部分，不计算差值和加速比。

## transformer/clip-vit-b32

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 主报告任务数 | 主报告耗时 (µs) | 主报告加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 18 | 104.466 | 1.00× | 18 | 110.938 | 1.00× | 一致 |
| npugraph_ex | 18 | 99.030 | 1.05× | 18 | 106.873 | 1.04× | 一致 |
| Ascend | 10 | 71.176 | 1.47× | 10 | 75.333 | 1.47× | 一致 |
| PTO | 10 | 71.366 | 1.46× | 10 | 75.108 | 1.48× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 360/360 | 100.0% | ok |
| npugraph_ex | 360/360 | 100.0% | ok |
| Ascend | 200/200 | 100.0% | ok |
| PTO | 200/200 | 100.0% | ok |

- Ascend · 图输入拷贝 5.603 µs/次，计入总耗时，单独统计。
- PTO · 图输入拷贝 5.444 µs/次，计入总耗时，单独统计。

### Group 01 · layer_norm

- layer_norm · 模块 `norm1` · FX 节点 `x` · `clip.py:28`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 1 | 5.315 | — | — |
| npugraph_ex | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 1 | 5.654 | +0.338 | 0.94× |
| Ascend | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_51b31d04_kernel` | 1 | 2.745 | -2.570 | 1.94× |
| PTO | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_f793dcf6_kernel` | 1 | 2.705 | -2.610 | 1.96× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.427 | — | 0.977 | — | 1.845 | — | 2.604 | — |
| npugraph_ex | 0.518 | +0.091 | 1.509 | +0.533 | 1.539 | -0.306 | 2.044 | -0.560 |
| Ascend | 0.890 | +0.464 | 0.237 | -0.739 | 0.431 | -1.413 | 0.179 | -2.425 |
| PTO | 0.874 | +0.447 | 0.229 | -0.747 | 0.428 | -1.416 | 0.176 | -2.428 |

### Group 02 · Linear

- Linear · 模块 `query` · FX 节点 `linear` · `clip.py:30`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.075 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.910 | -0.164 | 1.02× |
| Ascend | `tl_addmm_2b353518_kernel` | 1 | 6.419 | -0.655 | 1.10× |
| PTO | `tl_addmm_ea7eb78a_kernel` | 1 | 6.365 | -0.710 | 1.11× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.070 | — | 5.188 | — | 0.849 | — | 2.501 | — | 0.001 | — | 1.629 | — |
| npugraph_ex | 4.019 | -0.050 | 4.819 | -0.369 | 0.839 | -0.010 | 2.135 | -0.366 | 0.001 | 0.000 | 1.276 | -0.352 |
| Ascend | 4.294 | +0.224 | 0.052 | -5.137 | 1.394 | +0.545 | 4.413 | +1.912 | 0.001 | 0.000 | 0.506 | -1.123 |
| PTO | 4.262 | +0.192 | 0.052 | -5.136 | 1.401 | +0.552 | 4.422 | +1.921 | 0.001 | 0.000 | 0.493 | -1.136 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | — | — | — | — | — | — | — | — |
| npugraph_ex | — | — | — | — | — | — | — | — |
| Ascend | 0.055 | N/A | 0.094 | N/A | 0.167 | N/A | 0.320 | N/A |
| PTO | 0.041 | N/A | 0.103 | N/A | 0.167 | N/A | 0.331 | N/A |

### Group 03 · view

- view · FX 节点 `view` · `clip.py:30` · `q = self.query(x).view(shape).transpose(1, 2)`

无设备任务。

### Group 04 · transpose

- transpose · FX 节点 `q` · `clip.py:30` · `q = self.query(x).view(shape).transpose(1, 2)`

无设备任务。

### Group 05 · Linear

- Linear · 模块 `key` · FX 节点 `linear_1` · `clip.py:31`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.918 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.709 | -0.209 | 1.03× |
| Ascend | `tl_addmm_2b353518_kernel` | 1 | 6.045 | -0.873 | 1.14× |
| PTO | `tl_addmm_ea7eb78a_kernel` | 1 | 6.008 | -0.910 | 1.15× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.088 | — | 5.026 | — | 0.853 | — | 2.151 | — | 0.001 | — | 1.636 | — |
| npugraph_ex | 4.159 | +0.072 | 5.039 | +0.013 | 0.868 | +0.015 | 2.051 | -0.100 | 0.001 | 0.000 | 1.411 | -0.225 |
| Ascend | 4.314 | +0.226 | 0.053 | -4.973 | 1.151 | +0.298 | 2.829 | +0.678 | 0.001 | 0.000 | 0.829 | -0.807 |
| PTO | 4.289 | +0.201 | 0.054 | -4.972 | 1.141 | +0.289 | 2.826 | +0.674 | 0.001 | 0.000 | 0.834 | -0.802 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | — | — | — | — | — | — | — | — |
| npugraph_ex | — | — | — | — | — | — | — | — |
| Ascend | 0.055 | N/A | 0.095 | N/A | 0.223 | N/A | 0.559 | N/A |
| PTO | 0.041 | N/A | 0.100 | N/A | 0.223 | N/A | 0.575 | N/A |

### Group 06 · view

- view · FX 节点 `view_1` · `clip.py:31` · `k = self.key(x).view(shape).transpose(1, 2)`

无设备任务。

### Group 07 · transpose

- transpose · FX 节点 `k` · `clip.py:31` · `k = self.key(x).view(shape).transpose(1, 2)`

无设备任务。

### Group 08 · Linear

- Linear · 模块 `value` · FX 节点 `linear_2` · `clip.py:32`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.912 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.548 | -0.364 | 1.06× |
| Ascend | `tl_addmm_2b353518_kernel` | 1 | 6.025 | -0.887 | 1.15× |
| PTO | `tl_addmm_ea7eb78a_kernel` | 1 | 6.020 | -0.893 | 1.15× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.088 | — | 5.030 | — | 0.853 | — | 2.147 | — | 0.001 | — | 1.624 | — |
| npugraph_ex | 4.073 | -0.015 | 4.903 | -0.127 | 0.850 | -0.003 | 1.939 | -0.208 | 0.001 | 0.000 | 1.386 | -0.238 |
| Ascend | 4.287 | +0.199 | 0.053 | -4.977 | 1.141 | +0.289 | 2.830 | +0.683 | 0.001 | 0.000 | 0.837 | -0.787 |
| PTO | 4.304 | +0.216 | 0.054 | -4.976 | 1.145 | +0.292 | 2.835 | +0.688 | 0.001 | 0.000 | 0.831 | -0.793 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | — | — | — | — | — | — | — | — |
| npugraph_ex | — | — | — | — | — | — | — | — |
| Ascend | 0.055 | N/A | 0.101 | N/A | 0.223 | N/A | 0.553 | N/A |
| PTO | 0.041 | N/A | 0.095 | N/A | 0.222 | N/A | 0.578 | N/A |

### Group 09 · view

- view · FX 节点 `view_2` · `clip.py:32` · `v = self.value(x).view(shape).transpose(1, 2)`

无设备任务。

### Group 10 · transpose

- transpose · FX 节点 `v` · `clip.py:32` · `v = self.value(x).view(shape).transpose(1, 2)`

无设备任务。

### Group 11 · scaled_dot_product_attention + transpose + reshape

- scaled_dot_product_attention · FX 节点 `context` · `clip.py:33` · `context = F.scaled_dot_product_attention(q, k, v)`
- transpose · FX 节点 `transpose_3` · `clip.py:34` · `residual = tokens + self.output(context.transpose(1, 2).reshape(tokens.shape))`
- reshape · FX 节点 `reshape` · `clip.py:34` · `residual = tokens + self.output(context.transpose(1, 2).reshape(tokens.shape))`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 5 | 22.359 | — | — |
| npugraph_ex | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 5 | 21.265 | -1.094 | 1.05× |
| Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 1 | 5.976 | -16.383 | 3.74× |
| PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 1 | 5.855 | -16.504 | 3.82× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.405 | — | 0.149 | — | 0.216 | — | 0.583 | — | 0.001 | — | 3.388 | — |
| npugraph_ex | 1.352 | -0.054 | 0.143 | -0.006 | 0.208 | -0.008 | 0.566 | -0.017 | 0.001 | 0.000 | 3.117 | -0.271 |
| Ascend | 1.344 | -0.061 | 0.142 | -0.007 | 0.207 | -0.009 | 0.471 | -0.112 | 0.001 | 0.000 | 3.194 | -0.194 |
| PTO | 1.338 | -0.067 | 0.142 | -0.007 | 0.206 | -0.010 | 0.465 | -0.118 | 0.001 | 0.000 | 3.146 | -0.242 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 3.368 | — | 4.091 | — | 0.535 | — | 10.905 | — |
| npugraph_ex | 3.971 | +0.602 | 2.990 | -1.101 | 0.658 | +0.123 | 9.821 | -1.084 |
| Ascend | 0.274 | -3.095 | 0.177 | -3.914 | 0.620 | +0.085 | 3.249 | -7.656 |
| PTO | 0.273 | -3.095 | 0.175 | -3.916 | 0.637 | +0.101 | 3.160 | -7.746 |

### Group 12 · Linear + add + layer_norm + Linear + add

- Linear · 模块 `output` · FX 节点 `linear_3` · `clip.py:34`
- add · FX 节点 `residual` · `clip.py:34` · `residual = tokens + self.output(context.transpose(1, 2).reshape(tokens.shape))`
- layer_norm · 模块 `norm2` · FX 节点 `layer_norm_1` · `clip.py:35`
- Linear · 模块 `fc2` · FX 节点 `linear_5` · `clip.py:36`
- add · FX 节点 `add_1` · `clip.py:36` · `return residual + self.fc2(quick_gelu(hidden))`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` × 2<br>`aclnnAdd_AddAiCore_Add` × 2<br>`aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5 | 36.031 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` × 2<br>`aclnnAdd_AddAiCore_Add` × 2<br>`aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5 | 34.990 | -1.041 | 1.03× |
| Ascend | `tl_mm_479823d7_kernel`<br>`tl_add_add_sum_div_add_add_sub_square_sum_a_98a2b272_kernel`<br>`tl_mm_add_add_add_add_db5af180_kernel` | 3 | 25.906 | -10.125 | 1.39× |
| PTO | `tl_mm_db013bbf_kernel`<br>`tl_add_add_sum_div_add_add_sub_square_sum_a_8917ced8_kernel`<br>`tl_mm_add_add_add_add_a4b28b92_kernel` | 3 | 26.052 | -9.979 | 1.38× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 19.427 | — | 21.585 | — | 4.114 | — | 14.471 | — | 0.002 | — | 4.517 | — |
| npugraph_ex | 19.421 | -0.007 | 21.191 | -0.393 | 4.113 | -0.001 | 13.078 | -1.393 | 0.002 | 0.000 | 4.000 | -0.516 |
| Ascend | 19.677 | +0.249 | 0.202 | -21.382 | 5.475 | +1.361 | 17.419 | +2.948 | 0.002 | 0.000 | 1.428 | -3.088 |
| PTO | 19.695 | +0.268 | 0.203 | -21.382 | 5.503 | +1.389 | 17.239 | +2.768 | 0.002 | 0.000 | 1.425 | -3.092 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.755 | — | 2.508 | — | 3.097 | — | 4.512 | — |
| npugraph_ex | 1.072 | +0.317 | 2.736 | +0.228 | 2.553 | -0.544 | 3.228 | -1.284 |
| Ascend | 0.898 | +0.143 | 0.729 | -1.779 | 0.675 | -2.422 | 0.678 | -3.834 |
| PTO | 1.031 | +0.276 | 0.751 | -1.757 | 0.688 | -2.409 | 0.637 | -3.875 |

### Group 13 · Linear + mul + Sigmoid + mul

- Linear · 模块 `fc1` · FX 节点 `hidden` · `clip.py:35`
- mul · FX 节点 `mul` · `pointwise.py:23` · `return x * torch.sigmoid(1.702 * x)`
- Sigmoid · FX 节点 `sigmoid` · `pointwise.py:23` · `return x * torch.sigmoid(1.702 * x)`
- mul · FX 节点 `mul_1` · `pointwise.py:23` · `return x * torch.sigmoid(1.702 * x)`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnMuls_MulAiCore_Mul`<br>`aclnnSigmoid_SigmoidAiCore_Sigmoid`<br>`aclnnMul_MulAiCore_Mul` | 4 | 26.328 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnMuls_MulAiCore_Mul`<br>`aclnnInplaceSigmoid_SigmoidAiCore_Sigmoid`<br>`aclnnInplaceMul_MulAiCore_Mul` | 4 | 24.797 | -1.531 | 1.06× |
| Ascend | `tl_mm_add_add_mul_sigmoid_mul_3a75ce6d_kernel` | 1 | 16.615 | -9.713 | 1.58× |
| PTO | `tl_mm_add_add_mul_sigmoid_mul_a7839f45_kernel` | 1 | 16.659 | -9.669 | 1.58× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 13.499 | — | 11.492 | — | 1.602 | — | 3.705 | — | 0.001 | — | 2.266 | — |
| npugraph_ex | 13.470 | -0.029 | 11.508 | +0.017 | 1.607 | +0.005 | 3.506 | -0.199 | 0.001 | 0.000 | 1.948 | -0.318 |
| Ascend | 13.920 | +0.421 | 0.103 | -11.389 | 1.731 | +0.129 | 7.022 | +3.317 | 0.001 | 0.000 | 0.512 | -1.753 |
| PTO | 13.884 | +0.385 | 0.103 | -11.389 | 1.731 | +0.129 | 7.421 | +3.717 | 0.001 | 0.000 | 0.515 | -1.751 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.940 | — | 2.470 | — | 1.224 | — | 3.667 | — |
| npugraph_ex | 0.994 | +0.054 | 2.288 | -0.182 | 1.174 | -0.050 | 2.207 | -1.460 |
| Ascend | 0.806 | -0.133 | 0.126 | -2.344 | 0.317 | -0.907 | 0.565 | -3.102 |
| PTO | 0.840 | -0.100 | 0.128 | -2.342 | 0.323 | -0.901 | 0.579 | -3.088 |

## transformer/qwen3-0_6b-prefill

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 主报告任务数 | 主报告耗时 (µs) | 主报告加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 43 | 327.617 | 1.00× | 43 | 342.236 | 1.00× | 一致 |
| npugraph_ex | 45 | 322.968 | 1.01× | 45 | 338.265 | 1.01× | 一致 |
| Ascend | 15 | 251.542 | 1.30× | 15 | 248.927 | 1.37× | 一致 |
| PTO | 15 | 244.986 | 1.34× | 15 | 252.599 | 1.35× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 860/860 | 100.0% | ok |
| npugraph_ex | 900/900 | 100.0% | ok |
| Ascend | 300/300 | 100.0% | ok |
| PTO | 300/300 | 100.0% | ok |

- npugraph_ex · 图输入拷贝 10.527 µs/次，计入总耗时，单独统计。
- Ascend · 图输入拷贝 10.881 µs/次，计入总耗时，单独统计。
- PTO · 图输入拷贝 11.051 µs/次，计入总耗时，单独统计。

### Group 01 · float

- float · 模块 `input_layernorm` · FX 节点 `wide` · `qwen3.py:42`

无设备任务。

### Group 02 · square + mean + add + rsqrt + mul + mul

- square · 模块 `input_layernorm` · FX 节点 `square` · `qwen3.py:43`
- mean · 模块 `input_layernorm` · FX 节点 `mean` · `qwen3.py:43`
- add · 模块 `input_layernorm` · FX 节点 `add` · `qwen3.py:43`
- rsqrt · 模块 `input_layernorm` · FX 节点 `inv` · `qwen3.py:43`
- mul · 模块 `input_layernorm` · FX 节点 `mul` · `qwen3.py:44`
- mul · 模块 `input_layernorm` · FX 节点 `mul_1` · `qwen3.py:44`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 6 | 17.306 | — | — |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul`<br>`aclnnInplaceMul_MulAiCore_Mul` | 6 | 15.832 | -1.475 | 1.09× |
| Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_a9e829fa_kernel` | 1 | 3.793 | -13.514 | 4.56× |
| PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_aee30219_kernel` | 1 | 4.381 | -12.925 | 3.95× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.232 | — | 4.330 | — | 1.379 | — | 6.925 | — |
| npugraph_ex | 1.373 | +0.142 | 3.545 | -0.784 | 1.268 | -0.112 | 4.686 | -2.239 |
| Ascend | 0.892 | -0.340 | 0.928 | -3.401 | 0.935 | -0.445 | 0.261 | -6.664 |
| PTO | 1.294 | +0.062 | 0.984 | -3.345 | 0.917 | -0.462 | 0.255 | -6.670 |

### Group 03 · to

- to · 模块 `input_layernorm` · FX 节点 `to` · `qwen3.py:44`

无设备任务。

### Group 04 · Linear

- Linear · 模块 `self_attn.q_proj` · FX 节点 `linear` · `qwen3.py:59`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 29.472 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 29.158 | -0.314 | 1.01× |
| Ascend | `tl_mm_977d9a89_kernel` | 1 | 28.505 | -0.968 | 1.03× |
| PTO | `tl_mm_03450305_kernel` | 1 | 28.320 | -1.152 | 1.04× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 25.652 | — | 16.766 | — | 2.362 | — | 8.085 | — | 0.001 | — | 2.351 | — |
| npugraph_ex | 25.494 | -0.159 | 16.518 | -0.248 | 2.348 | -0.015 | 7.543 | -0.543 | 0.001 | 0.000 | 1.956 | -0.395 |
| Ascend | 25.495 | -0.157 | 1.090 | -15.676 | 3.595 | +1.232 | 15.226 | +7.141 | 0.001 | 0.000 | 0.672 | -1.679 |
| PTO | 25.441 | -0.211 | 1.105 | -15.661 | 3.682 | +1.320 | 16.267 | +8.182 | 0.001 | 0.000 | 0.914 | -1.437 |

### Group 05 · view

- view · 模块 `self_attn` · FX 节点 `view` · `qwen3.py:59`

无设备任务。

### Group 06 · float

- float · 模块 `self_attn.q_norm` · FX 节点 `wide_1` · `qwen3.py:42`

无设备任务。

### Group 07 · square + mean + add + rsqrt + mul + mul + npu_rotary_mul

- square · 模块 `self_attn.q_norm` · FX 节点 `square_1` · `qwen3.py:43`
- mean · 模块 `self_attn.q_norm` · FX 节点 `mean_1` · `qwen3.py:43`
- add · 模块 `self_attn.q_norm` · FX 节点 `add_1` · `qwen3.py:43`
- rsqrt · 模块 `self_attn.q_norm` · FX 节点 `inv_1` · `qwen3.py:43`
- mul · 模块 `self_attn.q_norm` · FX 节点 `mul_2` · `qwen3.py:44`
- mul · 模块 `self_attn.q_norm` · FX 节点 `q` · `qwen3.py:44`
- npu_rotary_mul · 模块 `self_attn` · FX 节点 `npu_rotary_mul` · `qwen3.py:31`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 7 | 23.373 | — | — |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnInplaceMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 7 | 20.620 | -2.753 | 1.13× |
| Ascend | `tl_rmsnorm_rope_5057d266_kernel` | 1 | 4.092 | -19.281 | 5.71× |
| PTO | `tl_rmsnorm_rope_385972e0_kernel` | 1 | 4.173 | -19.200 | 5.60× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.096 | — | 6.834 | — | 2.497 | — | 9.272 | — |
| npugraph_ex | 2.082 | -0.013 | 5.766 | -1.069 | 2.196 | -0.300 | 5.956 | -3.317 |
| Ascend | 1.965 | -0.131 | 0.658 | -6.176 | 0.468 | -2.028 | 0.196 | -9.076 |
| PTO | 1.978 | -0.118 | 0.666 | -6.168 | 0.444 | -2.053 | 0.296 | -8.976 |

### Group 08 · to

- to · 模块 `self_attn.q_norm` · FX 节点 `to_1` · `qwen3.py:44`

无设备任务。

### Group 09 · Linear

- Linear · 模块 `self_attn.k_proj` · FX 节点 `linear_1` · `qwen3.py:60`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 16.641 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 16.371 | -0.270 | 1.02× |
| Ascend | `tl_mm_77b52018_kernel` | 1 | 14.970 | -1.671 | 1.11× |
| PTO | `tl_mm_f9a2fe57_kernel` | 1 | 14.848 | -1.793 | 1.12× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 13.079 | — | 8.424 | — | 1.742 | — | 5.117 | — | 0.001 | — | 2.133 | — |
| npugraph_ex | 13.018 | -0.060 | 8.456 | +0.032 | 1.734 | -0.008 | 5.055 | -0.063 | 0.001 | 0.000 | 1.888 | -0.244 |
| Ascend | 13.105 | +0.027 | 0.574 | -7.849 | 1.895 | +0.152 | 5.424 | +0.307 | 0.001 | 0.000 | 0.408 | -1.724 |
| PTO | 12.981 | -0.098 | 0.549 | -7.875 | 1.869 | +0.126 | 5.387 | +0.270 | 0.001 | 0.000 | 0.517 | -1.615 |

### Group 10 · view

- view · 模块 `self_attn` · FX 节点 `view_1` · `qwen3.py:60`

无设备任务。

### Group 11 · float

- float · 模块 `self_attn.k_norm` · FX 节点 `wide_2` · `qwen3.py:42`

无设备任务。

### Group 12 · square + mean + add + rsqrt + mul + mul + npu_rotary_mul

- square · 模块 `self_attn.k_norm` · FX 节点 `square_2` · `qwen3.py:43`
- mean · 模块 `self_attn.k_norm` · FX 节点 `mean_2` · `qwen3.py:43`
- add · 模块 `self_attn.k_norm` · FX 节点 `add_2` · `qwen3.py:43`
- rsqrt · 模块 `self_attn.k_norm` · FX 节点 `inv_2` · `qwen3.py:43`
- mul · 模块 `self_attn.k_norm` · FX 节点 `mul_4` · `qwen3.py:44`
- mul · 模块 `self_attn.k_norm` · FX 节点 `k` · `qwen3.py:44`
- npu_rotary_mul · 模块 `self_attn` · FX 节点 `npu_rotary_mul_1` · `qwen3.py:31`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 7 | 20.336 | — | — |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnInplaceMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 7 | 16.914 | -3.422 | 1.20× |
| Ascend | `tl_rmsnorm_rope_09054631_kernel` | 1 | 3.315 | -17.020 | 6.13× |
| PTO | `tl_rmsnorm_rope_98c6a5f0_kernel` | 1 | 3.353 | -16.982 | 6.06× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.598 | — | 6.861 | — | 2.230 | — | 8.670 | — |
| npugraph_ex | 1.634 | +0.036 | 5.851 | -1.010 | 2.165 | -0.065 | 6.292 | -2.378 |
| Ascend | 1.274 | -0.323 | 0.372 | -6.489 | 0.463 | -1.767 | 0.205 | -8.465 |
| PTO | 1.275 | -0.322 | 0.392 | -6.469 | 0.455 | -1.775 | 0.252 | -8.418 |

### Group 13 · to

- to · 模块 `self_attn.k_norm` · FX 节点 `to_2` · `qwen3.py:44`

无设备任务。

### Group 14 · Linear

- Linear · 模块 `self_attn.v_proj` · FX 节点 `linear_2` · `qwen3.py:61`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 16.748 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 16.306 | -0.442 | 1.03× |
| Ascend | `tl_mm_77b52018_kernel` | 1 | 14.641 | -2.107 | 1.14× |
| PTO | `tl_mm_f9a2fe57_kernel` | 1 | 14.857 | -1.891 | 1.13× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 13.119 | — | 8.448 | — | 1.747 | — | 5.163 | — | 0.001 | — | 2.195 | — |
| npugraph_ex | 13.028 | -0.091 | 8.389 | -0.060 | 1.735 | -0.012 | 5.089 | -0.074 | 0.001 | 0.000 | 1.887 | -0.308 |
| Ascend | 12.949 | -0.171 | 0.546 | -7.902 | 1.860 | +0.112 | 6.096 | +0.933 | 0.001 | 0.000 | 0.515 | -1.680 |
| PTO | 13.004 | -0.115 | 0.553 | -7.895 | 1.859 | +0.112 | 7.989 | +2.826 | 0.001 | 0.000 | 0.564 | -1.631 |

### Group 15 · view

- view · 模块 `self_attn` · FX 节点 `v` · `qwen3.py:61`

无设备任务。

### Group 16 · transpose

- transpose · 模块 `self_attn` · FX 节点 `transpose` · `qwen3.py:63`

无设备任务。

### Group 17 · transpose

- transpose · 模块 `self_attn` · FX 节点 `transpose_1` · `qwen3.py:64`

无设备任务。

### Group 18 · transpose

- transpose · 模块 `self_attn` · FX 节点 `transpose_2` · `qwen3.py:65`

无设备任务。

### Group 19 · scaled_dot_product_attention + transpose + flatten

- scaled_dot_product_attention · 模块 `self_attn` · FX 节点 `context` · `qwen3.py:62`
- transpose · 模块 `self_attn` · FX 节点 `transpose_3` · `qwen3.py:69`
- flatten · 模块 `self_attn` · FX 节点 `flatten` · `qwen3.py:69`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 6 | 38.913 | — | — |
| npugraph_ex | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 6 | 36.622 | -2.291 | 1.06× |
| Ascend | `tl_logical_not_07b7d0af_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 20.689 | -18.224 | 1.88× |
| PTO | `tl_logical_not_160190b7_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 20.399 | -18.514 | 1.91× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 10.904 | — | 0.407 | — | 0.813 | — | 1.572 | — | 0.001 | — | 3.598 | — |
| npugraph_ex | 10.661 | -0.243 | 0.398 | -0.009 | 0.799 | -0.013 | 1.544 | -0.028 | 0.001 | 0.000 | 3.264 | -0.335 |
| Ascend | 10.840 | -0.064 | 0.405 | -0.002 | 0.794 | -0.019 | 1.947 | +0.375 | 0.001 | 0.000 | 3.515 | -0.083 |
| PTO | 10.785 | -0.119 | 0.402 | -0.004 | 0.789 | -0.023 | 1.957 | +0.385 | 0.001 | 0.000 | 3.090 | -0.508 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 7.387 | — | 4.439 | — | 1.078 | — | 12.494 | — |
| npugraph_ex | 7.434 | +0.047 | 3.154 | -1.285 | 1.121 | +0.044 | 10.695 | -1.799 |
| Ascend | 1.079 | -6.309 | 0.697 | -3.742 | 1.435 | +0.357 | 5.172 | -7.322 |
| PTO | 1.142 | -6.245 | 0.917 | -3.522 | 1.438 | +0.360 | 5.171 | -7.323 |

### Group 20 · Linear

- Linear · 模块 `self_attn.o_proj` · FX 节点 `linear_3` · `qwen3.py:69`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 29.273 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 29.185 | -0.088 | 1.00× |
| Ascend | `tl_mm_20367e4f_kernel` | 1 | 27.455 | -1.818 | 1.07× |
| PTO | `tl_mm_515a7b0c_kernel` | 1 | 27.458 | -1.815 | 1.07× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 25.440 | — | 16.699 | — | 3.408 | — | 10.564 | — | 0.001 | — | 3.037 | — |
| npugraph_ex | 25.442 | +0.002 | 16.730 | +0.031 | 3.409 | 0.000 | 9.347 | -1.217 | 0.001 | 0.000 | 2.727 | -0.311 |
| Ascend | 25.558 | +0.118 | 0.532 | -16.166 | 3.565 | +0.157 | 12.777 | +2.213 | 0.001 | 0.000 | 0.618 | -2.419 |
| PTO | 25.494 | +0.054 | 0.531 | -16.167 | 3.548 | +0.139 | 14.657 | +4.094 | 0.001 | 0.000 | 0.716 | -2.322 |

### Group 21 · add + square + mean + add + rsqrt + mul + mul + Linear + add

- add · FX 节点 `x` · `qwen3.py:94` · `x = x + self.self_attn(self.input_layernorm(x), cos, sin, allowed)`
- square · 模块 `post_attention_layernorm` · FX 节点 `square_3` · `qwen3.py:43`
- mean · 模块 `post_attention_layernorm` · FX 节点 `mean_3` · `qwen3.py:43`
- add · 模块 `post_attention_layernorm` · FX 节点 `add_4` · `qwen3.py:43`
- rsqrt · 模块 `post_attention_layernorm` · FX 节点 `inv_3` · `qwen3.py:43`
- mul · 模块 `post_attention_layernorm` · FX 节点 `mul_6` · `qwen3.py:44`
- mul · 模块 `post_attention_layernorm` · FX 节点 `mul_7` · `qwen3.py:44`
- Linear · 模块 `mlp.down_proj` · FX 节点 `linear_6` · `qwen3.py:80`
- add · FX 节点 `add_5` · `qwen3.py:95` · `return x + self.mlp(self.post_attention_layernorm(x))`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAdd_AddAiCore_Add` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnMatmul_MatMulV3Common_MatMulV3` | 9 | 64.336 | — | — |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul`<br>`aclnnInplaceMul_MulAiCore_Mul`<br>`aclnnMatmul_MatMulV3Common_MatMulV3` | 9 | 60.796 | -3.539 | 1.06× |
| Ascend | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_66060d4c_kernel`<br>`tl_mm_add_add_b0ab0422_kernel` | 2 | 43.640 | -20.696 | 1.47× |
| PTO | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_0a66146d_kernel`<br>`tl_mm_add_add_0cdfcd33_kernel` | 2 | 45.357 | -18.979 | 1.42× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 37.813 | — | 24.653 | — | 5.075 | — | 14.318 | — | 0.001 | — | 3.944 | — |
| npugraph_ex | 37.812 | -0.002 | 24.775 | +0.122 | 5.075 | 0.000 | 13.807 | -0.511 | 0.001 | 0.000 | 3.647 | -0.297 |
| Ascend | 38.228 | +0.415 | 0.092 | -24.561 | 5.264 | +0.189 | 19.626 | +5.309 | 0.001 | 0.000 | 0.962 | -2.983 |
| PTO | 38.447 | +0.634 | 0.093 | -24.560 | 5.295 | +0.220 | 21.600 | +7.282 | 0.001 | 0.000 | 1.116 | -2.828 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.562 | — | 6.014 | — | 2.931 | — | 8.674 | — |
| npugraph_ex | 1.597 | +0.035 | 5.366 | -0.648 | 2.252 | -0.679 | 5.955 | -2.719 |
| Ascend | 0.850 | -0.711 | 1.453 | -4.561 | 1.402 | -1.529 | 9.412 | +0.737 |
| PTO | 1.813 | +0.251 | 1.652 | -4.362 | 1.377 | -1.554 | 10.056 | +1.381 |

### Group 22 · float

- float · 模块 `post_attention_layernorm` · FX 节点 `wide_3` · `qwen3.py:42`

无设备任务。

### Group 23 · to

- to · 模块 `post_attention_layernorm` · FX 节点 `to_3` · `qwen3.py:44`

无设备任务。

### Group 24 · Linear + silu + Linear + mul

- Linear · 模块 `mlp.gate_proj` · FX 节点 `linear_4` · `qwen3.py:80`
- silu · 模块 `mlp` · FX 节点 `silu` · `qwen3.py:80`
- Linear · 模块 `mlp.up_proj` · FX 节点 `linear_5` · `qwen3.py:80`
- mul · 模块 `mlp` · FX 节点 `mul_8` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` × 2<br>`aclnnSilu_SiluAiCore_Swish`<br>`aclnnMul_MulAiCore_Mul` | 4 | 85.838 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` × 2<br>`aclnnSilu_SiluAiCore_Swish`<br>`aclnnInplaceMul_MulAiCore_Mul` | 4 | 85.934 | +0.096 | 1.00× |
| Ascend | `tl_mm_18f4130e_kernel`<br>`tl_mm_neg_exp_add_div_mul_c4f1ecd5_kernel` | 2 | 76.946 | -8.892 | 1.12× |
| PTO | `tl_mm_4dd1757b_kernel`<br>`tl_mm_neg_exp_add_div_mul_e9c6aa67_kernel` | 2 | 78.401 | -7.437 | 1.09× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 70.992 | — | 45.615 | — | 5.321 | — | 17.171 | — | 0.002 | — | 4.618 | — |
| npugraph_ex | 70.986 | -0.007 | 45.854 | +0.239 | 5.321 | 0.000 | 15.428 | -1.744 | 0.002 | 0.000 | 4.116 | -0.502 |
| Ascend | 71.540 | +0.547 | 1.044 | -44.572 | 8.439 | +3.118 | 33.050 | +15.878 | 0.002 | 0.000 | 1.327 | -3.291 |
| PTO | 72.003 | +1.011 | 1.868 | -43.747 | 8.499 | +3.178 | 32.942 | +15.770 | 0.002 | 0.000 | 1.630 | -2.988 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.812 | — | 2.375 | — | 1.279 | — | 1.620 | — |
| npugraph_ex | 0.851 | +0.039 | 2.471 | +0.096 | 1.028 | -0.251 | 0.810 | -0.810 |
| Ascend | 1.703 | +0.891 | 0.488 | -1.887 | 0.743 | -0.536 | 9.798 | +8.178 |
| PTO | 1.744 | +0.932 | 0.435 | -1.940 | 0.732 | -0.547 | 24.137 | +22.517 |

## transformer/qwen3-0_6b-prefill-bf16

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 主报告任务数 | 主报告耗时 (µs) | 主报告加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 51 | 181.585 | 1.00× | 51 | 195.175 | 1.00× | 一致 |
| npugraph_ex | 53 | 168.173 | 1.08× | 53 | 185.503 | 1.05× | 一致 |
| Ascend | 15 | 80.386 | 2.26× | 15 | 86.205 | 2.26× | 一致 |
| PTO | 15 | 83.533 | 2.17× | 15 | 89.033 | 2.19× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 1020/1020 | 100.0% | ok |
| npugraph_ex | 1060/1060 | 100.0% | ok |
| Ascend | 300/300 | 100.0% | ok |
| PTO | 300/300 | 100.0% | ok |

- npugraph_ex · 图输入拷贝 10.274 µs/次，计入总耗时，单独统计。
- Ascend · 图输入拷贝 10.996 µs/次，计入总耗时，单独统计。
- PTO · 图输入拷贝 10.394 µs/次，计入总耗时，单独统计。

### Group 01 · float + square + mean + add + rsqrt + mul + to + mul

- float · 模块 `input_layernorm` · FX 节点 `wide` · `qwen3.py:42`
- square · 模块 `input_layernorm` · FX 节点 `square` · `qwen3.py:43`
- mean · 模块 `input_layernorm` · FX 节点 `mean` · `qwen3.py:43`
- add · 模块 `input_layernorm` · FX 节点 `add` · `qwen3.py:43`
- rsqrt · 模块 `input_layernorm` · FX 节点 `inv` · `qwen3.py:43`
- mul · 模块 `input_layernorm` · FX 节点 `mul` · `qwen3.py:44`
- to · 模块 `input_layernorm` · FX 节点 `to` · `qwen3.py:44`
- mul · 模块 `input_layernorm` · FX 节点 `mul_1` · `qwen3.py:44`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 8 | 23.730 | — | — |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnInplaceMul_MulAiCore_Mul` × 2 | 8 | 21.922 | -1.808 | 1.08× |
| Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_d77ae12d_kernel` | 1 | 4.294 | -19.436 | 5.53× |
| PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_0a3fed5c_kernel` | 1 | 4.886 | -18.844 | 4.86× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.998 | — | 4.410 | — | 2.003 | — | 8.620 | — |
| npugraph_ex | 2.276 | +0.278 | 3.742 | -0.669 | 1.931 | -0.072 | 5.844 | -2.776 |
| Ascend | 1.342 | -0.656 | 1.117 | -3.293 | 1.000 | -1.003 | 0.698 | -7.922 |
| PTO | 1.843 | -0.155 | 0.791 | -3.619 | 0.930 | -1.073 | 0.724 | -7.897 |

### Group 02 · Linear

- Linear · 模块 `self_attn.q_proj` · FX 节点 `linear` · `qwen3.py:59`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 6.775 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 6.309 | -0.466 | 1.07× |
| Ascend | `tl_mm_199fd140_kernel` | 1 | 6.199 | -0.577 | 1.09× |
| PTO | `tl_mm_b4b3caac_kernel` | 1 | 6.101 | -0.675 | 1.11× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.981 | — | 4.613 | — | 1.227 | — | 3.994 | — | 0.001 | — | 1.884 | — |
| npugraph_ex | 1.941 | -0.040 | 4.102 | -0.510 | 1.202 | -0.025 | 3.605 | -0.389 | 0.001 | 0.000 | 1.441 | -0.444 |
| Ascend | 2.176 | +0.195 | 0.632 | -3.981 | 1.831 | +0.604 | 4.113 | +0.119 | 0.001 | 0.000 | 0.325 | -1.560 |
| PTO | 2.189 | +0.208 | 0.638 | -3.975 | 1.798 | +0.572 | 4.375 | +0.382 | 0.001 | 0.000 | 0.254 | -1.630 |

### Group 03 · view

- view · 模块 `self_attn` · FX 节点 `view` · `qwen3.py:59`

无设备任务。

### Group 04 · float + square + mean + add + rsqrt + mul + to + mul + npu_rotary_mul

- float · 模块 `self_attn.q_norm` · FX 节点 `wide_1` · `qwen3.py:42`
- square · 模块 `self_attn.q_norm` · FX 节点 `square_1` · `qwen3.py:43`
- mean · 模块 `self_attn.q_norm` · FX 节点 `mean_1` · `qwen3.py:43`
- add · 模块 `self_attn.q_norm` · FX 节点 `add_1` · `qwen3.py:43`
- rsqrt · 模块 `self_attn.q_norm` · FX 节点 `inv_1` · `qwen3.py:43`
- mul · 模块 `self_attn.q_norm` · FX 节点 `mul_2` · `qwen3.py:44`
- to · 模块 `self_attn.q_norm` · FX 节点 `to_1` · `qwen3.py:44`
- mul · 模块 `self_attn.q_norm` · FX 节点 `q` · `qwen3.py:44`
- npu_rotary_mul · 模块 `self_attn` · FX 节点 `npu_rotary_mul` · `qwen3.py:31`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 9 | 28.039 | — | — |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnInplaceMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 9 | 24.836 | -3.203 | 1.13× |
| Ascend | `tl_rmsnorm_rope_c3bb3299_kernel` | 1 | 5.009 | -23.030 | 5.60× |
| PTO | `tl_rmsnorm_rope_e26325f7_kernel` | 1 | 5.205 | -22.834 | 5.39× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.843 | — | 6.351 | — | 2.683 | — | 10.661 | — |
| npugraph_ex | 3.026 | +0.182 | 5.481 | -0.870 | 2.354 | -0.329 | 7.625 | -3.036 |
| Ascend | 2.764 | -0.079 | 0.437 | -5.914 | 0.418 | -2.265 | 0.179 | -10.482 |
| PTO | 2.744 | -0.099 | 0.496 | -5.855 | 0.436 | -2.247 | 0.225 | -10.436 |

### Group 05 · Linear

- Linear · 模块 `self_attn.k_proj` · FX 节点 `linear_1` · `qwen3.py:60`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 5.463 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 5.080 | -0.383 | 1.08× |
| Ascend | `tl_mm_d2ff12cf_kernel` | 1 | 4.078 | -1.385 | 1.34× |
| PTO | `tl_mm_5f801acc_kernel` | 1 | 4.149 | -1.314 | 1.32× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.131 | — | 3.423 | — | 0.901 | — | 2.793 | — | 0.001 | — | 1.784 | — |
| npugraph_ex | 1.124 | -0.007 | 3.306 | -0.117 | 0.896 | -0.006 | 2.679 | -0.114 | 0.001 | 0.000 | 1.516 | -0.268 |
| Ascend | 1.385 | +0.253 | 0.400 | -3.022 | 1.508 | +0.606 | 2.621 | -0.172 | 0.001 | 0.000 | 0.282 | -1.502 |
| PTO | 1.351 | +0.220 | 0.268 | -3.155 | 1.448 | +0.546 | 2.583 | -0.210 | 0.001 | 0.000 | 0.273 | -1.511 |

### Group 06 · view

- view · 模块 `self_attn` · FX 节点 `view_1` · `qwen3.py:60`

无设备任务。

### Group 07 · float + square + mean + add + rsqrt + mul + to + mul + npu_rotary_mul

- float · 模块 `self_attn.k_norm` · FX 节点 `wide_2` · `qwen3.py:42`
- square · 模块 `self_attn.k_norm` · FX 节点 `square_2` · `qwen3.py:43`
- mean · 模块 `self_attn.k_norm` · FX 节点 `mean_2` · `qwen3.py:43`
- add · 模块 `self_attn.k_norm` · FX 节点 `add_2` · `qwen3.py:43`
- rsqrt · 模块 `self_attn.k_norm` · FX 节点 `inv_2` · `qwen3.py:43`
- mul · 模块 `self_attn.k_norm` · FX 节点 `mul_4` · `qwen3.py:44`
- to · 模块 `self_attn.k_norm` · FX 节点 `to_2` · `qwen3.py:44`
- mul · 模块 `self_attn.k_norm` · FX 节点 `k` · `qwen3.py:44`
- npu_rotary_mul · 模块 `self_attn` · FX 节点 `npu_rotary_mul_1` · `qwen3.py:31`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 9 | 26.175 | — | — |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnInplaceMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 9 | 22.595 | -3.580 | 1.16× |
| Ascend | `tl_rmsnorm_rope_abcb6d81_kernel` | 1 | 3.599 | -22.576 | 7.27× |
| PTO | `tl_rmsnorm_rope_6d69f75a_kernel` | 1 | 3.640 | -22.535 | 7.19× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.489 | — | 6.140 | — | 2.742 | — | 10.870 | — |
| npugraph_ex | 2.495 | +0.006 | 5.413 | -0.727 | 2.520 | -0.222 | 7.736 | -3.134 |
| Ascend | 1.567 | -0.922 | 0.360 | -5.780 | 0.446 | -2.296 | 0.191 | -10.679 |
| PTO | 1.637 | -0.852 | 0.208 | -5.932 | 0.447 | -2.295 | 0.189 | -10.681 |

### Group 08 · Linear

- Linear · 模块 `self_attn.v_proj` · FX 节点 `linear_2` · `qwen3.py:61`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 5.493 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 5.214 | -0.279 | 1.05× |
| Ascend | `tl_mm_d2ff12cf_kernel` | 1 | 3.887 | -1.607 | 1.41× |
| PTO | `tl_mm_5f801acc_kernel` | 1 | 3.994 | -1.499 | 1.38× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.147 | — | 3.436 | — | 0.914 | — | 2.811 | — | 0.001 | — | 1.799 | — |
| npugraph_ex | 1.158 | +0.011 | 3.384 | -0.051 | 0.923 | +0.009 | 2.759 | -0.052 | 0.001 | 0.000 | 1.557 | -0.242 |
| Ascend | 1.377 | +0.230 | 0.407 | -3.029 | 1.520 | +0.605 | 2.584 | -0.227 | 0.001 | 0.000 | 0.452 | -1.348 |
| PTO | 1.361 | +0.213 | 0.398 | -3.037 | 1.462 | +0.548 | 2.698 | -0.113 | 0.001 | 0.000 | 0.447 | -1.352 |

### Group 09 · view

- view · 模块 `self_attn` · FX 节点 `v` · `qwen3.py:61`

无设备任务。

### Group 10 · transpose

- transpose · 模块 `self_attn` · FX 节点 `transpose` · `qwen3.py:63`

无设备任务。

### Group 11 · transpose

- transpose · 模块 `self_attn` · FX 节点 `transpose_1` · `qwen3.py:64`

无设备任务。

### Group 12 · transpose

- transpose · 模块 `self_attn` · FX 节点 `transpose_2` · `qwen3.py:65`

无设备任务。

### Group 13 · scaled_dot_product_attention + transpose + flatten

- scaled_dot_product_attention · 模块 `self_attn` · FX 节点 `context` · `qwen3.py:62`
- transpose · 模块 `self_attn` · FX 节点 `transpose_3` · `qwen3.py:69`
- flatten · 模块 `self_attn` · FX 节点 `flatten` · `qwen3.py:69`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 6 | 31.682 | — | — |
| npugraph_ex | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 6 | 27.345 | -4.337 | 1.16× |
| Ascend | `tl_logical_not_07b7d0af_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 10.922 | -20.760 | 2.90× |
| PTO | `tl_logical_not_160190b7_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 11.207 | -20.474 | 2.83× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.048 | — | 0.565 | — | 0.497 | — | 1.070 | — | 0.002 | — | 4.823 | — |
| npugraph_ex | 1.015 | -0.032 | 0.546 | -0.018 | 0.481 | -0.015 | 1.093 | +0.023 | 0.002 | 0.000 | 4.005 | -0.818 |
| Ascend | 0.998 | -0.049 | 0.535 | -0.030 | 0.473 | -0.023 | 1.470 | +0.400 | 0.002 | 0.000 | 4.208 | -0.615 |
| PTO | 0.996 | -0.052 | 0.532 | -0.033 | 0.472 | -0.025 | 1.467 | +0.397 | 0.002 | 0.000 | 4.354 | -0.469 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 8.871 | — | 4.439 | — | 0.784 | — | 13.231 | — |
| npugraph_ex | 8.344 | -0.527 | 3.114 | -1.325 | 0.795 | +0.011 | 10.586 | -2.645 |
| Ascend | 1.607 | -7.263 | 0.696 | -3.744 | 1.171 | +0.387 | 4.953 | -8.278 |
| PTO | 1.606 | -7.265 | 0.734 | -3.705 | 1.186 | +0.402 | 5.045 | -8.186 |

### Group 14 · Linear

- Linear · 模块 `self_attn.o_proj` · FX 节点 `linear_3` · `qwen3.py:69`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 7.473 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 7.195 | -0.278 | 1.04× |
| Ascend | `tl_mm_55f482e6_kernel` | 1 | 6.237 | -1.236 | 1.20× |
| PTO | `tl_mm_4067444b_kernel` | 1 | 6.412 | -1.061 | 1.17× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.216 | — | 2.589 | — | 1.764 | — | 4.917 | — | 0.001 | — | 2.260 | — |
| npugraph_ex | 2.187 | -0.029 | 2.710 | +0.122 | 1.741 | -0.023 | 4.780 | -0.137 | 0.001 | 0.000 | 2.005 | -0.256 |
| Ascend | 2.601 | +0.385 | 0.398 | -2.190 | 2.816 | +1.052 | 4.684 | -0.233 | 0.001 | 0.000 | 0.635 | -1.625 |
| PTO | 2.666 | +0.450 | 0.453 | -2.136 | 2.878 | +1.114 | 4.911 | -0.006 | 0.001 | 0.000 | 0.650 | -1.610 |

### Group 15 · add + float + square + mean + add + rsqrt + mul + to + mul + Linear + add

- add · FX 节点 `x` · `qwen3.py:94` · `x = x + self.self_attn(self.input_layernorm(x), cos, sin, allowed)`
- float · 模块 `post_attention_layernorm` · FX 节点 `wide_3` · `qwen3.py:42`
- square · 模块 `post_attention_layernorm` · FX 节点 `square_3` · `qwen3.py:43`
- mean · 模块 `post_attention_layernorm` · FX 节点 `mean_3` · `qwen3.py:43`
- add · 模块 `post_attention_layernorm` · FX 节点 `add_4` · `qwen3.py:43`
- rsqrt · 模块 `post_attention_layernorm` · FX 节点 `inv_3` · `qwen3.py:43`
- mul · 模块 `post_attention_layernorm` · FX 节点 `mul_6` · `qwen3.py:44`
- to · 模块 `post_attention_layernorm` · FX 节点 `to_3` · `qwen3.py:44`
- mul · 模块 `post_attention_layernorm` · FX 节点 `mul_7` · `qwen3.py:44`
- Linear · 模块 `mlp.down_proj` · FX 节点 `linear_6` · `qwen3.py:80`
- add · FX 节点 `add_5` · `qwen3.py:95` · `return x + self.mlp(self.post_attention_layernorm(x))`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAdd_AddAiCore_Add` × 2<br>`aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnMatmul_MatMulV3Common_MatMulV3` | 11 | 38.617 | — | — |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` × 2<br>`aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnInplaceMul_MulAiCore_Mul` × 2<br>`aclnnMatmul_MatMulV3Common_MatMulV3` | 11 | 34.539 | -4.078 | 1.12× |
| Ascend | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_b11b56cf_kernel`<br>`tl_mm_cast_cast_cast_cast_add_cast_cast_cas_6e192ca6_kernel` | 2 | 13.143 | -25.473 | 2.94× |
| PTO | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_bd116b2d_kernel`<br>`tl_mm_cast_cast_cast_cast_add_cast_cast_cas_427a7ebc_kernel` | 2 | 15.895 | -22.722 | 2.43× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 3.261 | — | 2.500 | — | 2.594 | — | 6.651 | — | 0.001 | — | 2.755 | — |
| npugraph_ex | 3.245 | -0.016 | 2.532 | +0.031 | 2.582 | -0.013 | 6.537 | -0.114 | 0.001 | 0.000 | 2.310 | -0.446 |
| Ascend | 4.027 | +0.766 | 0.103 | -2.397 | 4.383 | +1.789 | 7.109 | +0.457 | 0.001 | 0.000 | 1.198 | -1.558 |
| PTO | 3.883 | +0.622 | 0.107 | -2.394 | 4.207 | +1.613 | 6.619 | -0.032 | 0.001 | 0.000 | 1.108 | -1.647 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.678 | — | 6.162 | — | 3.332 | — | 11.043 | — |
| npugraph_ex | 2.955 | +0.276 | 5.531 | -0.631 | 3.019 | -0.313 | 7.036 | -4.008 |
| Ascend | 1.526 | -1.153 | 1.692 | -4.470 | 1.261 | -2.071 | 4.774 | -6.269 |
| PTO | 2.846 | +0.167 | 1.156 | -5.006 | 1.214 | -2.117 | 6.094 | -4.950 |

### Group 16 · Linear + silu + Linear + mul

- Linear · 模块 `mlp.gate_proj` · FX 节点 `linear_4` · `qwen3.py:80`
- silu · 模块 `mlp` · FX 节点 `silu` · `qwen3.py:80`
- Linear · 模块 `mlp.up_proj` · FX 节点 `linear_5` · `qwen3.py:80`
- mul · 模块 `mlp` · FX 节点 `mul_8` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` × 2<br>`aclnnSilu_SiluAiCore_Swish`<br>`aclnnMul_MulAiCore_Mul` | 4 | 21.728 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` × 2<br>`aclnnSilu_SiluAiCore_Swish`<br>`aclnnInplaceMul_MulAiCore_Mul` | 4 | 20.194 | -1.534 | 1.08× |
| Ascend | `tl_mm_1ce5ad41_kernel`<br>`tl_mm_cast_cast_neg_exp_add_div_cast_cast_c_2e6c809e_kernel` | 2 | 17.841 | -3.887 | 1.22× |
| PTO | `tl_mm_781bfb8b_kernel`<br>`tl_mm_cast_cast_neg_exp_add_div_cast_cast_c_9065795a_kernel` | 2 | 17.150 | -4.578 | 1.27× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.830 | — | 5.955 | — | 3.255 | — | 8.193 | — | 0.002 | — | 4.034 | — |
| npugraph_ex | 4.879 | +0.049 | 6.076 | +0.121 | 3.287 | +0.032 | 7.774 | -0.420 | 0.002 | 0.000 | 3.398 | -0.636 |
| Ascend | 6.491 | +1.661 | 0.888 | -5.066 | 5.907 | +2.652 | 11.826 | +3.632 | 0.003 | +0.001 | 0.994 | -3.040 |
| PTO | 6.587 | +1.757 | 1.041 | -4.914 | 6.025 | +2.769 | 12.033 | +3.840 | 0.003 | +0.001 | 0.769 | -3.264 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.265 | — | 1.566 | — | 1.005 | — | 1.655 | — |
| npugraph_ex | 1.292 | +0.027 | 1.611 | +0.045 | 0.742 | -0.263 | 0.781 | -0.874 |
| Ascend | 1.864 | +0.599 | 0.571 | -0.995 | 0.467 | -0.538 | 0.331 | -1.324 |
| PTO | 1.840 | +0.575 | 0.589 | -0.978 | 0.468 | -0.537 | 0.331 | -1.324 |
