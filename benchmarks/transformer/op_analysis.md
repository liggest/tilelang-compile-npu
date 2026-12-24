# 算子组与流水线分析

[常规性能报告](report.md) · [算子表格](op_table.md)

本次在 7 号卡运行 `ec8b378`，未开启 ACLGraph。补采的 FX 来源已按每次调用的设备任务、核类型和分块数核对。Qwen3 BF16 的 Triton 结果未通过逐元素校验，最大绝对误差为 0.03125，分组中仅列通过的后端。

常规列来自主报告。诊断列和下方各组来自另一次带标记和流水线计数的采集。任务序列按 kernel 名称和核类型逐条核对，即使一致，两次耗时也会有差异。

总耗时按每次 forward 累加全部设备任务，包含未匹配任务。加速比 = 同一轮采集的 Eager 耗时 / 后端耗时，Δ = 后端 − Eager。流水线可并发，各单元耗时不能相加推算设备耗时。

每组列出原始算子、模块或源码位置。FX 节点名用于区分图中的调用实例，可能与源码变量名不同。

— 表示不适用或基准项，N/A 表示缺少数据。归属不全时仅列已匹配部分，不计算差值和加速比。

## transformer/clip-vit-b32

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 常规任务数 | 常规耗时 (µs) | 常规加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 18 | 114.973 | 1.00× | 18 | 120.677 | 1.00× | 一致 |
| Triton | 15 | 99.956 | 1.15× | 15 | 104.617 | 1.15× | 一致 |
| Ascend | 11 | 77.861 | 1.48× | 11 | 81.597 | 1.48× | 一致 |
| PTO | 11 | 77.720 | 1.48× | 11 | 81.632 | 1.48× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 360/360 | 100.0% | ok |
| Triton | 300/300 | 100.0% | ok |
| Ascend | 220/220 | 100.0% | ok |
| PTO | 220/220 | 100.0% | ok |

### Group 01 · layer_norm

- layer_norm · 模块 `norm1` · FX 节点 `x` · `clip.py:28`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 1 | 5.649 | — | — |
| Triton | `triton_per_fused_native_layer_norm_0` | 1 | 2.871 | -2.779 | 1.97× |
| Ascend | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_51b31d04_kernel` | 1 | 3.093 | -2.556 | 1.83× |
| PTO | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_f793dcf6_kernel` | 1 | 3.023 | -2.626 | 1.87× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.409 | — | 1.015 | — | 1.687 | — | 3.285 | — |
| Triton | 0.466 | +0.057 | 0.274 | -0.741 | 0.308 | -1.378 | 1.125 | -2.160 |
| Ascend | 0.807 | +0.397 | 0.464 | -0.550 | 0.451 | -1.236 | 1.005 | -2.280 |
| PTO | 0.764 | +0.355 | 0.525 | -0.490 | 0.448 | -1.238 | 0.955 | -2.330 |

### Group 02 · Linear

- Linear · 模块 `query` · FX 节点 `linear` · `clip.py:30`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.365 | — | — |
| Triton | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.280 | -0.085 | 1.01× |
| Ascend | `tl_addmm_2b353518_kernel` | 1 | 6.385 | -0.980 | 1.15× |
| PTO | `tl_addmm_ea7eb78a_kernel` | 1 | 6.309 | -1.056 | 1.17× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.072 | — | 5.203 | — | 0.850 | — | 2.530 | — | 0.001 | — | 1.903 | — |
| Triton | 4.065 | -0.007 | 5.082 | -0.122 | 0.848 | -0.002 | 2.293 | -0.237 | 0.001 | 0.000 | 1.939 | +0.036 |
| Ascend | 4.236 | +0.164 | 0.052 | -5.151 | 1.350 | +0.500 | 4.236 | +1.705 | 0.001 | 0.000 | 0.905 | -0.998 |
| PTO | 4.195 | +0.123 | 0.052 | -5.151 | 1.335 | +0.486 | 4.285 | +1.755 | 0.001 | 0.000 | 0.791 | -1.112 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | — | — | — | — | — | — | — | — |
| Triton | — | — | — | — | — | — | — | — |
| Ascend | 0.055 | N/A | 0.102 | N/A | 0.168 | N/A | 0.683 | N/A |
| PTO | 0.041 | N/A | 0.106 | N/A | 0.168 | N/A | 0.598 | N/A |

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
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.183 | — | — |
| Triton | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.147 | -0.036 | 1.01× |
| Ascend | `tl_addmm_2b353518_kernel` | 1 | 6.289 | -0.895 | 1.14× |
| PTO | `tl_addmm_ea7eb78a_kernel` | 1 | 6.822 | -0.361 | 1.05× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.091 | — | 5.014 | — | 0.853 | — | 2.122 | — | 0.001 | — | 1.910 | — |
| Triton | 4.114 | +0.024 | 4.903 | -0.111 | 0.858 | +0.005 | 1.891 | -0.231 | 0.001 | 0.000 | 1.984 | +0.075 |
| Ascend | 4.370 | +0.279 | 0.054 | -4.960 | 1.192 | +0.338 | 3.253 | +1.131 | 0.001 | 0.000 | 0.925 | -0.985 |
| PTO | 4.580 | +0.489 | 0.057 | -4.957 | 1.234 | +0.381 | 3.195 | +1.073 | 0.001 | 0.000 | 1.247 | -0.663 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | — | — | — | — | — | — | — | — |
| Triton | — | — | — | — | — | — | — | — |
| Ascend | 0.055 | N/A | 0.098 | N/A | 0.218 | N/A | 0.707 | N/A |
| PTO | 0.041 | N/A | 0.097 | N/A | 0.217 | N/A | 1.124 | N/A |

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
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.118 | — | — |
| Triton | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.201 | +0.083 | 0.99× |
| Ascend | `tl_addmm_2b353518_kernel` | 1 | 6.454 | -0.664 | 1.10× |
| PTO | `tl_addmm_ea7eb78a_kernel` | 1 | 6.369 | -0.749 | 1.12× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.109 | — | 4.943 | — | 0.857 | — | 2.154 | — | 0.001 | — | 1.913 | — |
| Triton | 4.128 | +0.019 | 4.924 | -0.019 | 0.861 | +0.004 | 1.888 | -0.267 | 0.001 | 0.000 | 2.018 | +0.105 |
| Ascend | 4.437 | +0.328 | 0.055 | -4.888 | 1.214 | +0.356 | 3.151 | +0.997 | 0.001 | 0.000 | 1.059 | -0.854 |
| PTO | 4.399 | +0.290 | 0.055 | -4.888 | 1.210 | +0.353 | 3.297 | +1.143 | 0.001 | 0.000 | 0.965 | -0.948 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | — | — | — | — | — | — | — | — |
| Triton | — | — | — | — | — | — | — | — |
| Ascend | 0.055 | N/A | 0.098 | N/A | 0.110 | N/A | 0.749 | N/A |
| PTO | 0.041 | N/A | 0.099 | N/A | 0.111 | N/A | 0.678 | N/A |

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
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 5 | 29.598 | — | — |
| Triton | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`triton_poi_fused_clone_transpose_1` | 5 | 26.831 | -2.767 | 1.10× |
| Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 1 | 12.060 | -17.538 | 2.45× |
| PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 1 | 11.840 | -17.758 | 2.50× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.426 | — | 0.151 | — | 0.219 | — | 0.590 | — | 0.001 | — | 8.087 | — |
| Triton | 1.347 | -0.079 | 0.143 | -0.009 | 0.207 | -0.012 | 0.561 | -0.028 | 0.001 | 0.000 | 8.260 | +0.172 |
| Ascend | 1.407 | -0.019 | 0.149 | -0.002 | 0.217 | -0.003 | 0.495 | -0.095 | 0.001 | 0.000 | 8.948 | +0.860 |
| PTO | 1.387 | -0.039 | 0.147 | -0.004 | 0.213 | -0.006 | 0.487 | -0.103 | 0.001 | 0.000 | 8.893 | +0.805 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 3.275 | — | 4.068 | — | 0.484 | — | 19.249 | — |
| Triton | 2.409 | -0.866 | 3.396 | -0.672 | 0.676 | +0.192 | 18.223 | -1.026 |
| Ascend | 0.272 | -3.003 | 0.237 | -3.831 | 0.567 | +0.084 | 9.355 | -9.894 |
| PTO | 0.272 | -3.003 | 0.280 | -3.788 | 0.589 | +0.105 | 9.024 | -10.225 |

### Group 12 · Linear + add + layer_norm + Linear + add

- Linear · 模块 `output` · FX 节点 `linear_3` · `clip.py:34`
- add · FX 节点 `residual` · `clip.py:34` · `residual = tokens + self.output(context.transpose(1, 2).reshape(tokens.shape))`
- layer_norm · 模块 `norm2` · FX 节点 `layer_norm_1` · `clip.py:35`
- Linear · 模块 `fc2` · FX 节点 `linear_5` · `clip.py:36`
- add · FX 节点 `add_1` · `clip.py:36` · `return residual + self.fc2(quick_gelu(hidden))`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` × 2<br>`aclnnAdd_AddAiCore_Add` × 2<br>`aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5 | 36.806 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` × 2<br>`triton_per_fused_addmm_native_layer_norm_2`<br>`triton_poi_fused_addmm_4` | 4 | 32.150 | -4.656 | 1.14× |
| Ascend | `tl_mm_479823d7_kernel`<br>`tl_add_add_sum_div_add_add_sub_square_sum_a_98a2b272_kernel`<br>`tl_mm_8a6a0d44_kernel`<br>`tl_add_add_add_add_f44e63c6_kernel` | 4 | 28.138 | -8.669 | 1.31× |
| PTO | `tl_mm_db013bbf_kernel`<br>`tl_add_add_sum_div_add_add_sub_square_sum_a_8917ced8_kernel`<br>`tl_mm_4096b027_kernel`<br>`tl_add_add_add_add_0db21bab_kernel` | 4 | 28.063 | -8.743 | 1.31× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 19.410 | — | 21.547 | — | 4.110 | — | 14.271 | — | 0.002 | — | 5.044 | — |
| Triton | 19.549 | +0.140 | 21.391 | -0.156 | 4.133 | +0.023 | 11.843 | -2.428 | 0.002 | 0.000 | 5.145 | +0.101 |
| Ascend | 19.579 | +0.170 | 0.424 | -21.123 | 5.758 | +1.648 | 19.200 | +4.929 | 0.002 | 0.000 | 1.838 | -3.206 |
| PTO | 19.545 | +0.135 | 0.423 | -21.124 | 5.696 | +1.586 | 19.170 | +4.899 | 0.002 | 0.000 | 1.760 | -3.284 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.756 | — | 2.464 | — | 2.936 | — | 5.241 | — |
| Triton | 0.633 | -0.124 | 1.264 | -1.200 | 0.555 | -2.381 | 3.023 | -2.218 |
| Ascend | 0.829 | +0.072 | 1.369 | -1.096 | 0.832 | -2.103 | 1.098 | -4.143 |
| PTO | 0.823 | +0.067 | 1.338 | -1.126 | 0.848 | -2.088 | 1.096 | -4.145 |

### Group 13 · Linear + mul + Sigmoid + mul

- Linear · 模块 `fc1` · FX 节点 `hidden` · `clip.py:35`
- mul · FX 节点 `mul` · `pointwise.py:23` · `return x * torch.sigmoid(1.702 * x)`
- Sigmoid · FX 节点 `sigmoid` · `pointwise.py:23` · `return x * torch.sigmoid(1.702 * x)`
- mul · FX 节点 `mul_1` · `pointwise.py:23` · `return x * torch.sigmoid(1.702 * x)`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnMuls_MulAiCore_Mul`<br>`aclnnSigmoid_SigmoidAiCore_Sigmoid`<br>`aclnnMul_MulAiCore_Mul` | 4 | 26.956 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_mul_sigmoid_view_3` | 2 | 21.136 | -5.820 | 1.28× |
| Ascend | `tl_mm_cc2d587e_kernel`<br>`tl_add_add_mul_sigmoid_mul_7511f1f5_kernel` | 2 | 19.178 | -7.779 | 1.41× |
| PTO | `tl_mm_e4d3766c_kernel`<br>`tl_add_add_mul_sigmoid_mul_d2b43faa_kernel` | 2 | 19.205 | -7.751 | 1.40× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 13.502 | — | 11.483 | — | 1.602 | — | 3.705 | — | 0.001 | — | 2.510 | — |
| Triton | 13.540 | +0.038 | 11.592 | +0.109 | 1.597 | -0.005 | 3.668 | -0.037 | 0.001 | 0.000 | 2.534 | +0.024 |
| Ascend | 13.624 | +0.122 | 0.506 | -10.977 | 1.697 | +0.095 | 7.008 | +3.303 | 0.001 | 0.000 | 0.877 | -1.634 |
| PTO | 13.593 | +0.091 | 0.506 | -10.978 | 1.695 | +0.094 | 7.216 | +3.511 | 0.001 | 0.000 | 0.812 | -1.698 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.943 | — | 2.501 | — | 1.211 | — | 4.225 | — |
| Triton | 0.352 | -0.592 | 0.507 | -1.994 | 0.257 | -0.954 | 1.584 | -2.641 |
| Ascend | 1.127 | +0.183 | 0.910 | -1.592 | 1.221 | +0.010 | 0.704 | -3.521 |
| PTO | 1.184 | +0.240 | 0.900 | -1.601 | 1.211 | +0.001 | 0.676 | -3.550 |

## transformer/qwen3-0_6b-prefill

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 常规任务数 | 常规耗时 (µs) | 常规加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 43 | 352.596 | 1.00× | 43 | 360.098 | 1.00× | 一致 |
| Triton | 21 | 282.733 | 1.25× | 21 | 289.592 | 1.24× | 一致 |
| Ascend | 17 | 264.965 | 1.33× | 17 | 271.417 | 1.33× | 一致 |
| PTO | 17 | 256.769 | 1.37× | 17 | 267.890 | 1.34× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 860/860 | 100.0% | ok |
| Triton | 420/420 | 100.0% | ok |
| Ascend | 340/340 | 100.0% | ok |
| PTO | 340/340 | 100.0% | ok |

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
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 6 | 18.778 | — | — |
| Triton | `triton_per_fused_add_mean_mul_pow_rsqrt_0` | 1 | 2.881 | -15.897 | 6.52× |
| Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_a9e829fa_kernel` | 1 | 3.863 | -14.915 | 4.86× |
| PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_aee30219_kernel` | 1 | 4.665 | -14.112 | 4.02× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.186 | — | 4.131 | — | 1.370 | — | 9.291 | — |
| Triton | 0.337 | -0.849 | 0.442 | -3.689 | 0.209 | -1.161 | 1.121 | -8.170 |
| Ascend | 0.730 | -0.456 | 0.884 | -3.247 | 1.013 | -0.357 | 0.528 | -8.763 |
| PTO | 1.586 | +0.400 | 0.651 | -3.480 | 0.990 | -0.380 | 0.570 | -8.721 |

### Group 03 · to

- to · 模块 `input_layernorm` · FX 节点 `to` · `qwen3.py:44`

无设备任务。

### Group 04 · Linear

- Linear · 模块 `self_attn.q_proj` · FX 节点 `linear` · `qwen3.py:59`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 29.449 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 1 | 29.738 | +0.289 | 0.99× |
| Ascend | `tl_mm_977d9a89_kernel` | 1 | 28.549 | -0.900 | 1.03× |
| PTO | `tl_mm_03450305_kernel` | 1 | 28.689 | -0.760 | 1.03× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 25.470 | — | 16.521 | — | 2.345 | — | 7.846 | — | 0.001 | — | 2.609 | — |
| Triton | 25.585 | +0.116 | 16.663 | +0.142 | 2.356 | +0.011 | 8.375 | +0.529 | 0.001 | 0.000 | 2.686 | +0.077 |
| Ascend | 25.436 | -0.034 | 1.163 | -15.358 | 3.664 | +1.318 | 16.502 | +8.656 | 0.001 | 0.000 | 1.220 | -1.389 |
| PTO | 25.541 | +0.072 | 1.216 | -15.305 | 3.687 | +1.342 | 16.859 | +9.013 | 0.001 | 0.000 | 1.499 | -1.110 |

### Group 05 · view + square + mean + add + rsqrt + mul + mul + npu_rotary_mul

- view · 模块 `self_attn` · FX 节点 `view` · `qwen3.py:59`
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
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 7 | 24.856 | — | — |
| Triton | `triton_per_fused_add_mean_mul_npu_rotary_mul_p_1`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 8.610 | -16.246 | 2.89× |
| Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_667a503a_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 10.320 | -14.536 | 2.41× |
| PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_531db6e8_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 9.280 | -15.576 | 2.68× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.979 | — | 6.781 | — | 2.364 | — | 11.964 | — |
| Triton | 0.999 | -0.980 | 1.750 | -5.031 | 0.730 | -1.634 | 4.028 | -7.936 |
| Ascend | 2.205 | +0.226 | 1.959 | -4.823 | 0.894 | -1.471 | 3.747 | -8.217 |
| PTO | 1.537 | -0.443 | 2.066 | -4.715 | 0.839 | -1.525 | 3.459 | -8.505 |

### Group 06 · float

- float · 模块 `self_attn.q_norm` · FX 节点 `wide_1` · `qwen3.py:42`

无设备任务。

### Group 07 · to

- to · 模块 `self_attn.q_norm` · FX 节点 `to_1` · `qwen3.py:44`

无设备任务。

### Group 08 · Linear

- Linear · 模块 `self_attn.k_proj` · FX 节点 `linear_1` · `qwen3.py:60`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 16.841 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 1 | 17.157 | +0.316 | 0.98× |
| Ascend | `tl_mm_77b52018_kernel` | 1 | 14.935 | -1.906 | 1.13× |
| PTO | `tl_mm_f9a2fe57_kernel` | 1 | 14.859 | -1.983 | 1.13× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 13.110 | — | 8.440 | — | 1.746 | — | 4.885 | — | 0.001 | — | 2.449 | — |
| Triton | 13.095 | -0.014 | 8.541 | +0.101 | 1.744 | -0.002 | 5.421 | +0.536 | 0.001 | 0.000 | 2.452 | +0.003 |
| Ascend | 13.017 | -0.093 | 0.501 | -7.939 | 1.877 | +0.130 | 7.042 | +2.157 | 0.001 | 0.000 | 0.839 | -1.610 |
| PTO | 12.953 | -0.156 | 0.501 | -7.939 | 1.868 | +0.121 | 6.434 | +1.550 | 0.001 | 0.000 | 0.831 | -1.619 |

### Group 09 · view + square + mean + add + rsqrt + mul + mul + npu_rotary_mul

- view · 模块 `self_attn` · FX 节点 `view_1` · `qwen3.py:60`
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
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 7 | 22.420 | — | — |
| Triton | `triton_per_fused_add_mean_mul_npu_rotary_mul_p_2`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 7.608 | -14.812 | 2.95× |
| Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_122407d0_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 8.722 | -13.698 | 2.57× |
| PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_a78e1db8_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 7.806 | -14.614 | 2.87× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.563 | — | 6.768 | — | 2.121 | — | 11.869 | — |
| Triton | 0.582 | -0.981 | 1.417 | -5.351 | 0.647 | -1.474 | 4.273 | -7.596 |
| Ascend | 1.317 | -0.247 | 1.671 | -5.097 | 0.600 | -1.522 | 3.530 | -8.338 |
| PTO | 1.218 | -0.345 | 1.582 | -5.185 | 0.567 | -1.554 | 3.510 | -8.358 |

### Group 10 · float

- float · 模块 `self_attn.k_norm` · FX 节点 `wide_2` · `qwen3.py:42`

无设备任务。

### Group 11 · to

- to · 模块 `self_attn.k_norm` · FX 节点 `to_2` · `qwen3.py:44`

无设备任务。

### Group 12 · Linear

- Linear · 模块 `self_attn.v_proj` · FX 节点 `linear_2` · `qwen3.py:61`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 16.922 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 1 | 17.178 | +0.255 | 0.99× |
| Ascend | `tl_mm_77b52018_kernel` | 1 | 14.894 | -2.029 | 1.14× |
| PTO | `tl_mm_f9a2fe57_kernel` | 1 | 14.891 | -2.031 | 1.14× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 13.060 | — | 8.417 | — | 1.740 | — | 5.312 | — | 0.001 | — | 2.434 | — |
| Triton | 13.098 | +0.037 | 8.516 | +0.100 | 1.745 | +0.005 | 5.421 | +0.109 | 0.001 | 0.000 | 2.463 | +0.029 |
| Ascend | 12.970 | -0.090 | 0.493 | -7.924 | 1.870 | +0.130 | 7.132 | +1.820 | 0.001 | 0.000 | 0.839 | -1.595 |
| PTO | 12.975 | -0.085 | 0.495 | -7.921 | 1.865 | +0.125 | 6.836 | +1.524 | 0.001 | 0.000 | 0.838 | -1.596 |

### Group 13 · view + transpose + transpose + transpose + scaled_dot_product_attention + transpose + flatten

- view · 模块 `self_attn` · FX 节点 `v` · `qwen3.py:61`
- transpose · 模块 `self_attn` · FX 节点 `transpose` · `qwen3.py:63`
- transpose · 模块 `self_attn` · FX 节点 `transpose_1` · `qwen3.py:64`
- transpose · 模块 `self_attn` · FX 节点 `transpose_2` · `qwen3.py:65`
- scaled_dot_product_attention · 模块 `self_attn` · FX 节点 `context` · `qwen3.py:62`
- transpose · 模块 `self_attn` · FX 节点 `transpose_3` · `qwen3.py:69`
- flatten · 模块 `self_attn` · FX 节点 `flatten` · `qwen3.py:69`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 6 | 47.998 | — | — |
| Triton | `triton_poi_fused_logical_not_npu_fusion_attent_3`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`triton_poi_fused_clone_transpose_4` | 6 | 44.765 | -3.233 | 1.07× |
| Ascend | `tl_logical_not_07b7d0af_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 30.374 | -17.625 | 1.58× |
| PTO | `tl_logical_not_160190b7_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 29.177 | -18.821 | 1.65× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 11.363 | — | 0.424 | — | 0.849 | — | 1.539 | — | 0.001 | — | 10.276 | — |
| Triton | 10.946 | -0.417 | 0.409 | -0.016 | 0.815 | -0.034 | 1.456 | -0.083 | 0.001 | 0.000 | 8.636 | -1.640 |
| Ascend | 11.123 | -0.240 | 0.415 | -0.009 | 0.815 | -0.034 | 1.698 | +0.159 | 0.001 | 0.000 | 12.920 | +2.645 |
| PTO | 11.568 | +0.205 | 0.432 | +0.008 | 0.846 | -0.003 | 1.802 | +0.262 | 0.001 | 0.000 | 11.259 | +0.983 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 7.172 | — | 4.072 | — | 1.008 | — | 22.104 | — |
| Triton | 5.738 | -1.434 | 4.405 | +0.334 | 2.230 | +1.222 | 21.602 | -0.502 |
| Ascend | 1.015 | -6.157 | 0.610 | -3.462 | 1.387 | +0.379 | 17.143 | -4.961 |
| PTO | 1.151 | -6.021 | 0.873 | -3.199 | 1.337 | +0.329 | 12.376 | -9.728 |

### Group 14 · Linear

- Linear · 模块 `self_attn.o_proj` · FX 节点 `linear_3` · `qwen3.py:69`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 29.509 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 1 | 29.622 | +0.113 | 1.00× |
| Ascend | `tl_mm_20367e4f_kernel` | 1 | 27.617 | -1.892 | 1.07× |
| PTO | `tl_mm_515a7b0c_kernel` | 1 | 27.530 | -1.979 | 1.07× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 25.474 | — | 16.696 | — | 3.413 | — | 9.866 | — | 0.001 | — | 3.310 | — |
| Triton | 25.477 | +0.003 | 16.766 | +0.070 | 3.413 | +0.001 | 10.545 | +0.680 | 0.001 | 0.000 | 3.401 | +0.092 |
| Ascend | 25.584 | +0.111 | 0.564 | -16.132 | 3.562 | +0.149 | 13.788 | +3.922 | 0.001 | 0.000 | 1.075 | -2.235 |
| PTO | 25.501 | +0.028 | 0.570 | -16.126 | 3.552 | +0.139 | 13.629 | +3.763 | 0.001 | 0.000 | 1.087 | -2.223 |

### Group 15 · add + square + mean + add + rsqrt + mul + mul + add

- add · FX 节点 `x` · `qwen3.py:94` · `x = x + self.self_attn(self.input_layernorm(x), cos, sin, allowed)`
- square · 模块 `post_attention_layernorm` · FX 节点 `square_3` · `qwen3.py:43`
- mean · 模块 `post_attention_layernorm` · FX 节点 `mean_3` · `qwen3.py:43`
- add · 模块 `post_attention_layernorm` · FX 节点 `add_4` · `qwen3.py:43`
- rsqrt · 模块 `post_attention_layernorm` · FX 节点 `inv_3` · `qwen3.py:43`
- mul · 模块 `post_attention_layernorm` · FX 节点 `mul_6` · `qwen3.py:44`
- mul · 模块 `post_attention_layernorm` · FX 节点 `mul_7` · `qwen3.py:44`
- add · FX 节点 `add_5` · `qwen3.py:95` · `return x + self.mlp(self.post_attention_layernorm(x))`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAdd_AddAiCore_Add` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 8 | 24.447 | — | — |
| Triton | `triton_per_fused_add_mean_mul_pow_rsqrt_5`<br>`triton_poi_fused_7` | 2 | 6.733 | -17.713 | 3.63× |
| Ascend | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_66060d4c_kernel`<br>`tl_add_add_7b425360_kernel` | 2 | 8.443 | -16.003 | 2.90× |
| PTO | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_0a66146d_kernel`<br>`tl_add_add_76f73f02_kernel` | 2 | 8.630 | -15.816 | 2.83× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.494 | — | 5.859 | — | 2.711 | — | 11.142 | — |
| Triton | 0.570 | -0.924 | 1.504 | -4.356 | 0.512 | -2.200 | 2.894 | -8.248 |
| Ascend | 1.328 | -0.166 | 1.857 | -4.003 | 1.772 | -0.939 | 1.096 | -10.046 |
| PTO | 2.057 | +0.563 | 1.767 | -4.093 | 1.894 | -0.817 | 1.090 | -10.052 |

### Group 16 · float

- float · 模块 `post_attention_layernorm` · FX 节点 `wide_3` · `qwen3.py:42`

无设备任务。

### Group 17 · to

- to · 模块 `post_attention_layernorm` · FX 节点 `to_3` · `qwen3.py:44`

无设备任务。

### Group 18 · Linear + silu + mul

- Linear · 模块 `mlp.gate_proj` · FX 节点 `linear_4` · `qwen3.py:80`
- silu · 模块 `mlp` · FX 节点 `silu` · `qwen3.py:80`
- mul · 模块 `mlp` · FX 节点 `mul_8` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3`<br>`aclnnSilu_SiluAiCore_Swish`<br>`aclnnMul_MulAiCore_Mul` | 3 | 47.517 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_matmul_silu_6` | 2 | 43.988 | -3.528 | 1.08× |
| Ascend | `tl_mm_18f4130e_kernel`<br>`tl_neg_exp_add_div_mul_6634622e_kernel` | 2 | 45.043 | -2.474 | 1.05× |
| PTO | `tl_mm_4dd1757b_kernel`<br>`tl_neg_exp_add_div_mul_ad976726_kernel` | 2 | 44.151 | -3.366 | 1.08× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 35.495 | — | 23.105 | — | 2.660 | — | 9.067 | — | 0.001 | — | 2.651 | — |
| Triton | 35.502 | +0.008 | 23.077 | -0.028 | 2.661 | +0.001 | 8.282 | -0.785 | 0.001 | 0.000 | 2.639 | -0.012 |
| Ascend | 35.949 | +0.454 | 1.251 | -21.854 | 4.243 | +1.583 | 20.012 | +10.944 | 0.001 | 0.000 | 1.035 | -1.616 |
| PTO | 35.735 | +0.241 | 1.205 | -21.900 | 4.216 | +1.556 | 19.891 | +10.824 | 0.001 | 0.000 | 1.066 | -1.585 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.834 | — | 2.430 | — | 1.192 | — | 2.082 | — |
| Triton | 0.550 | -0.284 | 1.293 | -1.137 | 0.485 | -0.707 | 1.269 | -0.813 |
| Ascend | 2.706 | +1.872 | 2.321 | -0.109 | 2.478 | +1.286 | 0.674 | -1.407 |
| PTO | 2.599 | +1.765 | 2.205 | -0.225 | 2.433 | +1.241 | 0.514 | -1.568 |

### Group 19 · Linear

- Linear · 模块 `mlp.up_proj` · FX 节点 `linear_5` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 39.923 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 1 | 39.846 | -0.077 | 1.00× |
| Ascend | `tl_mm_18f4130e_kernel` | 1 | 38.719 | -1.204 | 1.03× |
| PTO | `tl_mm_4dd1757b_kernel` | 1 | 38.335 | -1.589 | 1.04× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 35.700 | — | 23.111 | — | 2.676 | — | 8.238 | — | 0.001 | — | 2.620 | — |
| Triton | 35.664 | -0.036 | 23.084 | -0.027 | 2.673 | -0.003 | 8.146 | -0.092 | 0.001 | 0.000 | 2.609 | -0.011 |
| Ascend | 35.840 | +0.140 | 1.298 | -21.813 | 4.228 | +1.552 | 15.536 | +7.298 | 0.001 | 0.000 | 1.099 | -1.522 |
| PTO | 35.591 | -0.109 | 1.129 | -21.982 | 4.193 | +1.517 | 16.360 | +8.121 | 0.001 | 0.000 | 1.103 | -1.517 |

### Group 20 · Linear

- Linear · 模块 `mlp.down_proj` · FX 节点 `linear_6` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 41.438 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 1 | 41.465 | +0.027 | 1.00× |
| Ascend | `tl_mm_d0dcf733_kernel` | 1 | 39.938 | -1.500 | 1.04× |
| PTO | `tl_mm_99057651_kernel` | 1 | 39.876 | -1.562 | 1.04× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 37.787 | — | 24.625 | — | 5.072 | — | 13.956 | — | 0.001 | — | 4.235 | — |
| Triton | 37.826 | +0.039 | 24.751 | +0.126 | 5.077 | +0.005 | 14.759 | +0.803 | 0.001 | 0.000 | 4.211 | -0.024 |
| Ascend | 37.902 | +0.115 | 0.584 | -24.041 | 5.258 | +0.186 | 27.640 | +13.684 | 0.001 | 0.000 | 1.171 | -3.064 |
| PTO | 37.813 | +0.026 | 0.582 | -24.044 | 5.233 | +0.161 | 27.765 | +13.809 | 0.001 | 0.000 | 1.196 | -3.038 |

## transformer/qwen3-0_6b-prefill-bf16

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 常规任务数 | 常规耗时 (µs) | 常规加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 51 | 201.745 | 1.00× | 51 | 213.239 | 1.00× | 一致 |
| Ascend | 17 | 91.078 | 2.22× | 17 | 99.561 | 2.14× | 一致 |
| PTO | 17 | 95.174 | 2.12× | 17 | 102.555 | 2.08× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 1020/1020 | 100.0% | ok |
| Ascend | 340/340 | 100.0% | ok |
| PTO | 340/340 | 100.0% | ok |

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
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 8 | 25.914 | — | — |
| Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_d77ae12d_kernel` | 1 | 3.900 | -22.014 | 6.64× |
| PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_0a3fed5c_kernel` | 1 | 4.638 | -21.276 | 5.59× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.891 | — | 4.520 | — | 1.905 | — | 11.820 | — |
| Ascend | 1.102 | -0.788 | 0.846 | -3.674 | 0.941 | -0.964 | 0.875 | -10.945 |
| PTO | 1.724 | -0.166 | 0.681 | -3.838 | 0.952 | -0.953 | 0.950 | -10.870 |

### Group 02 · Linear

- Linear · 模块 `self_attn.q_proj` · FX 节点 `linear` · `qwen3.py:59`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 7.051 | — | — |
| Ascend | `tl_mm_199fd140_kernel` | 1 | 6.109 | -0.941 | 1.15× |
| PTO | `tl_mm_b4b3caac_kernel` | 1 | 6.084 | -0.967 | 1.16× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.971 | — | 4.607 | — | 1.221 | — | 4.014 | — | 0.001 | — | 2.168 | — |
| Ascend | 2.197 | +0.225 | 0.633 | -3.975 | 1.884 | +0.663 | 4.322 | +0.308 | 0.001 | 0.000 | 0.781 | -1.387 |
| PTO | 2.189 | +0.218 | 0.640 | -3.968 | 1.856 | +0.635 | 4.329 | +0.315 | 0.001 | 0.000 | 0.598 | -1.570 |

### Group 03 · view + float + square + mean + add + rsqrt + mul + to + mul + npu_rotary_mul

- view · 模块 `self_attn` · FX 节点 `view` · `qwen3.py:59`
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
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 9 | 31.385 | — | — |
| Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_4031ea61_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 8.733 | -22.652 | 3.59× |
| PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_8361915e_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 8.542 | -22.844 | 3.67× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.755 | — | 6.295 | — | 2.401 | — | 15.378 | — |
| Ascend | 1.985 | -0.770 | 1.820 | -4.475 | 0.755 | -1.646 | 3.183 | -12.195 |
| PTO | 1.829 | -0.926 | 1.707 | -4.588 | 0.738 | -1.664 | 3.247 | -12.131 |

### Group 04 · Linear

- Linear · 模块 `self_attn.k_proj` · FX 节点 `linear_1` · `qwen3.py:60`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 5.494 | — | — |
| Ascend | `tl_mm_85f87b75_kernel` | 1 | 5.265 | -0.229 | 1.04× |
| PTO | `tl_mm_f5b87d94_kernel` | 1 | 5.132 | -0.362 | 1.07× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.151 | — | 3.123 | — | 0.917 | — | 2.503 | — | 0.001 | — | 2.115 | — |
| Ascend | 1.333 | +0.182 | 0.397 | -2.726 | 1.315 | +0.398 | 3.745 | +1.242 | 0.001 | 0.000 | 0.536 | -1.580 |
| PTO | 1.335 | +0.184 | 0.413 | -2.710 | 1.406 | +0.489 | 3.577 | +1.074 | 0.001 | 0.000 | 0.546 | -1.570 |

### Group 05 · view + float + square + mean + add + rsqrt + mul + to + mul + npu_rotary_mul

- view · 模块 `self_attn` · FX 节点 `view_1` · `qwen3.py:60`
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
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 9 | 29.100 | — | — |
| Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_76821e74_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 7.762 | -21.338 | 3.75× |
| PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_9f186cbc_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 7.325 | -21.775 | 3.97× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.358 | — | 6.028 | — | 2.462 | — | 15.255 | — |
| Ascend | 1.370 | -0.988 | 1.554 | -4.474 | 0.533 | -1.929 | 3.453 | -11.801 |
| PTO | 1.260 | -1.098 | 1.484 | -4.544 | 0.517 | -1.945 | 3.308 | -11.947 |

### Group 06 · Linear

- Linear · 模块 `self_attn.v_proj` · FX 节点 `linear_2` · `qwen3.py:61`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 5.477 | — | — |
| Ascend | `tl_mm_85f87b75_kernel` | 1 | 5.353 | -0.124 | 1.02× |
| PTO | `tl_mm_f5b87d94_kernel` | 1 | 5.055 | -0.422 | 1.08× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.151 | — | 3.100 | — | 0.917 | — | 2.480 | — | 0.001 | — | 2.120 | — |
| Ascend | 1.347 | +0.195 | 0.376 | -2.724 | 1.397 | +0.480 | 3.908 | +1.428 | 0.001 | 0.000 | 0.632 | -1.488 |
| PTO | 1.301 | +0.150 | 0.363 | -2.737 | 1.391 | +0.474 | 3.642 | +1.162 | 0.001 | 0.000 | 0.610 | -1.510 |

### Group 07 · view

- view · 模块 `self_attn` · FX 节点 `v` · `qwen3.py:61`

无设备任务。

### Group 08 · transpose

- transpose · 模块 `self_attn` · FX 节点 `transpose` · `qwen3.py:63`

无设备任务。

### Group 09 · transpose

- transpose · 模块 `self_attn` · FX 节点 `transpose_1` · `qwen3.py:64`

无设备任务。

### Group 10 · transpose

- transpose · 模块 `self_attn` · FX 节点 `transpose_2` · `qwen3.py:65`

无设备任务。

### Group 11 · scaled_dot_product_attention + transpose + flatten

- scaled_dot_product_attention · 模块 `self_attn` · FX 节点 `context` · `qwen3.py:62`
- transpose · 模块 `self_attn` · FX 节点 `transpose_3` · `qwen3.py:69`
- flatten · 模块 `self_attn` · FX 节点 `flatten` · `qwen3.py:69`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 6 | 38.240 | — | — |
| Ascend | `tl_logical_not_07b7d0af_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 18.122 | -20.119 | 2.11× |
| PTO | `tl_logical_not_160190b7_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 21.975 | -16.266 | 1.74× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.952 | — | 0.510 | — | 0.451 | — | 0.951 | — | 0.002 | — | 9.872 | — |
| Ascend | 0.914 | -0.038 | 0.492 | -0.019 | 0.433 | -0.018 | 1.118 | +0.166 | 0.002 | 0.000 | 10.033 | +0.161 |
| PTO | 1.021 | +0.068 | 0.547 | +0.036 | 0.484 | +0.033 | 1.213 | +0.262 | 0.002 | 0.000 | 11.084 | +1.212 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 8.015 | — | 4.183 | — | 0.784 | — | 21.570 | — |
| Ascend | 1.436 | -6.579 | 0.854 | -3.329 | 1.042 | +0.258 | 12.168 | -9.402 |
| PTO | 1.576 | -6.439 | 0.633 | -3.550 | 0.977 | +0.193 | 14.050 | -7.520 |

### Group 12 · Linear

- Linear · 模块 `self_attn.o_proj` · FX 节点 `linear_3` · `qwen3.py:69`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 8.266 | — | — |
| Ascend | `tl_mm_b0e1869d_kernel` | 1 | 7.386 | -0.879 | 1.12× |
| PTO | `tl_mm_ff0b3395_kernel` | 1 | 7.133 | -1.132 | 1.16× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.249 | — | 2.784 | — | 1.790 | — | 5.352 | — | 0.001 | — | 2.614 | — |
| Ascend | 2.682 | +0.433 | 0.427 | -2.358 | 2.768 | +0.977 | 5.723 | +0.370 | 0.001 | 0.000 | 0.941 | -1.674 |
| PTO | 2.588 | +0.339 | 0.426 | -2.359 | 2.761 | +0.970 | 5.570 | +0.218 | 0.001 | 0.000 | 0.871 | -1.744 |

### Group 13 · add + float + square + mean + add + rsqrt + mul + to + mul + add

- add · FX 节点 `x` · `qwen3.py:94` · `x = x + self.self_attn(self.input_layernorm(x), cos, sin, allowed)`
- float · 模块 `post_attention_layernorm` · FX 节点 `wide_3` · `qwen3.py:42`
- square · 模块 `post_attention_layernorm` · FX 节点 `square_3` · `qwen3.py:43`
- mean · 模块 `post_attention_layernorm` · FX 节点 `mean_3` · `qwen3.py:43`
- add · 模块 `post_attention_layernorm` · FX 节点 `add_4` · `qwen3.py:43`
- rsqrt · 模块 `post_attention_layernorm` · FX 节点 `inv_3` · `qwen3.py:43`
- mul · 模块 `post_attention_layernorm` · FX 节点 `mul_6` · `qwen3.py:44`
- to · 模块 `post_attention_layernorm` · FX 节点 `to_3` · `qwen3.py:44`
- mul · 模块 `post_attention_layernorm` · FX 节点 `mul_7` · `qwen3.py:44`
- add · FX 节点 `add_5` · `qwen3.py:95` · `return x + self.mlp(self.post_attention_layernorm(x))`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAdd_AddAiCore_Add` × 2<br>`aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 10 | 30.224 | — | — |
| Ascend | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_b11b56cf_kernel`<br>`tl_cast_cast_cast_cast_add_cast_cast_cast_c_2ff50c8d_kernel` | 2 | 7.961 | -22.263 | 3.80× |
| PTO | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_bd116b2d_kernel`<br>`tl_cast_cast_cast_cast_add_cast_cast_cast_c_9e71afdf_kernel` | 2 | 8.359 | -21.866 | 3.62× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.638 | — | 6.068 | — | 3.185 | — | 13.147 | — |
| Ascend | 1.704 | -0.933 | 2.136 | -3.932 | 1.664 | -1.521 | 1.673 | -11.473 |
| PTO | 2.500 | -0.137 | 1.536 | -4.532 | 1.679 | -1.506 | 1.813 | -11.334 |

### Group 14 · Linear + silu + mul

- Linear · 模块 `mlp.gate_proj` · FX 节点 `linear_4` · `qwen3.py:80`
- silu · 模块 `mlp` · FX 节点 `silu` · `qwen3.py:80`
- mul · 模块 `mlp` · FX 节点 `mul_8` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3`<br>`aclnnSilu_SiluAiCore_Swish`<br>`aclnnMul_MulAiCore_Mul` | 3 | 14.365 | — | — |
| Ascend | `tl_mm_1ce5ad41_kernel`<br>`tl_cast_cast_neg_exp_add_div_cast_cast_cast_6560235c_kernel` | 2 | 11.818 | -2.546 | 1.22× |
| PTO | `tl_mm_781bfb8b_kernel`<br>`tl_cast_cast_neg_exp_add_div_cast_cast_cast_bb9560d5_kernel` | 2 | 11.468 | -2.896 | 1.25× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.435 | — | 2.990 | — | 1.639 | — | 4.280 | — | 0.001 | — | 2.262 | — |
| Ascend | 2.874 | +0.440 | 0.686 | -2.304 | 2.227 | +0.588 | 4.665 | +0.386 | 0.001 | 0.000 | 0.785 | -1.476 |
| PTO | 2.845 | +0.410 | 0.685 | -2.305 | 2.227 | +0.588 | 4.615 | +0.336 | 0.001 | 0.000 | 0.593 | -1.669 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.251 | — | 1.501 | — | 0.950 | — | 1.984 | — |
| Ascend | 2.845 | +1.594 | 1.940 | +0.439 | 2.554 | +1.604 | 0.669 | -1.315 |
| PTO | 2.753 | +1.501 | 1.904 | +0.404 | 2.548 | +1.598 | 0.616 | -1.368 |

### Group 15 · Linear

- Linear · 模块 `mlp.up_proj` · FX 节点 `linear_5` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 7.785 | — | — |
| Ascend | `tl_mm_1ce5ad41_kernel` | 1 | 6.061 | -1.724 | 1.28× |
| PTO | `tl_mm_781bfb8b_kernel` | 1 | 5.831 | -1.954 | 1.34× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.442 | — | 2.967 | — | 1.646 | — | 3.850 | — | 0.001 | — | 2.339 | — |
| Ascend | 2.910 | +0.469 | 0.619 | -2.348 | 2.380 | +0.734 | 4.143 | +0.292 | 0.001 | 0.000 | 0.793 | -1.546 |
| PTO | 2.828 | +0.386 | 0.613 | -2.354 | 2.320 | +0.674 | 3.970 | +0.119 | 0.001 | 0.000 | 0.604 | -1.735 |

### Group 16 · Linear

- Linear · 模块 `mlp.down_proj` · FX 节点 `linear_6` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 9.938 | — | — |
| Ascend | `tl_mm_d0f45704_kernel` | 1 | 11.090 | +1.152 | 0.90× |
| PTO | `tl_mm_58806232_kernel` | 1 | 11.014 | +1.076 | 0.90× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 3.273 | — | 2.591 | — | 2.604 | — | 7.066 | — | 0.001 | — | 3.045 | — |
| Ascend | 3.742 | +0.469 | 0.398 | -2.193 | 3.803 | +1.200 | 9.675 | +2.609 | 0.001 | 0.000 | 1.019 | -2.027 |
| PTO | 3.744 | +0.471 | 0.402 | -2.188 | 3.861 | +1.257 | 9.592 | +2.526 | 0.001 | 0.000 | 0.965 | -2.080 |
