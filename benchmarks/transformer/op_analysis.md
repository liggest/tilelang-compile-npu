# 算子组与流水线分析

[常规性能报告](report.md) · [算子分析表格](op_table.md)

本次在 7 号卡运行 `aa9117f`，未开启 ACLGraph。分组仅列通过校验的后端，Triton-Ascend 的精度问题见主报告。

主报告和诊断各采集 20 次 forward，kernel 名称、核类型和 Block 数逐条一致。分组耗时和流水线数据来自诊断采集。诊断时跟踪 FX 节点替换和原生注意力调用，按同一组原始算子比较各后端。

Qwen3 的 Q、K 分别成组，每组包含按 head 的 RMSNorm 和 RoPE。两种精度下，TileLang Ascend 和 PTO 在每组都只执行一个 kernel。

耗时单位为 µs。加速比 = 同轮采集的 Eager 耗时 / 后端耗时，Δ = 后端 − Eager。流水线可并行，耗时不能直接相加。— 表示不适用或基准项，N/A 表示无可比较的基准或缺少数据。

## transformer/clip-vit-b32

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 常规任务数 | 常规耗时 (µs) | 常规加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 18 | 105.025 | 1.00× | 18 | 110.770 | 1.00× | 一致 |
| Triton | 15 | 89.955 | 1.17× | 15 | 94.909 | 1.17× | 一致 |
| Ascend | 11 | 73.754 | 1.42× | 11 | 76.881 | 1.44× | 一致 |
| PTO | 11 | 73.141 | 1.44× | 11 | 77.159 | 1.44× | 一致 |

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
| Eager | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 1 | 5.268 | — | — |
| Triton | `triton_per_fused_native_layer_norm_0` | 1 | 2.617 | -2.651 | 2.01× |
| Ascend | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_51b31d04_kernel` | 1 | 2.761 | -2.506 | 1.91× |
| PTO | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_f793dcf6_kernel` | 1 | 2.718 | -2.550 | 1.94× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.423 | — | 1.013 | — | 1.717 | — | 2.635 | — |
| Triton | 0.471 | +0.048 | 0.284 | -0.728 | 0.317 | -1.400 | 0.800 | -1.835 |
| Ascend | 0.765 | +0.342 | 0.599 | -0.414 | 0.415 | -1.302 | 0.535 | -2.100 |
| PTO | 0.742 | +0.319 | 0.584 | -0.429 | 0.412 | -1.304 | 0.533 | -2.102 |

### Group 02 · Linear

- Linear · 模块 `query` · FX 节点 `linear` · `clip.py:30`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.098 | — | — |
| Triton | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.088 | -0.010 | 1.00× |
| Ascend | `tl_addmm_2b353518_kernel` | 1 | 6.595 | -0.503 | 1.08× |
| PTO | `tl_addmm_ea7eb78a_kernel` | 1 | 6.551 | -0.547 | 1.08× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.067 | — | 5.202 | — | 0.849 | — | 2.534 | — | 0.001 | — | 1.626 | — |
| Triton | 4.075 | +0.008 | 5.190 | -0.012 | 0.850 | +0.002 | 2.500 | -0.034 | 0.001 | 0.000 | 1.648 | +0.022 |
| Ascend | 4.343 | +0.276 | 0.053 | -5.149 | 1.324 | +0.476 | 4.142 | +1.608 | 0.001 | 0.000 | 1.021 | -0.605 |
| PTO | 4.328 | +0.261 | 0.054 | -5.149 | 1.332 | +0.483 | 4.165 | +1.631 | 0.001 | 0.000 | 1.015 | -0.611 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | — | — | — | — | — | — | — | — |
| Triton | — | — | — | — | — | — | — | — |
| Ascend | 0.055 | N/A | 0.097 | N/A | 0.167 | N/A | 0.913 | N/A |
| PTO | 0.041 | N/A | 0.099 | N/A | 0.165 | N/A | 0.966 | N/A |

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
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.948 | — | — |
| Triton | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.941 | -0.007 | 1.00× |
| Ascend | `tl_addmm_2b353518_kernel` | 1 | 6.420 | -0.528 | 1.08× |
| PTO | `tl_addmm_ea7eb78a_kernel` | 1 | 6.464 | -0.484 | 1.07× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.099 | — | 5.040 | — | 0.855 | — | 2.145 | — | 0.001 | — | 1.647 | — |
| Triton | 4.092 | -0.006 | 5.038 | -0.002 | 0.854 | -0.001 | 2.147 | +0.002 | 0.001 | 0.000 | 1.655 | +0.008 |
| Ascend | 4.418 | +0.319 | 0.055 | -4.985 | 1.218 | +0.363 | 3.256 | +1.111 | 0.001 | 0.000 | 0.981 | -0.666 |
| PTO | 4.443 | +0.345 | 0.056 | -4.984 | 1.226 | +0.371 | 3.331 | +1.187 | 0.001 | 0.000 | 1.005 | -0.642 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | — | — | — | — | — | — | — | — |
| Triton | — | — | — | — | — | — | — | — |
| Ascend | 0.055 | N/A | 0.101 | N/A | 0.215 | N/A | 0.655 | N/A |
| PTO | 0.041 | N/A | 0.100 | N/A | 0.215 | N/A | 0.708 | N/A |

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
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.913 | — | — |
| Triton | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.979 | +0.067 | 0.99× |
| Ascend | `tl_addmm_2b353518_kernel` | 1 | 6.901 | -0.012 | 1.00× |
| PTO | `tl_addmm_ea7eb78a_kernel` | 1 | 6.879 | -0.034 | 1.00× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.085 | — | 5.041 | — | 0.852 | — | 2.174 | — | 0.001 | — | 1.606 | — |
| Triton | 4.098 | +0.013 | 5.055 | +0.014 | 0.855 | +0.003 | 2.169 | -0.005 | 0.001 | 0.000 | 1.675 | +0.069 |
| Ascend | 4.569 | +0.483 | 0.057 | -4.985 | 1.223 | +0.370 | 3.120 | +0.946 | 0.001 | 0.000 | 1.336 | -0.271 |
| PTO | 4.584 | +0.499 | 0.057 | -4.984 | 1.247 | +0.394 | 3.220 | +1.046 | 0.001 | 0.000 | 1.298 | -0.308 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | — | — | — | — | — | — | — | — |
| Triton | — | — | — | — | — | — | — | — |
| Ascend | 0.055 | N/A | 0.103 | N/A | 0.220 | N/A | 1.075 | N/A |
| PTO | 0.041 | N/A | 0.103 | N/A | 0.220 | N/A | 1.176 | N/A |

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
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 5 | 22.350 | — | — |
| Triton | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`triton_poi_fused_clone_transpose_1` | 5 | 19.530 | -2.820 | 1.14× |
| Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 1 | 6.217 | -16.133 | 3.59× |
| PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 1 | 6.376 | -15.974 | 3.51× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.391 | — | 0.147 | — | 0.214 | — | 0.580 | — | 0.001 | — | 3.349 | — |
| Triton | 1.384 | -0.007 | 0.147 | -0.001 | 0.213 | -0.001 | 0.574 | -0.006 | 0.001 | 0.000 | 3.325 | -0.024 |
| Ascend | 1.353 | -0.038 | 0.143 | -0.004 | 0.208 | -0.006 | 0.473 | -0.107 | 0.001 | 0.000 | 3.391 | +0.043 |
| PTO | 1.377 | -0.014 | 0.146 | -0.002 | 0.212 | -0.002 | 0.482 | -0.098 | 0.001 | 0.000 | 3.572 | +0.223 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 3.362 | — | 4.377 | — | 0.533 | — | 10.657 | — |
| Triton | 2.492 | -0.870 | 3.480 | -0.897 | 0.727 | +0.194 | 9.462 | -1.195 |
| Ascend | 0.272 | -3.090 | 0.264 | -4.113 | 0.510 | -0.023 | 3.512 | -7.145 |
| PTO | 0.272 | -3.090 | 0.266 | -4.112 | 0.508 | -0.025 | 3.541 | -7.116 |

### Group 12 · Linear + add + layer_norm + Linear + add

- Linear · 模块 `output` · FX 节点 `linear_3` · `clip.py:34`
- add · FX 节点 `residual` · `clip.py:34` · `residual = tokens + self.output(context.transpose(1, 2).reshape(tokens.shape))`
- layer_norm · 模块 `norm2` · FX 节点 `layer_norm_1` · `clip.py:35`
- Linear · 模块 `fc2` · FX 节点 `linear_5` · `clip.py:36`
- add · FX 节点 `add_1` · `clip.py:36` · `return residual + self.fc2(quick_gelu(hidden))`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` × 2<br>`aclnnAdd_AddAiCore_Add` × 2<br>`aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5 | 35.863 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` × 2<br>`triton_per_fused_addmm_native_layer_norm_2`<br>`triton_poi_fused_addmm_4` | 4 | 31.071 | -4.792 | 1.15× |
| Ascend | `tl_mm_479823d7_kernel`<br>`tl_add_add_sum_div_add_add_sub_square_sum_a_98a2b272_kernel`<br>`tl_mm_8a6a0d44_kernel`<br>`tl_add_add_add_add_f44e63c6_kernel` | 4 | 28.858 | -7.005 | 1.24× |
| PTO | `tl_mm_db013bbf_kernel`<br>`tl_add_add_sum_div_add_add_sub_square_sum_a_8917ced8_kernel`<br>`tl_mm_4096b027_kernel`<br>`tl_add_add_add_add_0db21bab_kernel` | 4 | 29.040 | -6.823 | 1.23× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 19.430 | — | 21.600 | — | 4.114 | — | 14.319 | — | 0.002 | — | 4.525 | — |
| Triton | 19.467 | +0.036 | 21.506 | -0.094 | 4.116 | +0.001 | 13.548 | -0.771 | 0.002 | 0.000 | 4.446 | -0.079 |
| Ascend | 19.494 | +0.064 | 0.421 | -21.179 | 5.717 | +1.602 | 19.435 | +5.116 | 0.002 | 0.000 | 1.750 | -2.775 |
| PTO | 19.499 | +0.068 | 0.425 | -21.175 | 5.736 | +1.621 | 19.430 | +5.111 | 0.002 | 0.000 | 1.773 | -2.751 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.757 | — | 2.513 | — | 2.951 | — | 4.471 | — |
| Triton | 0.757 | 0.000 | 1.224 | -1.288 | 0.580 | -2.370 | 2.061 | -2.410 |
| Ascend | 0.890 | +0.133 | 1.246 | -1.267 | 0.924 | -2.026 | 2.081 | -2.390 |
| PTO | 0.878 | +0.121 | 1.277 | -1.235 | 0.957 | -1.994 | 2.240 | -2.232 |

### Group 13 · Linear + mul + Sigmoid + mul

- Linear · 模块 `fc1` · FX 节点 `hidden` · `clip.py:35`
- mul · FX 节点 `mul` · `pointwise.py:23` · `return x * torch.sigmoid(1.702 * x)`
- Sigmoid · FX 节点 `sigmoid` · `pointwise.py:23` · `return x * torch.sigmoid(1.702 * x)`
- mul · FX 节点 `mul_1` · `pointwise.py:23` · `return x * torch.sigmoid(1.702 * x)`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnMuls_MulAiCore_Mul`<br>`aclnnSigmoid_SigmoidAiCore_Sigmoid`<br>`aclnnMul_MulAiCore_Mul` | 4 | 26.330 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_mul_sigmoid_view_3` | 2 | 20.682 | -5.648 | 1.27× |
| Ascend | `tl_mm_cc2d587e_kernel`<br>`tl_add_add_mul_sigmoid_mul_d9061867_kernel` | 2 | 19.127 | -7.203 | 1.38× |
| PTO | `tl_mm_e4d3766c_kernel`<br>`tl_add_add_mul_sigmoid_mul_1aa62e39_kernel` | 2 | 19.131 | -7.200 | 1.38× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 13.520 | — | 11.513 | — | 1.604 | — | 3.732 | — | 0.001 | — | 2.258 | — |
| Triton | 13.512 | -0.008 | 11.572 | +0.059 | 1.593 | -0.011 | 3.713 | -0.019 | 0.001 | 0.000 | 2.221 | -0.037 |
| Ascend | 13.575 | +0.055 | 0.518 | -10.995 | 1.695 | +0.091 | 7.230 | +3.498 | 0.001 | 0.000 | 0.632 | -1.626 |
| PTO | 13.595 | +0.075 | 0.522 | -10.991 | 1.695 | +0.091 | 7.396 | +3.664 | 0.001 | 0.000 | 0.617 | -1.641 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.946 | — | 2.461 | — | 1.218 | — | 3.605 | — |
| Triton | 0.680 | -0.266 | 0.509 | -1.952 | 0.283 | -0.935 | 0.930 | -2.675 |
| Ascend | 1.130 | +0.184 | 0.889 | -1.572 | 1.216 | -0.001 | 0.713 | -2.892 |
| PTO | 1.161 | +0.214 | 0.888 | -1.573 | 1.183 | -0.034 | 0.662 | -2.943 |

## transformer/qwen3-0_6b-prefill

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 常规任务数 | 常规耗时 (µs) | 常规加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 43 | 332.674 | 1.00× | 43 | 345.581 | 1.00× | 一致 |
| Triton | 21 | 271.703 | 1.22× | 21 | 276.601 | 1.25× | 一致 |
| Ascend | 15 | 246.894 | 1.35× | 15 | 247.360 | 1.40× | 一致 |
| PTO | 15 | 248.891 | 1.34× | 15 | 250.998 | 1.38× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 860/860 | 100.0% | ok |
| Triton | 420/420 | 100.0% | ok |
| Ascend | 300/300 | 100.0% | ok |
| PTO | 300/300 | 100.0% | ok |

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
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 6 | 18.035 | — | — |
| Triton | `triton_per_fused_add_mean_mul_pow_rsqrt_0` | 1 | 2.645 | -15.389 | 6.82× |
| Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_a9e829fa_kernel` | 1 | 3.582 | -14.453 | 5.03× |
| PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_aee30219_kernel` | 1 | 4.521 | -13.514 | 3.99× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.298 | — | 4.336 | — | 1.371 | — | 7.119 | — |
| Triton | 0.344 | -0.955 | 0.463 | -3.872 | 0.290 | -1.082 | 0.772 | -6.346 |
| Ascend | 0.822 | -0.476 | 0.639 | -3.696 | 1.020 | -0.352 | 0.581 | -6.538 |
| PTO | 1.412 | +0.114 | 0.582 | -3.754 | 1.030 | -0.341 | 0.636 | -6.482 |

### Group 03 · to

- to · 模块 `input_layernorm` · FX 节点 `to` · `qwen3.py:44`

无设备任务。

### Group 04 · Linear

- Linear · 模块 `self_attn.q_proj` · FX 节点 `linear` · `qwen3.py:59`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 29.180 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 1 | 29.209 | +0.029 | 1.00× |
| Ascend | `tl_mm_977d9a89_kernel` | 1 | 28.774 | -0.406 | 1.01× |
| PTO | `tl_mm_03450305_kernel` | 1 | 28.410 | -0.770 | 1.03× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 25.499 | — | 16.514 | — | 2.348 | — | 8.242 | — | 0.001 | — | 2.339 | — |
| Triton | 25.496 | -0.003 | 16.602 | +0.088 | 2.348 | 0.000 | 8.037 | -0.205 | 0.001 | 0.000 | 2.315 | -0.024 |
| Ascend | 25.749 | +0.250 | 1.171 | -15.343 | 3.684 | +1.336 | 16.889 | +8.646 | 0.001 | 0.000 | 1.008 | -1.331 |
| PTO | 25.479 | -0.020 | 1.122 | -15.392 | 3.633 | +1.285 | 16.588 | +8.346 | 0.001 | 0.000 | 1.219 | -1.120 |

### Group 05 · Q 分支 RMSNorm + RoPE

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
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 7 | 23.513 | — | — |
| Triton | `triton_per_fused_add_mean_mul_npu_rotary_mul_p_1`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 7.919 | -15.594 | 2.97× |
| Ascend | `tl_rmsnorm_rope_5057d266_kernel` | 1 | 4.353 | -19.161 | 5.40× |
| PTO | `tl_rmsnorm_rope_385972e0_kernel` | 1 | 4.359 | -19.154 | 5.39× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.109 | — | 6.881 | — | 2.504 | — | 9.256 | — |
| Triton | 1.188 | -0.921 | 2.034 | -4.847 | 0.829 | -1.675 | 2.807 | -6.449 |
| Ascend | 1.999 | -0.110 | 0.661 | -6.220 | 0.398 | -2.107 | 0.501 | -8.755 |
| PTO | 1.994 | -0.116 | 0.648 | -6.233 | 0.464 | -2.040 | 0.517 | -8.739 |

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
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 16.706 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 1 | 16.576 | -0.130 | 1.01× |
| Ascend | `tl_mm_77b52018_kernel` | 1 | 14.950 | -1.756 | 1.12× |
| PTO | `tl_mm_f9a2fe57_kernel` | 1 | 15.067 | -1.639 | 1.11× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 13.069 | — | 8.416 | — | 1.741 | — | 5.346 | — | 0.001 | — | 2.140 | — |
| Triton | 13.019 | -0.050 | 8.413 | -0.003 | 1.734 | -0.007 | 5.187 | -0.159 | 0.001 | 0.000 | 2.132 | -0.008 |
| Ascend | 12.985 | -0.084 | 0.552 | -7.864 | 1.868 | +0.128 | 7.087 | +1.741 | 0.001 | 0.000 | 0.679 | -1.461 |
| PTO | 12.999 | -0.070 | 0.562 | -7.854 | 1.866 | +0.125 | 8.642 | +3.296 | 0.001 | 0.000 | 0.703 | -1.437 |

### Group 09 · K 分支 RMSNorm + RoPE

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
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 7 | 20.481 | — | — |
| Triton | `triton_per_fused_add_mean_mul_npu_rotary_mul_p_2`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 6.742 | -13.740 | 3.04× |
| Ascend | `tl_rmsnorm_rope_09054631_kernel` | 1 | 3.563 | -16.919 | 5.75× |
| PTO | `tl_rmsnorm_rope_98c6a5f0_kernel` | 1 | 3.579 | -16.902 | 5.72× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.602 | — | 6.892 | — | 2.236 | — | 8.740 | — |
| Triton | 0.663 | -0.940 | 1.680 | -5.213 | 0.608 | -1.628 | 2.867 | -5.873 |
| Ascend | 1.302 | -0.301 | 0.324 | -6.568 | 0.341 | -1.895 | 0.618 | -8.123 |
| PTO | 1.291 | -0.312 | 0.311 | -6.581 | 0.427 | -1.808 | 0.603 | -8.137 |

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
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 16.793 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 1 | 16.608 | -0.185 | 1.01× |
| Ascend | `tl_mm_77b52018_kernel` | 1 | 15.454 | -1.339 | 1.09× |
| PTO | `tl_mm_f9a2fe57_kernel` | 1 | 15.411 | -1.382 | 1.09× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 13.065 | — | 8.415 | — | 1.740 | — | 5.437 | — | 0.001 | — | 2.194 | — |
| Triton | 13.099 | +0.034 | 8.501 | +0.086 | 1.745 | +0.005 | 4.813 | -0.623 | 0.001 | 0.000 | 2.160 | -0.034 |
| Ascend | 13.279 | +0.214 | 0.740 | -7.675 | 1.912 | +0.172 | 6.426 | +0.989 | 0.001 | 0.000 | 0.685 | -1.510 |
| PTO | 13.169 | +0.105 | 0.767 | -7.648 | 1.893 | +0.152 | 7.847 | +2.410 | 0.001 | 0.000 | 0.702 | -1.492 |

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
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 6 | 39.298 | — | — |
| Triton | `triton_poi_fused_logical_not_npu_fusion_attent_3`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`triton_poi_fused_clone_transpose_4` | 6 | 37.208 | -2.090 | 1.06× |
| Ascend | `tl_logical_not_07b7d0af_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 20.492 | -18.806 | 1.92× |
| PTO | `tl_logical_not_160190b7_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 20.860 | -18.438 | 1.88× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 10.868 | — | 0.406 | — | 0.811 | — | 1.562 | — | 0.001 | — | 3.552 | — |
| Triton | 10.924 | +0.056 | 0.408 | +0.002 | 0.817 | +0.006 | 1.575 | +0.013 | 0.001 | 0.000 | 3.498 | -0.054 |
| Ascend | 10.758 | -0.110 | 0.402 | -0.004 | 0.788 | -0.024 | 2.024 | +0.461 | 0.001 | 0.000 | 3.205 | -0.347 |
| PTO | 10.913 | +0.045 | 0.407 | +0.002 | 0.798 | -0.013 | 2.038 | +0.476 | 0.001 | 0.000 | 3.661 | +0.109 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 7.381 | — | 4.875 | — | 1.085 | — | 12.603 | — |
| Triton | 5.625 | -1.756 | 4.281 | -0.593 | 2.110 | +1.024 | 11.950 | -0.653 |
| Ascend | 1.031 | -6.349 | 1.076 | -3.799 | 1.273 | +0.187 | 5.261 | -7.342 |
| PTO | 0.983 | -6.398 | 0.768 | -4.106 | 1.273 | +0.188 | 5.674 | -6.929 |

### Group 14 · Linear

- Linear · 模块 `self_attn.o_proj` · FX 节点 `linear_3` · `qwen3.py:69`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 29.245 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 1 | 29.205 | -0.039 | 1.00× |
| Ascend | `tl_mm_20367e4f_kernel` | 1 | 27.563 | -1.682 | 1.06× |
| PTO | `tl_mm_515a7b0c_kernel` | 1 | 28.105 | -1.140 | 1.04× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 25.467 | — | 16.667 | — | 3.412 | — | 10.105 | — | 0.001 | — | 3.045 | — |
| Triton | 25.456 | -0.011 | 16.621 | -0.046 | 3.411 | -0.002 | 9.807 | -0.298 | 0.001 | 0.000 | 3.039 | -0.006 |
| Ascend | 25.566 | +0.099 | 0.541 | -16.126 | 3.561 | +0.149 | 14.669 | +4.564 | 0.001 | 0.000 | 0.829 | -2.216 |
| PTO | 25.804 | +0.337 | 0.803 | -15.865 | 3.598 | +0.186 | 16.310 | +6.204 | 0.001 | 0.000 | 0.951 | -2.095 |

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
| Eager | `aclnnAdd_AddAiCore_Add` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 8 | 24.894 | — | — |
| Triton | `triton_per_fused_add_mean_mul_pow_rsqrt_5`<br>`triton_poi_fused_7` | 2 | 6.424 | -18.470 | 3.88× |
| Ascend | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_66060d4c_kernel`<br>`tl_add_add_7b425360_kernel` | 2 | 6.621 | -18.273 | 3.76× |
| PTO | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_0a66146d_kernel`<br>`tl_add_add_76f73f02_kernel` | 2 | 7.445 | -17.449 | 3.34× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.700 | — | 6.224 | — | 2.923 | — | 8.887 | — |
| Triton | 0.717 | -0.983 | 1.416 | -4.808 | 0.699 | -2.224 | 2.065 | -6.822 |
| Ascend | 1.160 | -0.540 | 1.854 | -4.370 | 1.640 | -1.283 | 1.043 | -7.844 |
| PTO | 1.739 | +0.038 | 1.544 | -4.680 | 1.469 | -1.454 | 1.155 | -7.732 |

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
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3`<br>`aclnnSilu_SiluAiCore_Swish`<br>`aclnnMul_MulAiCore_Mul` | 3 | 46.957 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_matmul_silu_6` | 2 | 43.522 | -3.435 | 1.08× |
| Ascend | `tl_mm_18f4130e_kernel`<br>`tl_neg_exp_add_div_mul_6634622e_kernel` | 2 | 43.321 | -3.636 | 1.08× |
| PTO | `tl_mm_4dd1757b_kernel`<br>`tl_neg_exp_add_div_mul_ad976726_kernel` | 2 | 44.243 | -2.713 | 1.06× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 35.418 | — | 22.729 | — | 2.655 | — | 8.917 | — | 0.001 | — | 2.326 | — |
| Triton | 35.560 | +0.142 | 23.097 | +0.368 | 2.665 | +0.011 | 8.823 | -0.094 | 0.001 | 0.000 | 2.350 | +0.024 |
| Ascend | 35.564 | +0.146 | 1.133 | -21.596 | 4.199 | +1.544 | 19.693 | +10.777 | 0.001 | 0.000 | 0.857 | -1.469 |
| PTO | 35.929 | +0.511 | 1.568 | -21.162 | 4.242 | +1.588 | 18.692 | +9.775 | 0.001 | 0.000 | 0.989 | -1.337 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.817 | — | 2.443 | — | 1.181 | — | 1.630 | — |
| Triton | 0.542 | -0.275 | 1.102 | -1.340 | 0.423 | -0.758 | 0.993 | -0.637 |
| Ascend | 2.414 | +1.597 | 2.160 | -0.283 | 2.147 | +0.966 | 0.628 | -1.002 |
| PTO | 2.388 | +1.570 | 2.156 | -0.286 | 1.959 | +0.778 | 0.738 | -0.892 |

### Group 19 · Linear

- Linear · 模块 `mlp.up_proj` · FX 节点 `linear_5` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 39.246 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 1 | 39.414 | +0.167 | 1.00× |
| Ascend | `tl_mm_18f4130e_kernel` | 1 | 38.706 | -0.540 | 1.01× |
| PTO | `tl_mm_4dd1757b_kernel` | 1 | 39.041 | -0.206 | 1.01× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 35.529 | — | 22.786 | — | 2.663 | — | 8.147 | — | 0.001 | — | 2.339 | — |
| Triton | 35.623 | +0.095 | 22.927 | +0.141 | 2.670 | +0.007 | 8.307 | +0.160 | 0.001 | 0.000 | 2.319 | -0.019 |
| Ascend | 35.812 | +0.283 | 1.219 | -21.566 | 4.221 | +1.558 | 15.930 | +7.782 | 0.001 | 0.000 | 0.966 | -1.373 |
| PTO | 36.028 | +0.499 | 1.441 | -21.345 | 4.246 | +1.583 | 15.106 | +6.959 | 0.001 | 0.000 | 0.977 | -1.361 |

### Group 20 · Linear

- Linear · 模块 `mlp.down_proj` · FX 节点 `linear_6` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 41.232 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 1 | 41.130 | -0.103 | 1.00× |
| Ascend | `tl_mm_d0dcf733_kernel` | 1 | 39.981 | -1.251 | 1.03× |
| PTO | `tl_mm_99057651_kernel` | 1 | 39.957 | -1.275 | 1.03× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 37.817 | — | 24.621 | — | 5.076 | — | 14.417 | — | 0.001 | — | 3.975 | — |
| Triton | 37.805 | -0.012 | 24.740 | +0.119 | 5.074 | -0.002 | 14.518 | +0.102 | 0.001 | 0.000 | 3.884 | -0.091 |
| Ascend | 37.858 | +0.040 | 0.578 | -24.043 | 5.269 | +0.194 | 27.635 | +13.218 | 0.001 | 0.000 | 0.941 | -3.033 |
| PTO | 37.835 | +0.018 | 0.583 | -24.038 | 5.237 | +0.161 | 28.243 | +13.826 | 0.001 | 0.000 | 1.093 | -2.882 |

## transformer/qwen3-0_6b-prefill-bf16

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 常规任务数 | 常规耗时 (µs) | 常规加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 51 | 179.212 | 1.00× | 51 | 197.269 | 1.00× | 一致 |
| Ascend | 15 | 77.863 | 2.30× | 15 | 83.894 | 2.35× | 一致 |
| PTO | 15 | 79.753 | 2.25× | 15 | 83.483 | 2.36× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 1020/1020 | 100.0% | ok |
| Ascend | 300/300 | 100.0% | ok |
| PTO | 300/300 | 100.0% | ok |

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
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 8 | 24.263 | — | — |
| Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_d77ae12d_kernel` | 1 | 3.825 | -20.439 | 6.34× |
| PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_0a3fed5c_kernel` | 1 | 4.605 | -19.659 | 5.27× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.946 | — | 4.496 | — | 2.006 | — | 9.262 | — |
| Ascend | 1.147 | -0.799 | 0.675 | -3.820 | 0.965 | -1.041 | 0.913 | -8.349 |
| PTO | 1.632 | -0.313 | 0.692 | -3.804 | 0.983 | -1.023 | 0.988 | -8.274 |

### Group 02 · Linear

- Linear · 模块 `self_attn.q_proj` · FX 节点 `linear` · `qwen3.py:59`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 6.964 | — | — |
| Ascend | `tl_mm_199fd140_kernel` | 1 | 6.069 | -0.895 | 1.15× |
| PTO | `tl_mm_b4b3caac_kernel` | 1 | 5.968 | -0.996 | 1.17× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.006 | — | 4.785 | — | 1.242 | — | 4.161 | — | 0.001 | — | 1.902 | — |
| Ascend | 2.183 | +0.177 | 0.632 | -4.153 | 1.889 | +0.647 | 4.177 | +0.016 | 0.001 | 0.000 | 0.563 | -1.339 |
| PTO | 2.194 | +0.188 | 0.629 | -4.157 | 1.837 | +0.595 | 4.204 | +0.043 | 0.001 | 0.000 | 0.506 | -1.395 |

### Group 03 · view

- view · 模块 `self_attn` · FX 节点 `view` · `qwen3.py:59`

无设备任务。

### Group 04 · Q 分支 RMSNorm + RoPE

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
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 9 | 28.855 | — | — |
| Ascend | `tl_rmsnorm_rope_c3bb3299_kernel` | 1 | 4.780 | -24.075 | 6.04× |
| PTO | `tl_rmsnorm_rope_e26325f7_kernel` | 1 | 4.783 | -24.072 | 6.03× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.827 | — | 6.378 | — | 2.670 | — | 11.360 | — |
| Ascend | 2.571 | -0.256 | 0.475 | -5.903 | 0.426 | -2.244 | 0.560 | -10.799 |
| PTO | 2.585 | -0.242 | 0.475 | -5.903 | 0.425 | -2.245 | 0.548 | -10.812 |

### Group 05 · Linear

- Linear · 模块 `self_attn.k_proj` · FX 节点 `linear_1` · `qwen3.py:60`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 5.748 | — | — |
| Ascend | `tl_mm_85f87b75_kernel` | 1 | 4.970 | -0.779 | 1.16× |
| PTO | `tl_mm_f5b87d94_kernel` | 1 | 4.367 | -1.381 | 1.32× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.146 | — | 3.669 | — | 0.913 | — | 3.054 | — | 0.001 | — | 1.820 | — |
| Ascend | 1.281 | +0.136 | 0.402 | -3.267 | 1.370 | +0.457 | 3.520 | +0.466 | 0.001 | 0.000 | 0.607 | -1.213 |
| PTO | 1.332 | +0.186 | 0.403 | -3.266 | 1.422 | +0.509 | 2.864 | -0.190 | 0.001 | 0.000 | 0.541 | -1.278 |

### Group 06 · view

- view · 模块 `self_attn` · FX 节点 `view_1` · `qwen3.py:60`

无设备任务。

### Group 07 · K 分支 RMSNorm + RoPE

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
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 9 | 26.573 | — | — |
| Ascend | `tl_rmsnorm_rope_abcb6d81_kernel` | 1 | 3.827 | -22.746 | 6.94× |
| PTO | `tl_rmsnorm_rope_6d69f75a_kernel` | 1 | 3.895 | -22.677 | 6.82× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.433 | — | 6.309 | — | 2.539 | — | 11.451 | — |
| Ascend | 1.601 | -0.832 | 0.244 | -6.066 | 0.430 | -2.109 | 0.557 | -10.894 |
| PTO | 1.620 | -0.812 | 0.234 | -6.075 | 0.436 | -2.103 | 0.531 | -10.920 |

### Group 08 · Linear

- Linear · 模块 `self_attn.v_proj` · FX 节点 `linear_2` · `qwen3.py:61`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 5.737 | — | — |
| Ascend | `tl_mm_85f87b75_kernel` | 1 | 5.059 | -0.678 | 1.13× |
| PTO | `tl_mm_f5b87d94_kernel` | 1 | 4.400 | -1.336 | 1.30× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.141 | — | 3.676 | — | 0.909 | — | 3.057 | — | 0.001 | — | 1.804 | — |
| Ascend | 1.300 | +0.158 | 0.271 | -3.406 | 1.337 | +0.428 | 3.716 | +0.660 | 0.001 | 0.000 | 0.600 | -1.203 |
| PTO | 1.306 | +0.165 | 0.284 | -3.392 | 1.388 | +0.478 | 3.041 | -0.016 | 0.001 | 0.000 | 0.609 | -1.195 |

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
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 6 | 30.839 | — | — |
| Ascend | `tl_logical_not_07b7d0af_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 11.538 | -19.301 | 2.67× |
| PTO | `tl_logical_not_160190b7_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 11.625 | -19.214 | 2.65× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.053 | — | 0.570 | — | 0.499 | — | 1.070 | — | 0.002 | — | 4.984 | — |
| Ascend | 0.992 | -0.061 | 0.531 | -0.039 | 0.470 | -0.029 | 1.434 | +0.364 | 0.002 | 0.000 | 4.669 | -0.314 |
| PTO | 1.013 | -0.040 | 0.542 | -0.028 | 0.481 | -0.019 | 1.473 | +0.403 | 0.002 | 0.000 | 4.582 | -0.402 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 8.386 | — | 4.467 | — | 0.702 | — | 12.822 | — |
| Ascend | 1.367 | -7.019 | 0.751 | -3.715 | 1.206 | +0.504 | 5.753 | -7.069 |
| PTO | 1.491 | -6.895 | 0.783 | -3.684 | 1.213 | +0.511 | 5.582 | -7.240 |

### Group 14 · Linear

- Linear · 模块 `self_attn.o_proj` · FX 节点 `linear_3` · `qwen3.py:69`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 7.946 | — | — |
| Ascend | `tl_mm_b0e1869d_kernel` | 1 | 7.083 | -0.862 | 1.12× |
| PTO | `tl_mm_ff0b3395_kernel` | 1 | 7.135 | -0.810 | 1.11× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.280 | — | 2.757 | — | 1.815 | — | 5.282 | — | 0.001 | — | 2.371 | — |
| Ascend | 2.529 | +0.249 | 0.379 | -2.378 | 2.724 | +0.909 | 5.635 | +0.352 | 0.001 | 0.000 | 0.809 | -1.562 |
| PTO | 2.559 | +0.278 | 0.383 | -2.375 | 2.753 | +0.938 | 5.684 | +0.401 | 0.001 | 0.000 | 0.785 | -1.586 |

### Group 15 · add + float + square + mean + add + rsqrt + mul + to + mul + add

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
| Eager | `aclnnAdd_AddAiCore_Add` × 2<br>`aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 10 | 28.994 | — | — |
| Ascend | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_b11b56cf_kernel`<br>`tl_cast_cast_cast_cast_add_cast_cast_cast_c_2ff50c8d_kernel` | 2 | 6.992 | -22.001 | 4.15× |
| PTO | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_bd116b2d_kernel`<br>`tl_cast_cast_cast_cast_add_cast_cast_cast_c_9e71afdf_kernel` | 2 | 8.096 | -20.898 | 3.58× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.674 | — | 6.196 | — | 3.400 | — | 10.539 | — |
| Ascend | 1.609 | -1.065 | 1.623 | -4.572 | 1.484 | -1.916 | 1.574 | -8.964 |
| PTO | 2.538 | -0.136 | 1.598 | -4.598 | 1.495 | -1.905 | 1.632 | -8.906 |

### Group 16 · Linear + silu + mul

- Linear · 模块 `mlp.gate_proj` · FX 节点 `linear_4` · `qwen3.py:80`
- silu · 模块 `mlp` · FX 节点 `silu` · `qwen3.py:80`
- mul · 模块 `mlp` · FX 节点 `mul_8` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3`<br>`aclnnSilu_SiluAiCore_Swish`<br>`aclnnMul_MulAiCore_Mul` | 3 | 14.192 | — | — |
| Ascend | `tl_mm_1ce5ad41_kernel`<br>`tl_cast_cast_neg_exp_add_div_cast_cast_cast_6560235c_kernel` | 2 | 11.609 | -2.582 | 1.22× |
| PTO | `tl_mm_781bfb8b_kernel`<br>`tl_cast_cast_neg_exp_add_div_cast_cast_cast_bb9560d5_kernel` | 2 | 11.559 | -2.633 | 1.23× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.428 | — | 3.038 | — | 1.634 | — | 4.294 | — | 0.001 | — | 2.009 | — |
| Ascend | 2.844 | +0.417 | 0.693 | -2.345 | 2.252 | +0.619 | 4.563 | +0.270 | 0.001 | 0.000 | 0.589 | -1.420 |
| PTO | 2.855 | +0.428 | 0.697 | -2.341 | 2.226 | +0.592 | 4.646 | +0.352 | 0.001 | 0.000 | 0.529 | -1.479 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.252 | — | 1.483 | — | 1.006 | — | 1.634 | — |
| Ascend | 2.834 | +1.583 | 1.960 | +0.477 | 2.193 | +1.187 | 0.664 | -0.970 |
| PTO | 2.783 | +1.531 | 1.935 | +0.452 | 2.355 | +1.349 | 0.635 | -0.999 |

### Group 17 · Linear

- Linear · 模块 `mlp.up_proj` · FX 节点 `linear_5` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 7.451 | — | — |
| Ascend | `tl_mm_1ce5ad41_kernel` | 1 | 6.409 | -1.042 | 1.16× |
| PTO | `tl_mm_781bfb8b_kernel` | 1 | 5.924 | -1.527 | 1.26× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.430 | — | 2.957 | — | 1.638 | — | 3.869 | — | 0.001 | — | 1.996 | — |
| Ascend | 2.983 | +0.553 | 0.799 | -2.158 | 2.499 | +0.861 | 4.254 | +0.385 | 0.001 | 0.000 | 0.683 | -1.313 |
| PTO | 2.847 | +0.417 | 0.664 | -2.293 | 2.346 | +0.708 | 3.993 | +0.125 | 0.001 | 0.000 | 0.613 | -1.383 |

### Group 18 · Linear

- Linear · 模块 `mlp.down_proj` · FX 节点 `linear_6` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 9.707 | — | — |
| Ascend | `tl_mm_d0f45704_kernel` | 1 | 11.733 | +2.025 | 0.83× |
| PTO | `tl_mm_58806232_kernel` | 1 | 11.125 | +1.418 | 0.87× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 3.276 | — | 2.640 | — | 2.606 | — | 7.109 | — | 0.001 | — | 2.773 | — |
| Ascend | 3.899 | +0.623 | 0.515 | -2.125 | 4.015 | +1.409 | 10.142 | +3.033 | 0.001 | 0.000 | 0.954 | -1.819 |
| PTO | 3.758 | +0.482 | 0.388 | -2.252 | 3.894 | +1.288 | 9.637 | +2.527 | 0.001 | 0.000 | 0.781 | -1.992 |
