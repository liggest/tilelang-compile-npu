# 算子组与流水线分析

[常规性能报告](report.md) · [算子分析表格](op_table.md)

FP32 测例于 2026-12-25 在 7 号卡采集，使用 `644e8cb` 加短 M 块搬运和 UB 预算修复。Qwen3 BF16 同日在 7 号卡采集，另含 BF16 投影分块和 K 流水修复。分组仅列通过校验的后端，Triton-Ascend 的精度问题见主报告。

主报告和诊断各采集 20 次 forward，kernel 名称、核类型和 Block 数逐条一致。分组耗时和流水线数据来自诊断采集。诊断时跟踪 FX 节点替换和原生注意力调用，按同一组原始算子比较各后端。

Qwen3 的 Q、K 分别成组，每组包含按 head 的 RMSNorm 和 RoPE。两种精度下，TileLang Ascend 和 PTO 在每组都只执行一个 kernel。

耗时单位为 µs。加速比 = 同轮采集的 Eager 耗时 / 后端耗时，Δ = 后端 − Eager。流水线可并行，耗时不能直接相加。— 表示不适用或基准项，N/A 表示无可比较的基准或缺少数据。

## transformer/clip-vit-b32

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 常规任务数 | 常规耗时 (µs) | 常规加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 18 | 104.434 | 1.00× | 18 | 110.394 | 1.00× | 一致 |
| Triton | 15 | 90.997 | 1.15× | 15 | 95.401 | 1.16× | 一致 |
| Ascend | 9 | 69.232 | 1.51× | 9 | 72.403 | 1.52× | 一致 |
| PTO | 9 | 71.052 | 1.47× | 9 | 74.406 | 1.48× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 360/360 | 100.0% | ok |
| Triton | 300/300 | 100.0% | ok |
| Ascend | 180/180 | 100.0% | ok |
| PTO | 180/180 | 100.0% | ok |

### Group 01 · layer_norm

- layer_norm · 模块 `norm1` · FX 节点 `x` · `clip.py:28`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 1 | 5.391 | — | — |
| Triton | `triton_per_fused_native_layer_norm_0` | 1 | 2.612 | -2.780 | 2.06× |
| Ascend | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_51b31d04_kernel` | 1 | 2.861 | -2.530 | 1.88× |
| PTO | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_f793dcf6_kernel` | 1 | 2.797 | -2.594 | 1.93× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.432 | — | 0.968 | — | 1.900 | — | 2.651 | — |
| Triton | 0.472 | +0.040 | 0.274 | -0.694 | 0.313 | -1.587 | 0.805 | -1.846 |
| Ascend | 0.793 | +0.361 | 0.505 | -0.463 | 0.414 | -1.486 | 0.761 | -1.889 |
| PTO | 0.708 | +0.276 | 0.502 | -0.466 | 0.421 | -1.478 | 0.788 | -1.863 |

### Group 02 · Linear

- Linear · 模块 `query` · FX 节点 `linear` · `clip.py:30`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.084 | — | — |
| Triton | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.112 | +0.028 | 1.00× |
| Ascend | `tl_addmm_2b353518_kernel` | 1 | 6.423 | -0.661 | 1.10× |
| PTO | `tl_addmm_ea7eb78a_kernel` | 1 | 6.464 | -0.620 | 1.10× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.077 | — | 5.206 | — | 0.851 | — | 2.543 | — | 0.001 | — | 1.640 | — |
| Triton | 4.093 | +0.016 | 5.202 | -0.004 | 0.854 | +0.004 | 2.502 | -0.041 | 0.001 | 0.000 | 1.681 | +0.040 |
| Ascend | 4.270 | +0.193 | 0.053 | -5.154 | 1.331 | +0.480 | 4.144 | +1.601 | 0.001 | 0.000 | 0.959 | -0.682 |
| PTO | 4.304 | +0.227 | 0.054 | -5.153 | 1.320 | +0.469 | 4.124 | +1.580 | 0.001 | 0.000 | 1.004 | -0.636 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | — | — | — | — | — | — | — | — |
| Triton | — | — | — | — | — | — | — | — |
| Ascend | 0.055 | N/A | 0.103 | N/A | 0.167 | N/A | 0.778 | N/A |
| PTO | 0.041 | N/A | 0.102 | N/A | 0.166 | N/A | 0.854 | N/A |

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
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.945 | — | — |
| Triton | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.965 | +0.020 | 1.00× |
| Ascend | `tl_addmm_2b353518_kernel` | 1 | 6.732 | -0.213 | 1.03× |
| PTO | `tl_addmm_ea7eb78a_kernel` | 1 | 6.638 | -0.307 | 1.05× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.103 | — | 5.031 | — | 0.856 | — | 2.143 | — | 0.001 | — | 1.667 | — |
| Triton | 4.115 | +0.012 | 5.040 | +0.009 | 0.858 | +0.002 | 2.122 | -0.021 | 0.001 | 0.000 | 1.694 | +0.026 |
| Ascend | 4.513 | +0.410 | 0.056 | -4.975 | 1.224 | +0.368 | 3.131 | +0.987 | 0.001 | 0.000 | 1.252 | -0.415 |
| PTO | 4.525 | +0.422 | 0.057 | -4.974 | 1.220 | +0.365 | 3.093 | +0.950 | 0.001 | 0.000 | 1.171 | -0.497 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | — | — | — | — | — | — | — | — |
| Triton | — | — | — | — | — | — | — | — |
| Ascend | 0.055 | N/A | 0.102 | N/A | 0.223 | N/A | 0.908 | N/A |
| PTO | 0.041 | N/A | 0.102 | N/A | 0.223 | N/A | 0.948 | N/A |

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
| Triton | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.999 | +0.086 | 0.99× |
| Ascend | `tl_addmm_2b353518_kernel` | 1 | 6.664 | -0.249 | 1.04× |
| PTO | `tl_addmm_ea7eb78a_kernel` | 1 | 6.628 | -0.285 | 1.04× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.099 | — | 5.043 | — | 0.855 | — | 2.160 | — | 0.001 | — | 1.633 | — |
| Triton | 4.119 | +0.020 | 5.063 | +0.020 | 0.859 | +0.004 | 2.151 | -0.009 | 0.001 | 0.000 | 1.706 | +0.073 |
| Ascend | 4.496 | +0.397 | 0.056 | -4.987 | 1.212 | +0.357 | 3.111 | +0.951 | 0.001 | 0.000 | 1.215 | -0.417 |
| PTO | 4.499 | +0.400 | 0.056 | -4.987 | 1.216 | +0.361 | 3.087 | +0.927 | 0.001 | 0.000 | 1.184 | -0.449 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | — | — | — | — | — | — | — | — |
| Triton | — | — | — | — | — | — | — | — |
| Ascend | 0.055 | N/A | 0.097 | N/A | 0.224 | N/A | 0.901 | N/A |
| PTO | 0.041 | N/A | 0.095 | N/A | 0.223 | N/A | 0.985 | N/A |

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
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 5 | 22.071 | — | — |
| Triton | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`triton_poi_fused_clone_transpose_1` | 5 | 19.821 | -2.250 | 1.11× |
| Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 1 | 6.201 | -15.870 | 3.56× |
| PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 1 | 6.258 | -15.813 | 3.53× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.375 | — | 0.146 | — | 0.211 | — | 0.567 | — | 0.001 | — | 3.344 | — |
| Triton | 1.404 | +0.030 | 0.149 | +0.003 | 0.216 | +0.005 | 0.580 | +0.013 | 0.001 | 0.000 | 3.318 | -0.025 |
| Ascend | 1.355 | -0.020 | 0.143 | -0.002 | 0.208 | -0.003 | 0.477 | -0.090 | 0.001 | 0.000 | 3.322 | -0.022 |
| PTO | 1.358 | -0.016 | 0.144 | -0.002 | 0.209 | -0.003 | 0.477 | -0.090 | 0.001 | 0.000 | 3.383 | +0.040 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 3.330 | — | 4.109 | — | 0.527 | — | 10.788 | — |
| Triton | 2.440 | -0.889 | 3.713 | -0.396 | 0.730 | +0.203 | 9.515 | -1.273 |
| Ascend | 0.272 | -3.058 | 0.247 | -3.862 | 0.504 | -0.023 | 3.471 | -7.317 |
| PTO | 0.272 | -3.058 | 0.269 | -3.840 | 0.507 | -0.020 | 3.517 | -7.271 |

### Group 12 · Linear + add + layer_norm + Linear + add

- Linear · 模块 `output` · FX 节点 `linear_3` · `clip.py:34`
- add · FX 节点 `residual` · `clip.py:34` · `residual = tokens + self.output(context.transpose(1, 2).reshape(tokens.shape))`
- layer_norm · 模块 `norm2` · FX 节点 `layer_norm_1` · `clip.py:35`
- Linear · 模块 `fc2` · FX 节点 `linear_5` · `clip.py:36`
- add · FX 节点 `add_1` · `clip.py:36` · `return residual + self.fc2(quick_gelu(hidden))`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` × 2<br>`aclnnAdd_AddAiCore_Add` × 2<br>`aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5 | 35.997 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` × 2<br>`triton_per_fused_addmm_native_layer_norm_2`<br>`triton_poi_fused_addmm_4` | 4 | 31.097 | -4.900 | 1.16× |
| Ascend | `tl_mm_479823d7_kernel`<br>`tl_add_add_sum_div_add_add_sub_square_sum_a_98a2b272_kernel`<br>`tl_mm_add_add_add_add_db5af180_kernel` | 3 | 26.612 | -9.385 | 1.35× |
| PTO | `tl_mm_db013bbf_kernel`<br>`tl_add_add_sum_div_add_add_sub_square_sum_a_8917ced8_kernel`<br>`tl_mm_add_add_add_add_a4b28b92_kernel` | 3 | 26.516 | -9.481 | 1.36× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 19.464 | — | 21.601 | — | 4.121 | — | 14.599 | — | 0.002 | — | 4.587 | — |
| Triton | 19.498 | +0.034 | 21.553 | -0.048 | 4.122 | +0.001 | 13.817 | -0.782 | 0.002 | 0.000 | 4.501 | -0.085 |
| Ascend | 19.852 | +0.389 | 0.206 | -21.395 | 5.491 | +1.370 | 17.951 | +3.352 | 0.002 | 0.000 | 2.062 | -2.524 |
| PTO | 19.900 | +0.436 | 0.207 | -21.394 | 5.458 | +1.337 | 17.339 | +2.740 | 0.002 | 0.000 | 2.123 | -2.463 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.758 | — | 2.529 | — | 3.032 | — | 4.449 | — |
| Triton | 0.708 | -0.050 | 1.227 | -1.301 | 0.577 | -2.456 | 2.039 | -2.410 |
| Ascend | 0.851 | +0.094 | 0.823 | -1.705 | 0.655 | -2.377 | 1.553 | -2.896 |
| PTO | 0.806 | +0.049 | 0.820 | -1.709 | 0.676 | -2.356 | 1.807 | -2.642 |

### Group 13 · Linear + mul + Sigmoid + mul

- Linear · 模块 `fc1` · FX 节点 `hidden` · `clip.py:35`
- mul · FX 节点 `mul` · `pointwise.py:23` · `return x * torch.sigmoid(1.702 * x)`
- Sigmoid · FX 节点 `sigmoid` · `pointwise.py:23` · `return x * torch.sigmoid(1.702 * x)`
- mul · FX 节点 `mul_1` · `pointwise.py:23` · `return x * torch.sigmoid(1.702 * x)`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnMuls_MulAiCore_Mul`<br>`aclnnSigmoid_SigmoidAiCore_Sigmoid`<br>`aclnnMul_MulAiCore_Mul` | 4 | 25.993 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_mul_sigmoid_view_3` | 2 | 20.795 | -5.198 | 1.25× |
| Ascend | `tl_mm_add_add_mul_sigmoid_mul_22c04ba6_kernel` | 1 | 16.910 | -9.083 | 1.54× |
| PTO | `tl_mm_add_add_mul_sigmoid_mul_6298dbe3_kernel` | 1 | 19.106 | -6.888 | 1.36× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 13.504 | — | 11.497 | — | 1.602 | — | 3.687 | — | 0.001 | — | 2.292 | — |
| Triton | 13.542 | +0.038 | 11.599 | +0.102 | 1.596 | -0.006 | 3.691 | +0.004 | 0.001 | 0.000 | 2.260 | -0.032 |
| Ascend | 14.009 | +0.505 | 0.103 | -11.394 | 1.743 | +0.141 | 6.954 | +3.267 | 0.001 | 0.000 | 0.923 | -1.369 |
| PTO | 14.109 | +0.605 | 0.104 | -11.392 | 1.757 | +0.154 | 6.291 | +2.604 | 0.001 | 0.000 | 1.025 | -1.267 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.932 | — | 2.457 | — | 1.204 | — | 3.397 | — |
| Triton | 0.354 | -0.577 | 0.667 | -1.790 | 0.275 | -0.928 | 1.062 | -2.336 |
| Ascend | 0.811 | -0.120 | 0.129 | -2.328 | 0.331 | -0.872 | 0.978 | -2.419 |
| PTO | 2.745 | +1.814 | 0.123 | -2.334 | 0.321 | -0.883 | 1.167 | -2.230 |

## transformer/qwen3-0_6b-prefill

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 常规任务数 | 常规耗时 (µs) | 常规加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 43 | 329.380 | 1.00× | 43 | 343.688 | 1.00× | 一致 |
| Triton | 21 | 268.035 | 1.23× | 21 | 276.391 | 1.24× | 一致 |
| Ascend | 13 | 234.710 | 1.40× | 13 | 240.549 | 1.43× | 一致 |
| PTO | 13 | 236.810 | 1.39× | 13 | 246.065 | 1.40× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 860/860 | 100.0% | ok |
| Triton | 420/420 | 100.0% | ok |
| Ascend | 260/260 | 100.0% | ok |
| PTO | 260/260 | 100.0% | ok |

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
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 6 | 17.298 | — | — |
| Triton | `triton_per_fused_add_mean_mul_pow_rsqrt_0` | 1 | 2.632 | -14.666 | 6.57× |
| Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_a9e829fa_kernel` | 1 | 3.937 | -13.361 | 4.39× |
| PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_aee30219_kernel` | 1 | 5.036 | -12.261 | 3.43× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.236 | — | 4.194 | — | 1.356 | — | 6.896 | — |
| Triton | 0.350 | -0.886 | 0.365 | -3.829 | 0.297 | -1.058 | 0.795 | -6.101 |
| Ascend | 0.907 | -0.329 | 0.668 | -3.525 | 1.050 | -0.306 | 0.571 | -6.325 |
| PTO | 1.465 | +0.229 | 0.638 | -3.555 | 0.914 | -0.442 | 0.573 | -6.323 |

### Group 03 · to

- to · 模块 `input_layernorm` · FX 节点 `to` · `qwen3.py:44`

无设备任务。

### Group 04 · Linear

- Linear · 模块 `self_attn.q_proj` · FX 节点 `linear` · `qwen3.py:59`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 29.129 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 1 | 29.238 | +0.108 | 1.00× |
| Ascend | `tl_mm_977d9a89_kernel` | 1 | 28.395 | -0.734 | 1.03× |
| PTO | `tl_mm_03450305_kernel` | 1 | 28.346 | -0.783 | 1.03× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 25.476 | — | 16.496 | — | 2.346 | — | 8.133 | — | 0.001 | — | 2.345 | — |
| Triton | 25.554 | +0.078 | 16.607 | +0.111 | 2.353 | +0.007 | 7.975 | -0.159 | 0.001 | 0.000 | 2.326 | -0.019 |
| Ascend | 25.487 | +0.012 | 1.048 | -15.448 | 3.640 | +1.294 | 16.360 | +8.227 | 0.001 | 0.000 | 0.944 | -1.401 |
| PTO | 25.454 | -0.022 | 1.042 | -15.454 | 3.636 | +1.290 | 16.615 | +8.482 | 0.001 | 0.000 | 1.249 | -1.096 |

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
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 7 | 24.250 | — | — |
| Triton | `triton_per_fused_add_mean_mul_npu_rotary_mul_p_1`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 7.660 | -16.590 | 3.17× |
| Ascend | `tl_rmsnorm_rope_5057d266_kernel` | 1 | 4.374 | -19.877 | 5.54× |
| PTO | `tl_rmsnorm_rope_385972e0_kernel` | 1 | 4.946 | -19.304 | 4.90× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.133 | — | 6.739 | — | 2.583 | — | 9.284 | — |
| Triton | 1.023 | -1.110 | 1.805 | -4.934 | 0.838 | -1.745 | 2.661 | -6.623 |
| Ascend | 1.961 | -0.172 | 0.654 | -6.085 | 0.469 | -2.113 | 0.508 | -8.776 |
| PTO | 2.077 | -0.056 | 0.658 | -6.080 | 0.455 | -2.127 | 0.601 | -8.684 |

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
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 16.725 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 1 | 16.611 | -0.114 | 1.01× |
| Ascend | `tl_mm_77b52018_kernel` | 1 | 14.972 | -1.753 | 1.12× |
| PTO | `tl_mm_f9a2fe57_kernel` | 1 | 15.088 | -1.637 | 1.11× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 13.134 | — | 8.467 | — | 1.750 | — | 5.154 | — | 0.001 | — | 2.147 | — |
| Triton | 13.121 | -0.014 | 8.462 | -0.005 | 1.748 | -0.002 | 4.814 | -0.340 | 0.001 | 0.000 | 2.185 | +0.037 |
| Ascend | 13.067 | -0.067 | 0.555 | -7.912 | 1.877 | +0.128 | 6.281 | +1.127 | 0.001 | 0.000 | 0.580 | -1.567 |
| PTO | 13.102 | -0.033 | 0.557 | -7.910 | 1.888 | +0.139 | 5.480 | +0.327 | 0.001 | 0.000 | 0.726 | -1.422 |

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
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 7 | 20.466 | — | — |
| Triton | `triton_per_fused_add_mean_mul_npu_rotary_mul_p_2`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 6.679 | -13.787 | 3.06× |
| Ascend | `tl_rmsnorm_rope_09054631_kernel` | 1 | 3.526 | -16.940 | 5.80× |
| PTO | `tl_rmsnorm_rope_98c6a5f0_kernel` | 1 | 4.095 | -16.371 | 5.00× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.619 | — | 6.864 | — | 2.279 | — | 8.741 | — |
| Triton | 0.615 | -1.004 | 1.511 | -5.353 | 0.718 | -1.561 | 2.928 | -5.813 |
| Ascend | 1.276 | -0.342 | 0.323 | -6.541 | 0.450 | -1.829 | 0.550 | -8.191 |
| PTO | 1.375 | -0.244 | 0.334 | -6.530 | 0.442 | -1.837 | 0.681 | -8.060 |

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
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 16.865 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 1 | 16.740 | -0.125 | 1.01× |
| Ascend | `tl_mm_77b52018_kernel` | 1 | 15.314 | -1.551 | 1.10× |
| PTO | `tl_mm_f9a2fe57_kernel` | 1 | 14.980 | -1.885 | 1.13× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 13.192 | — | 8.497 | — | 1.757 | — | 5.155 | — | 0.001 | — | 2.212 | — |
| Triton | 13.172 | -0.019 | 8.574 | +0.077 | 1.755 | -0.003 | 4.872 | -0.282 | 0.001 | 0.000 | 2.195 | -0.017 |
| Ascend | 13.299 | +0.108 | 0.601 | -7.896 | 1.917 | +0.160 | 6.574 | +1.419 | 0.001 | 0.000 | 0.749 | -1.464 |
| PTO | 13.119 | -0.073 | 0.474 | -8.022 | 1.882 | +0.125 | 7.255 | +2.100 | 0.001 | 0.000 | 0.682 | -1.531 |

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
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 6 | 39.147 | — | — |
| Triton | `triton_poi_fused_logical_not_npu_fusion_attent_3`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`triton_poi_fused_clone_transpose_4` | 6 | 36.941 | -2.207 | 1.06× |
| Ascend | `tl_logical_not_07b7d0af_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 20.794 | -18.353 | 1.88× |
| PTO | `tl_logical_not_160190b7_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 21.108 | -18.040 | 1.85× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 10.789 | — | 0.403 | — | 0.805 | — | 1.544 | — | 0.001 | — | 3.470 | — |
| Triton | 10.975 | +0.186 | 0.409 | +0.007 | 0.819 | +0.013 | 1.589 | +0.044 | 0.001 | 0.000 | 3.629 | +0.159 |
| Ascend | 10.898 | +0.109 | 0.407 | +0.004 | 0.798 | -0.007 | 1.994 | +0.450 | 0.001 | 0.000 | 3.646 | +0.177 |
| PTO | 10.779 | -0.010 | 0.402 | -0.001 | 0.789 | -0.016 | 2.019 | +0.475 | 0.001 | 0.000 | 3.316 | -0.153 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 7.317 | — | 4.188 | — | 1.039 | — | 12.430 | — |
| Triton | 5.567 | -1.751 | 4.170 | -0.018 | 2.084 | +1.045 | 11.939 | -0.491 |
| Ascend | 0.989 | -6.328 | 0.914 | -3.274 | 1.288 | +0.249 | 5.631 | -6.799 |
| PTO | 1.043 | -6.274 | 0.942 | -3.247 | 1.306 | +0.267 | 5.497 | -6.933 |

### Group 14 · Linear

- Linear · 模块 `self_attn.o_proj` · FX 节点 `linear_3` · `qwen3.py:69`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 29.146 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 1 | 29.237 | +0.091 | 1.00× |
| Ascend | `tl_mm_20367e4f_kernel` | 1 | 27.558 | -1.588 | 1.06× |
| PTO | `tl_mm_515a7b0c_kernel` | 1 | 27.530 | -1.616 | 1.06× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 25.433 | — | 16.651 | — | 3.408 | — | 10.049 | — | 0.001 | — | 3.022 | — |
| Triton | 25.486 | +0.052 | 16.687 | +0.036 | 3.415 | +0.007 | 9.942 | -0.107 | 0.001 | 0.000 | 3.066 | +0.045 |
| Ascend | 25.524 | +0.090 | 0.543 | -16.108 | 3.558 | +0.150 | 13.830 | +3.781 | 0.001 | 0.000 | 0.947 | -2.075 |
| PTO | 25.556 | +0.123 | 0.540 | -16.112 | 3.556 | +0.148 | 13.875 | +3.826 | 0.001 | 0.000 | 0.827 | -2.195 |

### Group 15 · add + square + mean + add + rsqrt + mul + mul + Linear + add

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
| Eager | `aclnnAdd_AddAiCore_Add` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnMatmul_MatMulV3Common_MatMulV3` | 9 | 64.434 | — | — |
| Triton | `triton_per_fused_add_mean_mul_pow_rsqrt_5`<br>`aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_7` | 3 | 47.773 | -16.661 | 1.35× |
| Ascend | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_66060d4c_kernel`<br>`tl_mm_add_add_b0ab0422_kernel` | 2 | 44.018 | -20.416 | 1.46× |
| PTO | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_0a66146d_kernel`<br>`tl_mm_add_add_0cdfcd33_kernel` | 2 | 45.675 | -18.758 | 1.41× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 37.846 | — | 24.632 | — | 5.080 | — | 14.296 | — | 0.001 | — | 3.959 | — |
| Triton | 37.849 | +0.003 | 24.728 | +0.096 | 5.080 | 0.000 | 14.103 | -0.193 | 0.001 | 0.000 | 3.890 | -0.069 |
| Ascend | 38.302 | +0.456 | 0.092 | -24.540 | 5.277 | +0.197 | 21.324 | +7.027 | 0.001 | 0.000 | 1.132 | -2.827 |
| PTO | 38.441 | +0.594 | 0.093 | -24.539 | 5.291 | +0.211 | 20.547 | +6.251 | 0.001 | 0.000 | 1.024 | -2.935 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.555 | — | 6.045 | — | 2.911 | — | 8.664 | — |
| Triton | 0.609 | -0.946 | 1.734 | -4.311 | 0.931 | -1.980 | 2.111 | -6.553 |
| Ascend | 0.951 | -0.604 | 1.252 | -4.792 | 1.474 | -1.437 | 9.987 | +1.323 |
| PTO | 1.886 | +0.332 | 1.247 | -4.797 | 1.357 | -1.554 | 10.501 | +1.837 |

### Group 16 · float

- float · 模块 `post_attention_layernorm` · FX 节点 `wide_3` · `qwen3.py:42`

无设备任务。

### Group 17 · to

- to · 模块 `post_attention_layernorm` · FX 节点 `to_3` · `qwen3.py:44`

无设备任务。

### Group 18 · Linear + silu + Linear + mul

- Linear · 模块 `mlp.gate_proj` · FX 节点 `linear_4` · `qwen3.py:80`
- silu · 模块 `mlp` · FX 节点 `silu` · `qwen3.py:80`
- Linear · 模块 `mlp.up_proj` · FX 节点 `linear_5` · `qwen3.py:80`
- mul · 模块 `mlp` · FX 节点 `mul_8` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` × 2<br>`aclnnSilu_SiluAiCore_Swish`<br>`aclnnMul_MulAiCore_Mul` | 4 | 86.228 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` × 2<br>`triton_poi_fused_matmul_silu_6` | 3 | 82.881 | -3.347 | 1.04× |
| Ascend | `tl_mm_18f4130e_kernel`<br>`tl_mm_neg_exp_add_div_mul_c4f1ecd5_kernel` | 2 | 77.662 | -8.566 | 1.11× |
| PTO | `tl_mm_4dd1757b_kernel`<br>`tl_mm_neg_exp_add_div_mul_e9c6aa67_kernel` | 2 | 79.260 | -6.968 | 1.09× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 70.964 | — | 45.528 | — | 5.319 | — | 16.947 | — | 0.002 | — | 4.659 | — |
| Triton | 70.958 | -0.006 | 45.847 | +0.319 | 5.319 | -0.001 | 17.165 | +0.218 | 0.002 | 0.000 | 4.694 | +0.035 |
| Ascend | 71.903 | +0.939 | 1.220 | -44.308 | 8.481 | +3.162 | 35.181 | +18.235 | 0.002 | 0.000 | 1.990 | -2.669 |
| PTO | 71.351 | +0.387 | 1.056 | -44.473 | 8.420 | +3.100 | 31.662 | +14.715 | 0.002 | 0.000 | 1.853 | -2.806 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.835 | — | 2.445 | — | 1.246 | — | 1.516 | — |
| Triton | 0.570 | -0.265 | 1.274 | -1.171 | 0.496 | -0.750 | 0.852 | -0.664 |
| Ascend | 1.701 | +0.865 | 0.477 | -1.968 | 0.673 | -0.573 | 10.029 | +8.513 |
| PTO | 1.727 | +0.891 | 0.409 | -2.036 | 0.486 | -0.760 | 24.242 | +22.726 |

## transformer/qwen3-0_6b-prefill-bf16

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 常规任务数 | 常规耗时 (µs) | 常规加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 51 | 180.997 | 1.00× | 51 | 193.897 | 1.00× | 一致 |
| Ascend | 13 | 69.731 | 2.60× | 13 | 74.397 | 2.61× | 一致 |
| PTO | 13 | 73.737 | 2.45× | 13 | 77.498 | 2.50× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 1020/1020 | 100.0% | ok |
| Ascend | 260/260 | 100.0% | ok |
| PTO | 260/260 | 100.0% | ok |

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
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 8 | 23.755 | — | — |
| Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_d77ae12d_kernel` | 1 | 4.013 | -19.742 | 5.92× |
| PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_0a3fed5c_kernel` | 1 | 4.675 | -19.081 | 5.08× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.037 | — | 4.368 | — | 1.934 | — | 8.621 | — |
| Ascend | 1.230 | -0.807 | 0.806 | -3.562 | 0.979 | -0.955 | 0.917 | -7.704 |
| PTO | 1.519 | -0.518 | 0.690 | -3.679 | 0.980 | -0.954 | 1.017 | -7.604 |

### Group 02 · Linear

- Linear · 模块 `self_attn.q_proj` · FX 节点 `linear` · `qwen3.py:59`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 6.687 | — | — |
| Ascend | `tl_mm_199fd140_kernel` | 1 | 6.618 | -0.069 | 1.01× |
| PTO | `tl_mm_b4b3caac_kernel` | 1 | 6.072 | -0.615 | 1.10× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.977 | — | 4.539 | — | 1.225 | — | 3.932 | — | 0.001 | — | 1.884 | — |
| Ascend | 2.346 | +0.368 | 0.823 | -3.716 | 1.992 | +0.768 | 4.481 | +0.549 | 0.001 | 0.000 | 0.611 | -1.273 |
| PTO | 2.198 | +0.221 | 0.589 | -3.950 | 1.840 | +0.615 | 4.381 | +0.449 | 0.001 | 0.000 | 0.585 | -1.298 |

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
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 9 | 28.215 | — | — |
| Ascend | `tl_rmsnorm_rope_c3bb3299_kernel` | 1 | 4.809 | -23.406 | 5.87× |
| PTO | `tl_rmsnorm_rope_e26325f7_kernel` | 1 | 4.802 | -23.413 | 5.88× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.881 | — | 6.321 | — | 2.595 | — | 10.665 | — |
| Ascend | 2.566 | -0.316 | 0.541 | -5.779 | 0.414 | -2.180 | 0.530 | -10.134 |
| PTO | 2.597 | -0.284 | 0.461 | -5.860 | 0.420 | -2.175 | 0.520 | -10.144 |

### Group 05 · Linear

- Linear · 模块 `self_attn.k_proj` · FX 节点 `linear_1` · `qwen3.py:60`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 5.518 | — | — |
| Ascend | `tl_mm_d2ff12cf_kernel` | 1 | 4.191 | -1.327 | 1.32× |
| PTO | `tl_mm_5f801acc_kernel` | 1 | 4.289 | -1.229 | 1.29× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.151 | — | 3.436 | — | 0.917 | — | 2.815 | — | 0.001 | — | 1.840 | — |
| Ascend | 1.376 | +0.225 | 0.400 | -3.036 | 1.545 | +0.628 | 2.720 | -0.094 | 0.001 | 0.000 | 0.531 | -1.309 |
| PTO | 1.418 | +0.267 | 0.415 | -3.021 | 1.583 | +0.666 | 2.741 | -0.074 | 0.001 | 0.000 | 0.553 | -1.287 |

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
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 9 | 26.209 | — | — |
| Ascend | `tl_rmsnorm_rope_abcb6d81_kernel` | 1 | 3.860 | -22.349 | 6.79× |
| PTO | `tl_rmsnorm_rope_6d69f75a_kernel` | 1 | 3.837 | -22.372 | 6.83× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.505 | — | 6.233 | — | 2.712 | — | 10.734 | — |
| Ascend | 1.607 | -0.898 | 0.283 | -5.951 | 0.440 | -2.273 | 0.526 | -10.208 |
| PTO | 1.612 | -0.893 | 0.232 | -6.002 | 0.434 | -2.278 | 0.559 | -10.175 |

### Group 08 · Linear

- Linear · 模块 `self_attn.v_proj` · FX 节点 `linear_2` · `qwen3.py:61`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 5.483 | — | — |
| Ascend | `tl_mm_d2ff12cf_kernel` | 1 | 4.187 | -1.297 | 1.31× |
| PTO | `tl_mm_5f801acc_kernel` | 1 | 4.129 | -1.355 | 1.33× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.146 | — | 3.449 | — | 0.913 | — | 2.830 | — | 0.001 | — | 1.794 | — |
| Ascend | 1.414 | +0.268 | 0.290 | -3.159 | 1.588 | +0.675 | 2.838 | +0.008 | 0.001 | 0.000 | 0.624 | -1.170 |
| PTO | 1.394 | +0.248 | 0.290 | -3.159 | 1.557 | +0.644 | 2.798 | -0.032 | 0.001 | 0.000 | 0.640 | -1.154 |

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
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 6 | 30.144 | — | — |
| Ascend | `tl_logical_not_07b7d0af_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 11.748 | -18.397 | 2.57× |
| PTO | `tl_logical_not_160190b7_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 11.927 | -18.217 | 2.53× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.009 | — | 0.546 | — | 0.479 | — | 1.036 | — | 0.002 | — | 4.751 | — |
| Ascend | 0.998 | -0.012 | 0.533 | -0.013 | 0.473 | -0.006 | 1.451 | +0.415 | 0.002 | 0.000 | 4.532 | -0.218 |
| PTO | 1.030 | +0.021 | 0.551 | +0.004 | 0.489 | +0.010 | 1.482 | +0.447 | 0.002 | 0.000 | 4.849 | +0.099 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 8.214 | — | 4.348 | — | 0.750 | — | 12.806 | — |
| Ascend | 1.446 | -6.768 | 1.020 | -3.328 | 1.159 | +0.408 | 5.652 | -7.154 |
| PTO | 1.547 | -6.667 | 0.753 | -3.595 | 1.177 | +0.427 | 5.694 | -7.112 |

### Group 14 · Linear

- Linear · 模块 `self_attn.o_proj` · FX 节点 `linear_3` · `qwen3.py:69`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 7.511 | — | — |
| Ascend | `tl_mm_55f482e6_kernel` | 1 | 6.081 | -1.429 | 1.24× |
| PTO | `tl_mm_4067444b_kernel` | 1 | 6.186 | -1.325 | 1.21× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.236 | — | 2.635 | — | 1.779 | — | 4.944 | — | 0.001 | — | 2.288 | — |
| Ascend | 2.672 | +0.437 | 0.389 | -2.246 | 2.950 | +1.171 | 4.531 | -0.414 | 0.001 | 0.000 | 0.858 | -1.431 |
| PTO | 2.676 | +0.441 | 0.384 | -2.251 | 2.982 | +1.203 | 4.677 | -0.267 | 0.001 | 0.000 | 0.898 | -1.391 |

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
| Eager | `aclnnAdd_AddAiCore_Add` × 2<br>`aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnMatmul_MatMulV3Common_MatMulV3` | 11 | 38.751 | — | — |
| Ascend | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_b11b56cf_kernel`<br>`tl_mm_cast_cast_cast_cast_add_cast_cast_cas_6e192ca6_kernel` | 2 | 13.088 | -25.663 | 2.96× |
| PTO | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_bd116b2d_kernel`<br>`tl_mm_cast_cast_cast_cast_add_cast_cast_cas_427a7ebc_kernel` | 2 | 15.718 | -23.033 | 2.47× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 3.294 | — | 2.480 | — | 2.621 | — | 6.639 | — | 0.001 | — | 2.818 | — |
| Ascend | 4.082 | +0.788 | 0.105 | -2.375 | 4.479 | +1.858 | 7.068 | +0.429 | 0.001 | 0.000 | 1.340 | -1.478 |
| PTO | 3.985 | +0.691 | 0.107 | -2.374 | 4.449 | +1.828 | 6.458 | -0.181 | 0.001 | 0.000 | 1.304 | -1.514 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.657 | — | 6.189 | — | 3.294 | — | 11.072 | — |
| Ascend | 1.447 | -1.210 | 1.493 | -4.697 | 1.279 | -2.015 | 5.138 | -5.934 |
| PTO | 2.665 | +0.008 | 1.180 | -5.009 | 1.233 | -2.061 | 6.693 | -4.379 |

### Group 16 · Linear + silu + Linear + mul

- Linear · 模块 `mlp.gate_proj` · FX 节点 `linear_4` · `qwen3.py:80`
- silu · 模块 `mlp` · FX 节点 `silu` · `qwen3.py:80`
- Linear · 模块 `mlp.up_proj` · FX 节点 `linear_5` · `qwen3.py:80`
- mul · 模块 `mlp` · FX 节点 `mul_8` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` × 2<br>`aclnnSilu_SiluAiCore_Swish`<br>`aclnnMul_MulAiCore_Mul` | 4 | 21.623 | — | — |
| Ascend | `tl_mm_1ce5ad41_kernel`<br>`tl_mm_cast_cast_neg_exp_add_div_cast_cast_c_2e6c809e_kernel` | 2 | 15.803 | -5.820 | 1.37× |
| PTO | `tl_mm_781bfb8b_kernel`<br>`tl_mm_cast_cast_neg_exp_add_div_cast_cast_c_9065795a_kernel` | 2 | 15.865 | -5.758 | 1.36× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.906 | — | 5.998 | — | 3.303 | — | 8.159 | — | 0.002 | — | 4.104 | — |
| Ascend | 6.340 | +1.434 | 0.930 | -5.069 | 5.726 | +2.423 | 10.812 | +2.654 | 0.003 | +0.001 | 1.369 | -2.735 |
| PTO | 6.373 | +1.468 | 0.938 | -5.060 | 5.815 | +2.512 | 10.829 | +2.670 | 0.003 | +0.001 | 1.357 | -2.746 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.278 | — | 1.523 | — | 0.969 | — | 1.636 | — |
| Ascend | 1.864 | +0.586 | 0.564 | -0.959 | 0.399 | -0.569 | 0.615 | -1.021 |
| PTO | 1.843 | +0.565 | 0.545 | -0.978 | 0.408 | -0.561 | 0.704 | -0.931 |
