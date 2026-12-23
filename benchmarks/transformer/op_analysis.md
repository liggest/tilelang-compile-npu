# 算子组与流水线分析 · Transformer

本次数据于 2026-12-22 在共享的 4 号卡（Ascend950PR_957b）上采集，未开启 ACLGraph。[常规性能报告](report.md) 来自此前的 0 号卡测试。

常规测量和诊断各采集 20 次 forward，kernel 名称、核类型和 Block 数逐条一致。分组耗时和流水线数据来自诊断采集。补采的 FX 节点映射按调用位置和设备任务逐次核对。

Triton-Ascend 在 Qwen3 BF16 上未通过逐元素一致性检查，最大绝对误差为 0.03125。该测例仅列出通过检查的三个后端。

耗时单位为 µs。加速比 = Eager 耗时 / 后端耗时，Δ = 后端 − Eager。各流水线可并行，耗时不能直接相加。— 表示不适用或基准项。

## transformer/clip-vit-b32

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 常规任务数 | 常规耗时 (µs) | 常规加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 18 | 114.798 | 1.00× | 18 | 121.348 | 1.00× | 一致 |
| Triton | 15 | 100.625 | 1.14× | 15 | 105.286 | 1.15× | 一致 |
| Ascend | 11 | 86.192 | 1.33× | 11 | 90.084 | 1.35× | 一致 |
| PTO | 11 | 88.454 | 1.30× | 11 | 89.720 | 1.35× | 一致 |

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
| Eager | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 1 | 5.721 | — | — |
| Triton | `triton_per_fused_native_layer_norm_0` | 1 | 3.005 | -2.716 | 1.90× |
| Ascend | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_51b31d04_kernel` | 1 | 2.974 | -2.747 | 1.92× |
| PTO | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_f793dcf6_kernel` | 1 | 2.894 | -2.827 | 1.98× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.437 | — | 0.972 | — | 1.741 | — |
| Triton | 0.468 | +0.031 | 0.301 | -0.670 | 0.320 | -1.422 |
| Ascend | 0.785 | +0.348 | 0.543 | -0.429 | 0.442 | -1.300 |
| PTO | 0.750 | +0.313 | 0.556 | -0.415 | 0.435 | -1.306 |

### Group 02 · Linear

- Linear · 模块 `query` · FX 节点 `linear` · `clip.py:30`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.424 | — | — |
| Triton | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.472 | +0.047 | 0.99× |
| Ascend | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.484 | +0.059 | 0.99× |
| PTO | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.511 | +0.087 | 0.99× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.074 | — | 5.233 | — | 2.536 | — | 0.001 | — |
| Triton | 4.101 | +0.028 | 5.251 | +0.018 | 2.504 | -0.031 | 0.001 | 0.000 |
| Ascend | 4.063 | -0.011 | 5.287 | +0.054 | 2.723 | +0.187 | 0.001 | 0.000 |
| PTO | 4.062 | -0.011 | 5.269 | +0.036 | 2.704 | +0.168 | 0.001 | 0.000 |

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
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.252 | — | — |
| Triton | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.344 | +0.092 | 0.99× |
| Ascend | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.266 | +0.014 | 1.00× |
| PTO | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.242 | -0.010 | 1.00× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.098 | — | 5.042 | — | 2.094 | — | 0.001 | — |
| Triton | 4.107 | +0.009 | 5.085 | +0.043 | 2.140 | +0.046 | 0.001 | 0.000 |
| Ascend | 4.111 | +0.013 | 5.068 | +0.026 | 2.119 | +0.025 | 0.001 | 0.000 |
| PTO | 4.099 | +0.001 | 5.041 | -0.001 | 2.084 | -0.010 | 0.001 | 0.000 |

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
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.308 | — | — |
| Triton | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.308 | 0.000 | 1.00× |
| Ascend | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.314 | +0.006 | 1.00× |
| PTO | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.227 | -0.081 | 1.01× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.112 | — | 5.065 | — | 2.088 | — | 0.001 | — |
| Triton | 4.107 | -0.004 | 5.077 | +0.011 | 2.121 | +0.032 | 0.001 | 0.000 |
| Ascend | 4.135 | +0.023 | 5.086 | +0.021 | 2.089 | +0.001 | 0.001 | 0.000 |
| PTO | 4.090 | -0.021 | 5.049 | -0.016 | 2.098 | +0.010 | 0.001 | 0.000 |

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
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 5 | 29.852 | — | — |
| Triton | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`triton_poi_fused_clone_transpose_1` | 5 | 26.814 | -3.038 | 1.11× |
| Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 1 | 11.637 | -18.215 | 2.57× |
| PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 1 | 11.459 | -18.393 | 2.61× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.384 | — | 0.147 | — | 0.566 | — | 0.001 | — |
| Triton | 1.380 | -0.004 | 0.146 | -0.001 | 0.566 | 0.000 | 0.001 | 0.000 |
| Ascend | 1.419 | +0.035 | 0.150 | +0.004 | 0.496 | -0.070 | 0.001 | 0.000 |
| PTO | 1.389 | +0.006 | 0.147 | 0.000 | 0.483 | -0.083 | 0.001 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 3.270 | — | 3.931 | — | 0.504 | — |
| Triton | 2.534 | -0.736 | 3.247 | -0.684 | 0.698 | +0.195 |
| Ascend | 0.272 | -2.998 | 0.240 | -3.691 | 0.478 | -0.025 |
| PTO | 0.272 | -2.998 | 0.234 | -3.697 | 0.475 | -0.029 |

### Group 12 · Linear + add + layer_norm + Linear + add

- Linear · 模块 `output` · FX 节点 `linear_3` · `clip.py:34`
- add · FX 节点 `residual` · `clip.py:34` · `residual = tokens + self.output(context.transpose(1, 2).reshape(tokens.shape))`
- layer_norm · 模块 `norm2` · FX 节点 `layer_norm_1` · `clip.py:35`
- Linear · 模块 `fc2` · FX 节点 `linear_5` · `clip.py:36`
- add · FX 节点 `add_1` · `clip.py:36` · `return residual + self.fc2(quick_gelu(hidden))`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` × 2<br>`aclnnAdd_AddAiCore_Add` × 2<br>`aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5 | 37.015 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` × 2<br>`triton_per_fused_addmm_native_layer_norm_2`<br>`triton_poi_fused_addmm_4` | 4 | 32.233 | -4.782 | 1.15× |
| Ascend | `aclnnMm_MatMulV3Common_MatMulV3` × 2<br>`tl_add_add_sum_div_add_add_sub_square_sum_a_98a2b272_kernel`<br>`tl_add_add_add_add_f44e63c6_kernel` | 4 | 31.745 | -5.270 | 1.17× |
| PTO | `aclnnMm_MatMulV3Common_MatMulV3` × 2<br>`tl_add_add_sum_div_add_add_sub_square_sum_a_8917ced8_kernel`<br>`tl_add_add_add_add_0db21bab_kernel` | 4 | 31.639 | -5.375 | 1.17× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 19.453 | — | 21.604 | — | 14.115 | — | 0.002 | — |
| Triton | 19.493 | +0.039 | 21.556 | -0.048 | 13.414 | -0.701 | 0.002 | 0.000 |
| Ascend | 19.526 | +0.073 | 21.550 | -0.054 | 15.288 | +1.172 | 0.002 | 0.000 |
| PTO | 19.484 | +0.031 | 21.516 | -0.088 | 15.199 | +1.084 | 0.002 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.768 | — | 2.500 | — | 2.993 | — |
| Triton | 0.702 | -0.066 | 1.206 | -1.293 | 0.578 | -2.416 |
| Ascend | 0.862 | +0.094 | 1.331 | -1.168 | 0.911 | -2.083 |
| PTO | 0.831 | +0.062 | 1.340 | -1.159 | 0.921 | -2.073 |

### Group 13 · Linear + mul + Sigmoid + mul

- Linear · 模块 `fc1` · FX 节点 `hidden` · `clip.py:35`
- mul · FX 节点 `mul` · `pointwise.py:23` · `return x * torch.sigmoid(1.702 * x)`
- Sigmoid · FX 节点 `sigmoid` · `pointwise.py:23` · `return x * torch.sigmoid(1.702 * x)`
- mul · FX 节点 `mul_1` · `pointwise.py:23` · `return x * torch.sigmoid(1.702 * x)`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnMuls_MulAiCore_Mul`<br>`aclnnSigmoid_SigmoidAiCore_Sigmoid`<br>`aclnnMul_MulAiCore_Mul` | 4 | 26.776 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_addmm_mul_sigmoid_view_3` | 2 | 21.110 | -5.666 | 1.27× |
| Ascend | `aclnnMm_MatMulV3Common_MatMulV3`<br>`tl_add_add_mul_sigmoid_mul_7511f1f5_kernel` | 2 | 21.664 | -5.112 | 1.24× |
| PTO | `aclnnMm_MatMulV3Common_MatMulV3`<br>`tl_add_add_mul_sigmoid_mul_d2b43faa_kernel` | 2 | 21.748 | -5.029 | 1.23× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 13.530 | — | 11.530 | — | 3.758 | — | 0.001 | — |
| Triton | 13.521 | -0.008 | 11.612 | +0.082 | 3.933 | +0.175 | 0.001 | 0.000 |
| Ascend | 13.521 | -0.009 | 11.567 | +0.037 | 4.065 | +0.307 | 0.001 | 0.000 |
| PTO | 13.490 | -0.040 | 11.543 | +0.013 | 4.018 | +0.260 | 0.001 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.911 | — | 2.463 | — | 1.216 | — |
| Triton | 0.458 | -0.453 | 0.442 | -2.022 | 0.245 | -0.971 |
| Ascend | 1.136 | +0.225 | 0.919 | -1.544 | 1.245 | +0.029 |
| PTO | 1.179 | +0.268 | 0.944 | -1.519 | 1.245 | +0.029 |

## transformer/qwen3-0_6b-prefill

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 常规任务数 | 常规耗时 (µs) | 常规加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 43 | 351.916 | 1.00× | 43 | 364.524 | 1.00× | 一致 |
| Triton | 21 | 288.524 | 1.22× | 21 | 298.470 | 1.22× | 一致 |
| Ascend | 17 | 264.136 | 1.33× | 17 | 271.643 | 1.34× | 一致 |
| PTO | 17 | 266.258 | 1.32× | 17 | 270.285 | 1.35× | 一致 |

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
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 6 | 19.352 | — | — |
| Triton | `triton_per_fused_add_mean_mul_pow_rsqrt_0` | 1 | 3.498 | -15.854 | 5.53× |
| Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_a9e829fa_kernel` | 1 | 3.711 | -15.641 | 5.21× |
| PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_aee30219_kernel` | 1 | 4.654 | -14.698 | 4.16× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.220 | — | 4.344 | — | 1.426 | — |
| Triton | 0.420 | -0.800 | 0.586 | -3.758 | 0.337 | -1.088 |
| Ascend | 0.527 | -0.693 | 1.180 | -3.164 | 0.908 | -0.518 |
| PTO | 1.388 | +0.168 | 0.670 | -3.674 | 0.938 | -0.488 |

### Group 03 · to

- to · 模块 `input_layernorm` · FX 节点 `to` · `qwen3.py:44`

无设备任务。

### Group 04 · Linear

- Linear · 模块 `self_attn.q_proj` · FX 节点 `linear` · `qwen3.py:59`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 29.473 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 1 | 29.653 | +0.180 | 0.99× |
| Ascend | `tl_mm_977d9a89_kernel` | 1 | 28.767 | -0.706 | 1.02× |
| PTO | `tl_mm_03450305_kernel` | 1 | 28.824 | -0.648 | 1.02× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 25.482 | — | 16.539 | — | 8.234 | — | 0.001 | — |
| Triton | 25.557 | +0.075 | 16.672 | +0.134 | 8.242 | +0.008 | 0.001 | 0.000 |
| Ascend | 25.590 | +0.108 | 1.236 | -15.303 | 17.356 | +9.122 | 0.001 | 0.000 |
| PTO | 25.635 | +0.153 | 1.245 | -15.294 | 17.269 | +9.036 | 0.001 | 0.000 |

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
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 7 | 25.776 | — | — |
| Triton | `triton_per_fused_add_mean_mul_npu_rotary_mul_p_1`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 9.900 | -15.877 | 2.60× |
| Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_667a503a_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 9.563 | -16.213 | 2.70× |
| PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_531db6e8_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 9.078 | -16.698 | 2.84× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.993 | — | 6.787 | — | 2.555 | — |
| Triton | 1.028 | -0.965 | 1.750 | -5.037 | 0.719 | -1.836 |
| Ascend | 1.523 | -0.469 | 2.113 | -4.674 | 0.915 | -1.640 |
| PTO | 1.361 | -0.631 | 2.020 | -4.767 | 0.880 | -1.675 |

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
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 16.952 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 1 | 16.940 | -0.012 | 1.00× |
| Ascend | `tl_mm_77b52018_kernel` | 1 | 15.720 | -1.232 | 1.08× |
| PTO | `tl_mm_f9a2fe57_kernel` | 1 | 15.626 | -1.326 | 1.08× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 13.081 | — | 8.442 | — | 5.205 | — | 0.001 | — |
| Triton | 13.016 | -0.064 | 8.527 | +0.085 | 5.269 | +0.065 | 0.001 | 0.000 |
| Ascend | 13.369 | +0.288 | 0.804 | -7.639 | 9.256 | +4.051 | 0.001 | 0.000 |
| PTO | 13.348 | +0.267 | 0.744 | -7.698 | 9.136 | +3.931 | 0.001 | 0.000 |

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
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 7 | 22.582 | — | — |
| Triton | `triton_per_fused_add_mean_mul_npu_rotary_mul_p_2`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 8.583 | -13.999 | 2.63× |
| Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_122407d0_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 8.704 | -13.879 | 2.59× |
| PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_a78e1db8_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 7.445 | -15.138 | 3.03× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.575 | — | 6.824 | — | 2.231 | — |
| Triton | 0.607 | -0.968 | 1.498 | -5.327 | 0.677 | -1.553 |
| Ascend | 1.244 | -0.331 | 1.812 | -5.012 | 0.741 | -1.489 |
| PTO | 0.990 | -0.585 | 1.569 | -5.256 | 0.736 | -1.495 |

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
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 17.072 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 1 | 16.924 | -0.148 | 1.01× |
| Ascend | `tl_mm_77b52018_kernel` | 1 | 14.929 | -2.143 | 1.14× |
| PTO | `tl_mm_f9a2fe57_kernel` | 1 | 15.021 | -2.051 | 1.14× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 13.114 | — | 8.461 | — | 5.320 | — | 0.001 | — |
| Triton | 13.080 | -0.034 | 8.500 | +0.040 | 5.046 | -0.274 | 0.001 | 0.000 |
| Ascend | 12.975 | -0.139 | 0.513 | -7.948 | 8.303 | +2.982 | 0.001 | 0.000 |
| PTO | 12.989 | -0.125 | 0.525 | -7.936 | 8.960 | +3.639 | 0.001 | 0.000 |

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
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 6 | 50.619 | — | — |
| Triton | `triton_poi_fused_logical_not_npu_fusion_attent_3`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`triton_poi_fused_clone_transpose_4` | 6 | 48.822 | -1.798 | 1.04× |
| Ascend | `tl_logical_not_07b7d0af_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 30.059 | -20.561 | 1.68× |
| PTO | `tl_logical_not_160190b7_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 29.394 | -21.226 | 1.72× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 12.010 | — | 0.448 | — | 1.597 | — | 0.001 | — |
| Triton | 11.642 | -0.368 | 0.434 | -0.014 | 1.549 | -0.048 | 0.001 | 0.000 |
| Ascend | 11.535 | -0.475 | 0.430 | -0.018 | 1.659 | +0.062 | 0.001 | 0.000 |
| PTO | 11.912 | -0.098 | 0.445 | -0.004 | 1.698 | +0.101 | 0.001 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 7.832 | — | 4.382 | — | 1.124 | — |
| Triton | 5.786 | -2.046 | 3.943 | -0.439 | 1.964 | +0.840 |
| Ascend | 1.000 | -6.832 | 0.957 | -3.425 | 1.426 | +0.303 |
| PTO | 1.052 | -6.781 | 0.816 | -3.566 | 1.432 | +0.308 |

### Group 14 · Linear

- Linear · 模块 `self_attn.o_proj` · FX 节点 `linear_3` · `qwen3.py:69`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 29.532 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 1 | 29.567 | +0.035 | 1.00× |
| Ascend | `tl_mm_20367e4f_kernel` | 1 | 27.679 | -1.853 | 1.07× |
| PTO | `tl_mm_515a7b0c_kernel` | 1 | 28.014 | -1.518 | 1.05× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 25.419 | — | 16.717 | — | 10.603 | — | 0.001 | — |
| Triton | 25.437 | +0.017 | 16.665 | -0.052 | 10.689 | +0.086 | 0.001 | 0.000 |
| Ascend | 25.542 | +0.123 | 0.563 | -16.154 | 18.425 | +7.822 | 0.001 | 0.000 |
| PTO | 25.822 | +0.402 | 0.663 | -16.054 | 18.410 | +7.807 | 0.001 | 0.000 |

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
| Eager | `aclnnAdd_AddAiCore_Add` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 8 | 24.747 | — | — |
| Triton | `triton_per_fused_add_mean_mul_pow_rsqrt_5`<br>`triton_poi_fused_7` | 2 | 8.326 | -16.422 | 2.97× |
| Ascend | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_66060d4c_kernel`<br>`tl_add_add_7b425360_kernel` | 2 | 7.902 | -16.845 | 3.13× |
| PTO | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_0a66146d_kernel`<br>`tl_add_add_76f73f02_kernel` | 2 | 8.108 | -16.639 | 3.05× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.543 | — | 6.036 | — | 2.994 | — |
| Triton | 0.761 | -0.782 | 1.431 | -4.605 | 0.720 | -2.274 |
| Ascend | 1.046 | -0.497 | 2.478 | -3.558 | 1.551 | -1.442 |
| PTO | 1.927 | +0.384 | 1.869 | -4.167 | 1.593 | -1.400 |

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
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3`<br>`aclnnSilu_SiluAiCore_Swish`<br>`aclnnMul_MulAiCore_Mul` | 3 | 47.437 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3`<br>`triton_poi_fused_matmul_silu_6` | 2 | 44.738 | -2.699 | 1.06× |
| Ascend | `tl_mm_18f4130e_kernel`<br>`tl_neg_exp_add_div_mul_6634622e_kernel` | 2 | 45.169 | -2.268 | 1.05× |
| PTO | `tl_mm_4dd1757b_kernel`<br>`tl_neg_exp_add_div_mul_ad976726_kernel` | 2 | 45.016 | -2.421 | 1.05× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 35.686 | — | 23.150 | — | 9.407 | — | 0.001 | — |
| Triton | 35.469 | -0.217 | 23.088 | -0.061 | 9.372 | -0.035 | 0.001 | 0.000 |
| Ascend | 35.879 | +0.193 | 1.526 | -21.624 | 18.613 | +9.206 | 0.001 | 0.000 |
| PTO | 35.947 | +0.261 | 1.751 | -21.399 | 19.104 | +9.697 | 0.001 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.810 | — | 2.458 | — | 1.360 | — |
| Triton | 0.529 | -0.281 | 1.050 | -1.408 | 0.402 | -0.958 |
| Ascend | 2.613 | +1.802 | 2.240 | -0.217 | 2.279 | +0.919 |
| PTO | 2.548 | +1.737 | 2.280 | -0.178 | 2.322 | +0.963 |

### Group 19 · Linear

- Linear · 模块 `mlp.up_proj` · FX 节点 `linear_5` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 39.523 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 1 | 39.957 | +0.434 | 0.99× |
| Ascend | `tl_mm_18f4130e_kernel` | 1 | 38.992 | -0.531 | 1.01× |
| PTO | `tl_mm_4dd1757b_kernel` | 1 | 39.092 | -0.431 | 1.01× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 35.439 | — | 22.767 | — | 8.591 | — | 0.001 | — |
| Triton | 35.765 | +0.326 | 23.078 | +0.310 | 8.700 | +0.110 | 0.001 | 0.000 |
| Ascend | 35.824 | +0.385 | 1.517 | -21.250 | 17.135 | +8.544 | 0.001 | 0.000 |
| PTO | 35.913 | +0.474 | 1.532 | -21.235 | 16.820 | +8.230 | 0.001 | 0.000 |

### Group 20 · Linear

- Linear · 模块 `mlp.down_proj` · FX 节点 `linear_6` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 41.458 | — | — |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 1 | 41.563 | +0.105 | 1.00× |
| Ascend | `tl_mm_d0dcf733_kernel` | 1 | 40.448 | -1.009 | 1.02× |
| PTO | `tl_mm_99057651_kernel` | 1 | 40.013 | -1.445 | 1.04× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 37.768 | — | 24.700 | — | 15.738 | — | 0.001 | — |
| Triton | 37.820 | +0.052 | 24.791 | +0.091 | 16.332 | +0.594 | 0.001 | 0.000 |
| Ascend | 38.181 | +0.413 | 0.625 | -24.075 | 28.940 | +13.202 | 0.001 | 0.000 |
| PTO | 37.921 | +0.153 | 0.613 | -24.087 | 29.085 | +13.347 | 0.001 | 0.000 |

## transformer/qwen3-0_6b-prefill-bf16

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 常规任务数 | 常规耗时 (µs) | 常规加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 51 | 201.866 | 1.00× | 51 | 212.345 | 1.00× | 一致 |
| Ascend | 17 | 99.811 | 2.02× | 17 | 106.899 | 1.99× | 一致 |
| PTO | 17 | 96.441 | 2.09× | 17 | 104.655 | 2.03× | 一致 |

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
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 8 | 25.677 | — | — |
| Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_d77ae12d_kernel` | 1 | 5.060 | -20.616 | 5.07× |
| PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_0a3fed5c_kernel` | 1 | 5.461 | -20.216 | 4.70× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.931 | — | 4.449 | — | 2.003 | — |
| Ascend | 1.642 | -0.288 | 0.740 | -3.708 | 1.054 | -0.949 |
| PTO | 1.878 | -0.052 | 0.682 | -3.767 | 1.034 | -0.969 |

### Group 02 · Linear

- Linear · 模块 `self_attn.q_proj` · FX 节点 `linear` · `qwen3.py:59`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 7.060 | — | — |
| Ascend | `tl_mm_199fd140_kernel` | 1 | 6.491 | -0.569 | 1.09× |
| PTO | `tl_mm_b4b3caac_kernel` | 1 | 6.125 | -0.935 | 1.15× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.975 | — | 4.525 | — | 3.906 | — | 0.001 | — |
| Ascend | 2.187 | +0.213 | 0.675 | -3.850 | 4.325 | +0.419 | 0.001 | 0.000 |
| PTO | 2.214 | +0.240 | 0.680 | -3.845 | 4.272 | +0.366 | 0.001 | 0.000 |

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
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 9 | 30.820 | — | — |
| Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_4031ea61_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 9.752 | -21.068 | 3.16× |
| PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_8361915e_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 8.438 | -22.382 | 3.65× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.745 | — | 6.221 | — | 2.686 | — |
| Ascend | 2.608 | -0.136 | 1.811 | -4.409 | 0.816 | -1.869 |
| PTO | 1.790 | -0.955 | 1.753 | -4.468 | 0.773 | -1.913 |

### Group 04 · Linear

- Linear · 模块 `self_attn.k_proj` · FX 节点 `linear_1` · `qwen3.py:60`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 5.946 | — | — |
| Ascend | `tl_mm_85f87b75_kernel` | 1 | 5.145 | -0.801 | 1.16× |
| PTO | `tl_mm_f5b87d94_kernel` | 1 | 5.002 | -0.944 | 1.19× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.154 | — | 3.512 | — | 2.900 | — | 0.001 | — |
| Ascend | 1.339 | +0.185 | 0.413 | -3.099 | 3.338 | +0.438 | 0.001 | 0.000 |
| PTO | 1.388 | +0.234 | 0.443 | -3.069 | 3.366 | +0.467 | 0.002 | 0.000 |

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
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 9 | 28.717 | — | — |
| Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_76821e74_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 7.813 | -20.904 | 3.68× |
| PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_9f186cbc_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 7.458 | -21.259 | 3.85× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.420 | — | 6.170 | — | 2.496 | — |
| Ascend | 1.430 | -0.990 | 1.508 | -4.662 | 0.556 | -1.941 |
| PTO | 1.229 | -1.191 | 1.490 | -4.680 | 0.542 | -1.955 |

### Group 06 · Linear

- Linear · 模块 `self_attn.v_proj` · FX 节点 `linear_2` · `qwen3.py:61`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 5.873 | — | — |
| Ascend | `tl_mm_85f87b75_kernel` | 1 | 4.906 | -0.967 | 1.20× |
| PTO | `tl_mm_f5b87d94_kernel` | 1 | 5.220 | -0.653 | 1.13× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.141 | — | 3.471 | — | 2.862 | — | 0.001 | — |
| Ascend | 1.337 | +0.196 | 0.407 | -3.064 | 3.426 | +0.564 | 0.001 | 0.000 |
| PTO | 1.317 | +0.176 | 0.399 | -3.072 | 3.752 | +0.890 | 0.001 | 0.000 |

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
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 6 | 38.491 | — | — |
| Ascend | `tl_logical_not_07b7d0af_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 21.401 | -17.090 | 1.80× |
| PTO | `tl_logical_not_160190b7_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 22.261 | -16.230 | 1.73× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.932 | — | 0.499 | — | 0.926 | — | 0.002 | — |
| Ascend | 1.109 | +0.177 | 0.596 | +0.096 | 1.304 | +0.378 | 0.002 | 0.000 |
| PTO | 1.098 | +0.166 | 0.588 | +0.088 | 1.270 | +0.344 | 0.002 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 8.101 | — | 4.051 | — | 0.691 | — |
| Ascend | 1.496 | -6.605 | 0.764 | -3.287 | 1.228 | +0.537 |
| PTO | 1.511 | -6.590 | 0.635 | -3.416 | 1.241 | +0.549 |

### Group 12 · Linear

- Linear · 模块 `self_attn.o_proj` · FX 节点 `linear_3` · `qwen3.py:69`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 7.876 | — | — |
| Ascend | `tl_mm_b0e1869d_kernel` | 1 | 7.748 | -0.128 | 1.02× |
| PTO | `tl_mm_ff0b3395_kernel` | 1 | 7.207 | -0.669 | 1.09× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.241 | — | 2.625 | — | 4.958 | — | 0.001 | — |
| Ascend | 2.541 | +0.300 | 0.392 | -2.234 | 5.972 | +1.014 | 0.001 | 0.000 |
| PTO | 2.609 | +0.369 | 0.435 | -2.190 | 5.649 | +0.691 | 0.001 | 0.000 |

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
| Eager | `aclnnAdd_AddAiCore_Add` × 2<br>`aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 10 | 30.422 | — | — |
| Ascend | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_b11b56cf_kernel`<br>`tl_cast_cast_cast_cast_add_cast_cast_cast_c_2ff50c8d_kernel` | 2 | 8.084 | -22.339 | 3.76× |
| PTO | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_bd116b2d_kernel`<br>`tl_cast_cast_cast_cast_add_cast_cast_cast_c_9e71afdf_kernel` | 2 | 8.347 | -22.076 | 3.64× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.655 | — | 6.068 | — | 3.445 | — |
| Ascend | 1.917 | -0.738 | 1.584 | -4.484 | 1.449 | -1.996 |
| PTO | 2.460 | -0.195 | 1.522 | -4.546 | 1.476 | -1.969 |

### Group 14 · Linear + silu + mul

- Linear · 模块 `mlp.gate_proj` · FX 节点 `linear_4` · `qwen3.py:80`
- silu · 模块 `mlp` · FX 节点 `silu` · `qwen3.py:80`
- mul · 模块 `mlp` · FX 节点 `mul_8` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3`<br>`aclnnSilu_SiluAiCore_Swish`<br>`aclnnMul_MulAiCore_Mul` | 3 | 14.488 | — | — |
| Ascend | `tl_mm_1ce5ad41_kernel`<br>`tl_cast_cast_neg_exp_add_div_cast_cast_cast_6560235c_kernel` | 2 | 12.507 | -1.981 | 1.16× |
| PTO | `tl_mm_781bfb8b_kernel`<br>`tl_cast_cast_neg_exp_add_div_cast_cast_cast_bb9560d5_kernel` | 2 | 11.801 | -2.686 | 1.23× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.421 | — | 3.058 | — | 4.133 | — | 0.001 | — |
| Ascend | 2.825 | +0.403 | 0.723 | -2.335 | 4.415 | +0.282 | 0.001 | 0.000 |
| PTO | 2.884 | +0.463 | 0.732 | -2.326 | 4.697 | +0.564 | 0.001 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.252 | — | 1.513 | — | 1.044 | — |
| Ascend | 3.015 | +1.762 | 2.076 | +0.564 | 2.383 | +1.339 |
| PTO | 2.781 | +1.529 | 1.979 | +0.466 | 2.343 | +1.299 |

### Group 15 · Linear

- Linear · 模块 `mlp.up_proj` · FX 节点 `linear_5` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 7.678 | — | — |
| Ascend | `tl_mm_1ce5ad41_kernel` | 1 | 6.163 | -1.515 | 1.25× |
| PTO | `tl_mm_781bfb8b_kernel` | 1 | 5.912 | -1.766 | 1.30× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.427 | — | 2.981 | — | 3.795 | — | 0.001 | — |
| Ascend | 2.827 | +0.400 | 0.716 | -2.265 | 4.123 | +0.328 | 0.001 | 0.000 |
| PTO | 2.841 | +0.414 | 0.727 | -2.254 | 3.922 | +0.127 | 0.001 | 0.000 |

### Group 16 · Linear

- Linear · 模块 `mlp.down_proj` · FX 节点 `linear_6` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 9.297 | — | — |
| Ascend | `tl_mm_d0f45704_kernel` | 1 | 11.829 | +2.532 | 0.79× |
| PTO | `tl_mm_58806232_kernel` | 1 | 11.424 | +2.127 | 0.81× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 3.273 | — | 2.460 | — | 6.428 | — | 0.001 | — |
| Ascend | 3.708 | +0.436 | 0.387 | -2.073 | 9.950 | +3.521 | 0.001 | 0.000 |
| PTO | 3.790 | +0.517 | 0.441 | -2.019 | 9.895 | +3.466 | 0.001 | 0.000 |
