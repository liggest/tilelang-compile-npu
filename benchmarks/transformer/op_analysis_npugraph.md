# 算子组与流水线分析 · transformer · ACLGraph

[ACLGraph 性能报告](report_npugraph.md)

所有数据均在共享的 6 号卡上采集，耗时可能受其他任务影响。Triton-Ascend 未通过录图或精度校验，错误见主报告。

主报告和诊断各采集 20 次 forward，kernel 名称、核类型和 Block 数逐条一致。分组耗时和流水线数据来自诊断采集。

补采的 FX 节点映射经逐次核对后用于分组。TileLang 直接生成所需的注意力输出布局，因此将注意力与后续转置和 reshape 或 flatten 放在同一组比较。

耗时单位为 µs。加速比 = Eager 耗时 / 后端耗时，Δ = 后端 − Eager。图输入拷贝计入总耗时，单独列出。各流水线可并行，耗时不能直接相加。— 表示不适用或基准项。

## transformer/clip-vit-b32

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 主报告任务数 | 主报告耗时 (µs) | 主报告加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 18 | 115.274 | 1.00× | 18 | 122.621 | 1.00× | 一致 |
| npugraph_ex | 18 | 108.814 | 1.06× | 18 | 114.917 | 1.07× | 一致 |
| Ascend | 12 | 92.713 | 1.24× | 12 | 96.739 | 1.27× | 一致 |
| PTO | 12 | 95.369 | 1.21× | 12 | 97.656 | 1.26× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 360/360 | 100.0% | ok |
| npugraph_ex | 360/360 | 100.0% | ok |
| Ascend | 240/240 | 100.0% | ok |
| PTO | 240/240 | 100.0% | ok |

- Ascend · 图输入拷贝 9.178 µs/次，计入总耗时，单独统计。
- PTO · 图输入拷贝 9.344 µs/次，计入总耗时，单独统计。

### Group 01 · layer_norm

- layer_norm · 模块 `norm1` · FX 节点 `x` · `clip.py:28`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 1 | 6.229 | — | — |
| npugraph_ex | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 1 | 5.903 | -0.326 | 1.06× |
| Ascend | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_51b31d04_kernel` | 1 | 2.693 | -3.536 | 2.31× |
| PTO | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_f793dcf6_kernel` | 1 | 2.703 | -3.526 | 2.30× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.458 | — | 1.065 | — | 1.989 | — |
| npugraph_ex | 0.583 | +0.125 | 1.494 | +0.429 | 1.487 | -0.502 |
| Ascend | 0.049 | -0.409 | 0.049 | -1.017 | 0.049 | -1.940 |
| PTO | 0.872 | +0.414 | 0.238 | -0.827 | 0.440 | -1.549 |

### Group 02 · Linear

- Linear · 模块 `query` · FX 节点 `linear` · `clip.py:30`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.396 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.250 | -0.145 | 1.02× |
| Ascend | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.365 | -0.031 | 1.00× |
| PTO | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.338 | -0.057 | 1.01× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.080 | — | 2.578 | — | 0.001 | — |
| npugraph_ex | 4.050 | -0.030 | 2.110 | -0.467 | 0.001 | 0.000 |
| Ascend | 0.528 | -3.552 | 0.528 | -2.050 | 0.528 | +0.527 |
| PTO | 4.019 | -0.061 | 2.564 | -0.014 | 0.001 | 0.000 |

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
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.286 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.879 | -0.407 | 1.06× |
| Ascend | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.847 | -0.439 | 1.06× |
| PTO | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.882 | -0.404 | 1.06× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.124 | — | 2.154 | — | 0.001 | — |
| npugraph_ex | 4.065 | -0.059 | 1.967 | -0.187 | 0.001 | 0.000 |
| Ascend | 0.533 | -3.590 | 0.533 | -1.621 | 0.533 | +0.532 |
| PTO | 4.077 | -0.047 | 2.011 | -0.143 | 0.001 | 0.000 |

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
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.245 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.849 | -0.396 | 1.06× |
| Ascend | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.863 | -0.382 | 1.06× |
| PTO | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.870 | -0.375 | 1.05× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.100 | — | 2.193 | — | 0.001 | — |
| npugraph_ex | 4.058 | -0.042 | 1.956 | -0.237 | 0.001 | 0.000 |
| Ascend | 0.534 | -3.566 | 0.534 | -1.660 | 0.534 | +0.533 |
| PTO | 4.083 | -0.017 | 1.975 | -0.219 | 0.001 | 0.000 |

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
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 5 | 30.296 | — | — |
| npugraph_ex | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 5 | 27.122 | -3.174 | 1.12× |
| Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 1 | 11.175 | -19.122 | 2.71× |
| PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 1 | 11.552 | -18.745 | 2.62× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.438 | — | 0.599 | — | 0.001 | — |
| npugraph_ex | 1.350 | -0.089 | 0.566 | -0.034 | 0.001 | 0.000 |
| Ascend | 1.277 | -0.161 | 1.277 | +0.678 | 1.277 | +1.276 |
| PTO | 1.432 | -0.007 | 0.500 | -0.099 | 0.001 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 3.321 | — | 4.067 | — | 0.509 | — |
| npugraph_ex | 3.240 | -0.081 | 2.699 | -1.368 | 0.622 | +0.113 |
| Ascend | 1.213 | -2.108 | 1.213 | -2.854 | 1.213 | +0.703 |
| PTO | 0.333 | -2.988 | 0.179 | -3.887 | 0.574 | +0.065 |

### Group 12 · Linear + add + layer_norm + Linear + add

- Linear · 模块 `output` · FX 节点 `linear_3` · `clip.py:34`
- add · FX 节点 `residual` · `clip.py:34` · `residual = tokens + self.output(context.transpose(1, 2).reshape(tokens.shape))`
- layer_norm · 模块 `norm2` · FX 节点 `layer_norm_1` · `clip.py:35`
- Linear · 模块 `fc2` · FX 节点 `linear_5` · `clip.py:36`
- add · FX 节点 `add_1` · `clip.py:36` · `return residual + self.fc2(quick_gelu(hidden))`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` × 2<br>`aclnnAdd_AddAiCore_Add` × 2<br>`aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5 | 37.295 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` × 2<br>`aclnnAdd_AddAiCore_Add` × 2<br>`aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5 | 35.705 | -1.590 | 1.04× |
| Ascend | `aclnnMm_MatMulV3Common_MatMulV3` × 2<br>`tl_add_add_sum_div_add_add_sub_square_sum_a_98a2b272_kernel`<br>`tl_add_add_add_add_f44e63c6_kernel` | 4 | 30.760 | -6.535 | 1.21× |
| PTO | `aclnnMm_MatMulV3Common_MatMulV3` × 2<br>`tl_add_add_sum_div_add_add_sub_square_sum_a_8917ced8_kernel`<br>`tl_add_add_add_add_0db21bab_kernel` | 4 | 31.131 | -6.164 | 1.20× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 19.488 | — | 14.564 | — | 0.002 | — |
| npugraph_ex | 19.389 | -0.099 | 12.118 | -2.445 | 0.002 | 0.000 |
| Ascend | 1.775 | -17.713 | 1.775 | -12.788 | 1.775 | +1.773 |
| PTO | 19.450 | -0.038 | 14.997 | +0.433 | 0.002 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.795 | — | 2.467 | — | 3.183 | — |
| npugraph_ex | 1.032 | +0.237 | 2.637 | +0.170 | 2.409 | -0.773 |
| Ascend | 0.094 | -0.701 | 0.094 | -2.373 | 0.094 | -3.089 |
| PTO | 1.091 | +0.296 | 1.001 | -1.466 | 0.946 | -2.236 |

### Group 13 · Linear + mul + Sigmoid + mul

- Linear · 模块 `fc1` · FX 节点 `hidden` · `clip.py:35`
- mul · FX 节点 `mul` · `pointwise.py:23` · `return x * torch.sigmoid(1.702 * x)`
- Sigmoid · FX 节点 `sigmoid` · `pointwise.py:23` · `return x * torch.sigmoid(1.702 * x)`
- mul · FX 节点 `mul_1` · `pointwise.py:23` · `return x * torch.sigmoid(1.702 * x)`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnMuls_MulAiCore_Mul`<br>`aclnnSigmoid_SigmoidAiCore_Sigmoid`<br>`aclnnMul_MulAiCore_Mul` | 4 | 26.874 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnMuls_MulAiCore_Mul`<br>`aclnnInplaceSigmoid_SigmoidAiCore_Sigmoid`<br>`aclnnInplaceMul_MulAiCore_Mul` | 4 | 25.209 | -1.665 | 1.07× |
| Ascend | `aclnnMm_MatMulV3Common_MatMulV3`<br>`tl_add_add_mul_sigmoid_mul_7511f1f5_kernel` | 2 | 21.859 | -5.015 | 1.23× |
| PTO | `aclnnMm_MatMulV3Common_MatMulV3`<br>`tl_add_add_mul_sigmoid_mul_d2b43faa_kernel` | 2 | 21.837 | -5.038 | 1.23× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 13.559 | — | 4.054 | — | 0.001 | — |
| npugraph_ex | 13.452 | -0.107 | 3.410 | -0.644 | 0.001 | 0.000 |
| Ascend | 0.825 | -12.734 | 0.825 | -3.229 | 0.825 | +0.824 |
| PTO | 13.522 | -0.037 | 3.841 | -0.213 | 0.001 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.954 | — | 2.429 | — | 1.204 | — |
| npugraph_ex | 0.983 | +0.029 | 2.193 | -0.236 | 1.168 | -0.036 |
| Ascend | 0.093 | -0.861 | 0.093 | -2.336 | 0.093 | -1.111 |
| PTO | 1.371 | +0.417 | 0.945 | -1.484 | 1.204 | 0.000 |

## transformer/qwen3-0_6b-prefill

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 主报告任务数 | 主报告耗时 (µs) | 主报告加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 43 | 345.655 | 1.00× | 43 | 360.298 | 1.00× | 一致 |
| npugraph_ex | 45 | 344.696 | 1.00× | 45 | 377.228 | 0.96× | 一致 |
| Ascend | 19 | 276.842 | 1.25× | 19 | 287.285 | 1.25× | 一致 |
| PTO | 19 | 284.964 | 1.21× | 19 | 295.440 | 1.22× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 860/860 | 100.0% | ok |
| npugraph_ex | 900/900 | 100.0% | ok |
| Ascend | 380/380 | 100.0% | ok |
| PTO | 380/380 | 100.0% | ok |

- npugraph_ex · 图输入拷贝 23.317 µs/次，计入总耗时，单独统计。
- Ascend · 图输入拷贝 19.765 µs/次，计入总耗时，单独统计。
- PTO · 图输入拷贝 23.900 µs/次，计入总耗时，单独统计。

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
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 6 | 18.678 | — | — |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul`<br>`aclnnInplaceMul_MulAiCore_Mul` | 6 | 18.747 | +0.069 | 1.00× |
| Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_a9e829fa_kernel` | 1 | 3.998 | -14.680 | 4.67× |
| PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_aee30219_kernel` | 1 | 4.936 | -13.742 | 3.78× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.250 | — | 4.155 | — | 1.322 | — |
| npugraph_ex | 1.410 | +0.160 | 3.877 | -0.278 | 1.230 | -0.092 |
| Ascend | 0.716 | -0.533 | 1.296 | -2.859 | 0.920 | -0.401 |
| PTO | 1.950 | +0.701 | 0.629 | -3.526 | 0.841 | -0.481 |

### Group 03 · to

- to · 模块 `input_layernorm` · FX 节点 `to` · `qwen3.py:44`

无设备任务。

### Group 04 · Linear

- Linear · 模块 `self_attn.q_proj` · FX 节点 `linear` · `qwen3.py:59`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 29.487 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 29.633 | +0.146 | 1.00× |
| Ascend | `tl_mm_977d9a89_kernel` | 1 | 29.160 | -0.327 | 1.01× |
| PTO | `tl_mm_03450305_kernel` | 1 | 28.798 | -0.690 | 1.02× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 25.479 | — | 7.965 | — | 0.001 | — |
| npugraph_ex | 25.624 | +0.145 | 7.074 | -0.891 | 0.001 | 0.000 |
| Ascend | 25.971 | +0.492 | 15.596 | +7.631 | 0.001 | 0.000 |
| PTO | 25.663 | +0.184 | 15.813 | +7.848 | 0.001 | 0.000 |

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
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 7 | 26.363 | — | — |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnInplaceMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 7 | 23.302 | -3.061 | 1.13× |
| Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_667a503a_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 9.724 | -16.639 | 2.71× |
| PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_531db6e8_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 9.734 | -16.630 | 2.71× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.040 | — | 6.636 | — | 2.479 | — |
| npugraph_ex | 2.037 | -0.003 | 6.153 | -0.483 | 2.173 | -0.306 |
| Ascend | 1.803 | -0.237 | 1.904 | -4.733 | 0.848 | -1.631 |
| PTO | 1.638 | -0.402 | 1.971 | -4.665 | 0.872 | -1.607 |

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
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 17.084 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 16.923 | -0.161 | 1.01× |
| Ascend | `tl_mm_77b52018_kernel` | 1 | 15.474 | -1.609 | 1.10× |
| PTO | `tl_mm_f9a2fe57_kernel` | 1 | 15.335 | -1.749 | 1.11× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 13.132 | — | 5.121 | — | 0.001 | — |
| npugraph_ex | 13.081 | -0.051 | 4.973 | -0.149 | 0.001 | 0.000 |
| Ascend | 13.108 | -0.024 | 6.350 | +1.229 | 0.001 | 0.000 |
| PTO | 13.247 | +0.115 | 5.962 | +0.841 | 0.001 | 0.000 |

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
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 7 | 22.520 | — | — |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnInplaceMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 7 | 21.324 | -1.196 | 1.06× |
| Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_122407d0_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 8.018 | -14.502 | 2.81× |
| PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_a78e1db8_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 7.518 | -15.002 | 3.00× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.571 | — | 6.839 | — | 2.157 | — |
| npugraph_ex | 1.641 | +0.070 | 6.289 | -0.550 | 2.159 | +0.002 |
| Ascend | 1.425 | -0.146 | 1.421 | -5.419 | 0.744 | -1.413 |
| PTO | 1.132 | -0.439 | 1.397 | -5.442 | 0.741 | -1.416 |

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
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 17.168 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 16.816 | -0.352 | 1.02× |
| Ascend | `tl_mm_77b52018_kernel` | 1 | 14.579 | -2.588 | 1.18× |
| PTO | `tl_mm_f9a2fe57_kernel` | 1 | 14.555 | -2.612 | 1.18× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 13.168 | — | 5.105 | — | 0.001 | — |
| npugraph_ex | 13.062 | -0.105 | 4.959 | -0.146 | 0.001 | 0.000 |
| Ascend | 13.007 | -0.160 | 5.311 | +0.206 | 0.001 | 0.000 |
| PTO | 12.975 | -0.193 | 5.670 | +0.565 | 0.001 | 0.000 |

### Group 13 · view

- view · 模块 `self_attn` · FX 节点 `v` · `qwen3.py:61`

无设备任务。

### Group 14 · transpose

- transpose · 模块 `self_attn` · FX 节点 `transpose` · `qwen3.py:63`

无设备任务。

### Group 15 · transpose

- transpose · 模块 `self_attn` · FX 节点 `transpose_1` · `qwen3.py:64`

无设备任务。

### Group 16 · transpose

- transpose · 模块 `self_attn` · FX 节点 `transpose_2` · `qwen3.py:65`

无设备任务。

### Group 17 · scaled_dot_product_attention + transpose + flatten

- scaled_dot_product_attention · 模块 `self_attn` · FX 节点 `context` · `qwen3.py:62`
- transpose · 模块 `self_attn` · FX 节点 `transpose_3` · `qwen3.py:69`
- flatten · 模块 `self_attn` · FX 节点 `flatten` · `qwen3.py:69`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 6 | 46.580 | — | — |
| npugraph_ex | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 6 | 46.347 | -0.233 | 1.01× |
| Ascend | `tl_logical_not_07b7d0af_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 25.571 | -21.009 | 1.82× |
| PTO | `tl_logical_not_160190b7_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 29.347 | -17.233 | 1.59× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 10.892 | — | 1.448 | — | 0.001 | — |
| npugraph_ex | 11.195 | +0.303 | 1.492 | +0.043 | 0.001 | 0.000 |
| Ascend | 11.062 | +0.170 | 1.716 | +0.268 | 0.001 | 0.000 |
| PTO | 11.158 | +0.266 | 1.634 | +0.185 | 0.001 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 7.399 | — | 4.119 | — | 1.037 | — |
| npugraph_ex | 7.868 | +0.468 | 3.474 | -0.645 | 1.095 | +0.058 |
| Ascend | 1.200 | -6.199 | 0.597 | -3.522 | 1.414 | +0.377 |
| PTO | 1.963 | -5.436 | 1.025 | -3.094 | 2.262 | +1.225 |

### Group 18 · Linear

- Linear · 模块 `self_attn.o_proj` · FX 节点 `linear_3` · `qwen3.py:69`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 29.687 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 29.807 | +0.120 | 1.00× |
| Ascend | `tl_mm_20367e4f_kernel` | 1 | 27.643 | -2.045 | 1.07× |
| PTO | `tl_mm_515a7b0c_kernel` | 1 | 27.797 | -1.891 | 1.07× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 25.502 | — | 9.767 | — | 0.001 | — |
| npugraph_ex | 25.555 | +0.053 | 9.457 | -0.310 | 0.001 | 0.000 |
| Ascend | 25.489 | -0.012 | 13.071 | +3.304 | 0.001 | 0.000 |
| PTO | 25.702 | +0.201 | 15.612 | +5.845 | 0.001 | 0.000 |

### Group 19 · add + square + mean + add + rsqrt + mul + mul + add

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
| Eager | `aclnnAdd_AddAiCore_Add` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 8 | 24.328 | — | — |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul`<br>`aclnnInplaceMul_MulAiCore_Mul` | 8 | 22.742 | -1.585 | 1.07× |
| Ascend | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_66060d4c_kernel`<br>`tl_add_add_7b425360_kernel` | 2 | 9.510 | -14.817 | 2.56× |
| PTO | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_0a66146d_kernel`<br>`tl_add_add_76f73f02_kernel` | 2 | 9.522 | -14.806 | 2.55× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.547 | — | 5.983 | — | 2.908 | — |
| npugraph_ex | 1.614 | +0.067 | 5.706 | -0.276 | 2.199 | -0.709 |
| Ascend | 1.928 | +0.381 | 2.229 | -3.754 | 1.888 | -1.020 |
| PTO | 1.943 | +0.395 | 2.061 | -3.922 | 1.824 | -1.084 |

### Group 20 · float

- float · 模块 `post_attention_layernorm` · FX 节点 `wide_3` · `qwen3.py:42`

无设备任务。

### Group 21 · to

- to · 模块 `post_attention_layernorm` · FX 节点 `to_3` · `qwen3.py:44`

无设备任务。

### Group 22 · Linear + silu + mul

- Linear · 模块 `mlp.gate_proj` · FX 节点 `linear_4` · `qwen3.py:80`
- silu · 模块 `mlp` · FX 节点 `silu` · `qwen3.py:80`
- mul · 模块 `mlp` · FX 节点 `mul_8` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3`<br>`aclnnSilu_SiluAiCore_Swish`<br>`aclnnMul_MulAiCore_Mul` | 3 | 47.508 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3`<br>`aclnnSilu_SiluAiCore_Swish`<br>`aclnnInplaceMul_MulAiCore_Mul` | 3 | 47.046 | -0.461 | 1.01× |
| Ascend | `tl_mm_18f4130e_kernel`<br>`tl_neg_exp_add_div_mul_6634622e_kernel` | 2 | 45.213 | -2.295 | 1.05× |
| PTO | `tl_mm_4dd1757b_kernel`<br>`tl_neg_exp_add_div_mul_ad976726_kernel` | 2 | 45.513 | -1.994 | 1.04× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 35.426 | — | 9.134 | — | 0.001 | — |
| npugraph_ex | 35.573 | +0.147 | 8.607 | -0.527 | 0.001 | 0.000 |
| Ascend | 35.982 | +0.556 | 19.610 | +10.475 | 0.001 | 0.000 |
| PTO | 35.936 | +0.510 | 16.992 | +7.857 | 0.001 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.849 | — | 2.424 | — | 1.240 | — |
| npugraph_ex | 0.836 | -0.012 | 2.510 | +0.086 | 1.039 | -0.201 |
| Ascend | 2.684 | +1.835 | 2.211 | -0.214 | 2.086 | +0.847 |
| PTO | 2.747 | +1.898 | 2.319 | -0.105 | 2.432 | +1.193 |

### Group 23 · Linear

- Linear · 模块 `mlp.up_proj` · FX 节点 `linear_5` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 39.498 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 39.371 | -0.127 | 1.00× |
| Ascend | `tl_mm_18f4130e_kernel` | 1 | 38.282 | -1.216 | 1.03× |
| PTO | `tl_mm_4dd1757b_kernel` | 1 | 38.287 | -1.212 | 1.03× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 35.509 | — | 8.066 | — | 0.001 | — |
| npugraph_ex | 35.501 | -0.008 | 7.969 | -0.097 | 0.001 | 0.000 |
| Ascend | 35.759 | +0.250 | 12.387 | +4.321 | 0.001 | 0.000 |
| PTO | 35.726 | +0.217 | 14.276 | +6.210 | 0.001 | 0.000 |

### Group 24 · Linear

- Linear · 模块 `mlp.down_proj` · FX 节点 `linear_6` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 41.398 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 41.852 | +0.454 | 0.99× |
| Ascend | `tl_mm_d0dcf733_kernel` | 1 | 40.347 | -1.051 | 1.03× |
| PTO | `tl_mm_99057651_kernel` | 1 | 40.199 | -1.199 | 1.03× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 37.774 | — | 14.117 | — | 0.001 | — |
| npugraph_ex | 37.843 | +0.069 | 14.423 | +0.306 | 0.001 | 0.000 |
| Ascend | 37.879 | +0.105 | 27.073 | +12.956 | 0.001 | 0.000 |
| PTO | 37.975 | +0.200 | 27.887 | +13.770 | 0.001 | 0.000 |

## transformer/qwen3-0_6b-prefill-bf16

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 主报告任务数 | 主报告耗时 (µs) | 主报告加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 51 | 194.879 | 1.00× | 51 | 211.683 | 1.00× | 一致 |
| npugraph_ex | 53 | 191.475 | 1.02× | 53 | 210.781 | 1.00× | 一致 |
| Ascend | 19 | 115.507 | 1.69× | 19 | 111.984 | 1.89× | 一致 |
| PTO | 19 | 105.911 | 1.84× | 19 | 117.654 | 1.80× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 1020/1020 | 100.0% | ok |
| npugraph_ex | 1060/1060 | 100.0% | ok |
| Ascend | 380/380 | 100.0% | ok |
| PTO | 380/380 | 100.0% | ok |

- npugraph_ex · 图输入拷贝 19.589 µs/次，计入总耗时，单独统计。
- Ascend · 图输入拷贝 18.705 µs/次，计入总耗时，单独统计。
- PTO · 图输入拷贝 20.303 µs/次，计入总耗时，单独统计。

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
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 8 | 25.409 | — | — |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnInplaceMul_MulAiCore_Mul` × 2 | 8 | 23.314 | -2.095 | 1.09× |
| Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_d77ae12d_kernel` | 1 | 4.185 | -21.224 | 6.07× |
| PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_0a3fed5c_kernel` | 1 | 4.868 | -20.541 | 5.22× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.917 | — | 4.445 | — | 1.983 | — |
| npugraph_ex | 2.261 | +0.344 | 3.654 | -0.791 | 1.819 | -0.164 |
| Ascend | 0.419 | -1.499 | 0.842 | -3.603 | 0.000 | -1.983 |
| PTO | 1.823 | -0.095 | 0.827 | -3.618 | 0.919 | -1.064 |

### Group 02 · Linear

- Linear · 模块 `self_attn.q_proj` · FX 节点 `linear` · `qwen3.py:59`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 7.202 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 6.539 | -0.663 | 1.10× |
| Ascend | `tl_mm_199fd140_kernel` | 1 | 6.097 | -1.105 | 1.18× |
| PTO | `tl_mm_b4b3caac_kernel` | 1 | 6.131 | -1.071 | 1.17× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.991 | — | 4.053 | — | 0.001 | — |
| npugraph_ex | 1.917 | -0.073 | 3.585 | -0.468 | 0.001 | 0.000 |
| Ascend | 0.034 | -1.957 | 0.019 | -4.034 | 0.000 | -0.001 |
| PTO | 2.211 | +0.221 | 4.440 | +0.387 | 0.001 | 0.000 |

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
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 9 | 30.664 | — | — |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnInplaceMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 9 | 26.801 | -3.863 | 1.14× |
| Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_4031ea61_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 7.965 | -22.699 | 3.85× |
| PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_8361915e_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 7.713 | -22.951 | 3.98× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.743 | — | 6.291 | — | 2.619 | — |
| npugraph_ex | 2.917 | +0.174 | 5.326 | -0.965 | 2.186 | -0.433 |
| Ascend | 1.787 | -0.957 | 1.259 | -5.032 | 0.000 | -2.619 |
| PTO | 1.838 | -0.905 | 1.460 | -4.831 | 0.743 | -1.876 |

### Group 04 · Linear

- Linear · 模块 `self_attn.k_proj` · FX 节点 `linear_1` · `qwen3.py:60`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 6.030 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 5.369 | -0.661 | 1.12× |
| Ascend | `tl_mm_85f87b75_kernel` | 1 | 4.079 | -1.951 | 1.48× |
| PTO | `tl_mm_f5b87d94_kernel` | 1 | 4.169 | -1.861 | 1.45× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.143 | — | 2.984 | — | 0.001 | — |
| npugraph_ex | 1.126 | -0.017 | 2.673 | -0.310 | 0.001 | 0.000 |
| Ascend | 0.000 | -1.143 | 0.000 | -2.984 | 0.000 | -0.001 |
| PTO | 1.348 | +0.205 | 2.728 | -0.255 | 0.001 | 0.000 |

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
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 9 | 28.471 | — | — |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnInplaceMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 9 | 24.402 | -4.069 | 1.17× |
| Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_76821e74_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 7.000 | -21.471 | 4.07× |
| PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_9f186cbc_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 6.463 | -22.008 | 4.41× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.372 | — | 6.178 | — | 2.468 | — |
| npugraph_ex | 2.457 | +0.085 | 5.019 | -1.159 | 2.370 | -0.099 |
| Ascend | 1.922 | -0.450 | 0.948 | -5.229 | 0.000 | -2.468 |
| PTO | 1.228 | -1.143 | 1.263 | -4.915 | 0.544 | -1.925 |

### Group 06 · Linear

- Linear · 模块 `self_attn.v_proj` · FX 节点 `linear_2` · `qwen3.py:61`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 6.067 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 5.418 | -0.649 | 1.12× |
| Ascend | `tl_mm_85f87b75_kernel` | 1 | 4.061 | -2.007 | 1.49× |
| PTO | `tl_mm_f5b87d94_kernel` | 1 | 3.985 | -2.082 | 1.52× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.148 | — | 3.013 | — | 0.001 | — |
| npugraph_ex | 1.133 | -0.015 | 2.712 | -0.301 | 0.001 | 0.000 |
| Ascend | 0.000 | -1.148 | 0.000 | -3.013 | 0.000 | -0.001 |
| PTO | 1.330 | +0.183 | 2.756 | -0.257 | 0.001 | 0.000 |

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
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 6 | 37.605 | — | — |
| npugraph_ex | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 6 | 35.346 | -2.259 | 1.06× |
| Ascend | `tl_logical_not_07b7d0af_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 16.692 | -20.914 | 2.25× |
| PTO | `tl_logical_not_160190b7_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 19.849 | -17.756 | 1.89× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.910 | — | 0.900 | — | 0.002 | — |
| npugraph_ex | 0.912 | +0.002 | 0.907 | +0.007 | 0.002 | 0.000 |
| Ascend | 0.000 | -0.910 | 0.000 | -0.900 | 0.000 | -0.002 |
| PTO | 1.041 | +0.131 | 1.175 | +0.275 | 0.002 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 8.025 | — | 4.067 | — | 0.700 | — |
| npugraph_ex | 7.998 | -0.027 | 3.148 | -0.919 | 0.765 | +0.065 |
| Ascend | 11.042 | +3.017 | 1.520 | -2.547 | 0.097 | -0.603 |
| PTO | 1.604 | -6.421 | 0.565 | -3.502 | 1.067 | +0.367 |

### Group 12 · Linear

- Linear · 模块 `self_attn.o_proj` · FX 节点 `linear_3` · `qwen3.py:69`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 8.008 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 7.566 | -0.442 | 1.06× |
| Ascend | `tl_mm_b0e1869d_kernel` | 1 | 6.897 | -1.111 | 1.16× |
| PTO | `tl_mm_ff0b3395_kernel` | 1 | 6.866 | -1.143 | 1.17× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.246 | — | 5.090 | — | 0.001 | — |
| npugraph_ex | 2.212 | -0.034 | 4.839 | -0.251 | 0.001 | 0.000 |
| Ascend | 0.000 | -2.246 | 0.000 | -5.090 | 0.000 | -0.001 |
| PTO | 2.601 | +0.355 | 5.462 | +0.372 | 0.001 | 0.000 |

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
| Eager | `aclnnAdd_AddAiCore_Add` × 2<br>`aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 10 | 30.259 | — | — |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` × 2<br>`aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnInplaceMul_MulAiCore_Mul` × 2 | 10 | 26.525 | -3.734 | 1.14× |
| Ascend | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_b11b56cf_kernel`<br>`tl_cast_cast_cast_cast_add_cast_cast_cast_c_2ff50c8d_kernel` | 2 | 7.728 | -22.531 | 3.92× |
| PTO | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_bd116b2d_kernel`<br>`tl_cast_cast_cast_cast_add_cast_cast_cast_c_9e71afdf_kernel` | 2 | 8.387 | -21.871 | 3.61× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.622 | — | 6.080 | — | 3.346 | — |
| npugraph_ex | 2.806 | +0.184 | 5.343 | -0.737 | 2.841 | -0.505 |
| Ascend | 0.681 | -1.941 | 1.273 | -4.807 | 0.000 | -3.346 |
| PTO | 2.777 | +0.155 | 1.489 | -4.591 | 1.772 | -1.574 |

### Group 14 · Linear + silu + mul

- Linear · 模块 `mlp.gate_proj` · FX 节点 `linear_4` · `qwen3.py:80`
- silu · 模块 `mlp` · FX 节点 `silu` · `qwen3.py:80`
- mul · 模块 `mlp` · FX 节点 `mul_8` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3`<br>`aclnnSilu_SiluAiCore_Swish`<br>`aclnnMul_MulAiCore_Mul` | 3 | 14.424 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3`<br>`aclnnSilu_SiluAiCore_Swish`<br>`aclnnInplaceMul_MulAiCore_Mul` | 3 | 13.013 | -1.410 | 1.11× |
| Ascend | `tl_mm_1ce5ad41_kernel`<br>`tl_cast_cast_neg_exp_add_div_cast_cast_cast_6560235c_kernel` | 2 | 11.965 | -2.459 | 1.21× |
| PTO | `tl_mm_781bfb8b_kernel`<br>`tl_cast_cast_neg_exp_add_div_cast_cast_cast_bb9560d5_kernel` | 2 | 12.217 | -2.206 | 1.18× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.422 | — | 4.174 | — | 0.001 | — |
| npugraph_ex | 2.431 | +0.008 | 3.809 | -0.364 | 0.001 | 0.000 |
| Ascend | 0.028 | -2.394 | 0.021 | -4.152 | 0.000 | -0.001 |
| PTO | 2.994 | +0.572 | 5.100 | +0.926 | 0.001 | 0.000 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.250 | — | 1.490 | — | 1.008 | — |
| npugraph_ex | 1.288 | +0.038 | 1.592 | +0.102 | 0.730 | -0.278 |
| Ascend | 0.273 | -0.978 | 1.723 | +0.234 | 0.000 | -1.008 |
| PTO | 2.925 | +1.675 | 2.081 | +0.591 | 2.570 | +1.562 |

### Group 15 · Linear

- Linear · 模块 `mlp.up_proj` · FX 节点 `linear_5` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 7.704 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 7.504 | -0.199 | 1.03× |
| Ascend | `tl_mm_1ce5ad41_kernel` | 1 | 5.688 | -2.015 | 1.35× |
| PTO | `tl_mm_781bfb8b_kernel` | 1 | 5.735 | -1.969 | 1.34× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.428 | — | 3.822 | — | 0.001 | — |
| npugraph_ex | 2.471 | +0.042 | 3.801 | -0.021 | 0.001 | 0.000 |
| Ascend | 0.000 | -2.428 | 0.000 | -3.822 | 0.000 | -0.001 |
| PTO | 2.840 | +0.412 | 3.943 | +0.120 | 0.001 | 0.000 |

### Group 16 · Linear

- Linear · 模块 `mlp.down_proj` · FX 节点 `linear_6` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 9.840 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 9.395 | -0.444 | 1.05× |
| Ascend | `tl_mm_d0f45704_kernel` | 1 | 10.923 | +1.083 | 0.90× |
| PTO | `tl_mm_58806232_kernel` | 1 | 10.967 | +1.127 | 0.90× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 3.308 | — | 6.894 | — | 0.001 | — |
| npugraph_ex | 3.269 | -0.039 | 6.475 | -0.419 | 0.001 | 0.000 |
| Ascend | 0.076 | -3.232 | 0.076 | -6.818 | 0.000 | -0.001 |
| PTO | 3.735 | +0.426 | 9.635 | +2.741 | 0.001 | 0.000 |
