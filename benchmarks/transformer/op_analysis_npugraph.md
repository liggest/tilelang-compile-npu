# 算子组与流水线分析 · transformer · ACLGraph

[ACLGraph 性能报告](report_npugraph.md) · [算子分析表格](op_table_npugraph.md)

本次数据在 4 号卡上采集。Triton-Ascend 未通过录图或精度校验，错误见主报告。

主报告和诊断各采集 20 次 forward，kernel 名称、核类型和 Block 数逐条一致。分组耗时和流水线数据来自诊断采集。

补采的 FX 节点映射经逐次核对后用于分组。TileLang 直接生成所需的注意力输出布局，因此将注意力与后续转置和 reshape 或 flatten 放在同一组比较。

耗时单位为 µs。加速比 = Eager 耗时 / 后端耗时，Δ = 后端 − Eager。图输入拷贝计入总耗时，单独列出。各流水线可并行，耗时不能直接相加。— 表示不适用或基准项。

## transformer/clip-vit-b32

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 主报告任务数 | 主报告耗时 (µs) | 主报告加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 18 | 105.818 | 1.00× | 18 | 111.284 | 1.00× | 一致 |
| npugraph_ex | 18 | 99.232 | 1.07× | 18 | 105.160 | 1.06× | 一致 |
| Ascend | 12 | 82.021 | 1.29× | 12 | 86.866 | 1.28× | 一致 |
| PTO | 12 | 81.989 | 1.29× | 12 | 87.819 | 1.27× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 360/360 | 100.0% | ok |
| npugraph_ex | 360/360 | 100.0% | ok |
| Ascend | 240/240 | 100.0% | ok |
| PTO | 240/240 | 100.0% | ok |

- Ascend · 图输入拷贝 5.464 µs/次，计入总耗时，单独统计。
- PTO · 图输入拷贝 5.114 µs/次，计入总耗时，单独统计。

### Group 01 · layer_norm

- layer_norm · 模块 `norm1` · FX 节点 `x` · `clip.py:28`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 1 | 5.258 | — | — |
| npugraph_ex | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 1 | 5.747 | +0.488 | 0.92× |
| Ascend | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_51b31d04_kernel` | 1 | 2.702 | -2.556 | 1.95× |
| PTO | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_f793dcf6_kernel` | 1 | 2.683 | -2.576 | 1.96× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.424 | — | 0.992 | — | 1.675 | — | 2.693 | — |
| npugraph_ex | 0.515 | +0.091 | 1.514 | +0.522 | 1.648 | -0.027 | 1.980 | -0.712 |
| Ascend | 0.894 | +0.470 | 0.241 | -0.751 | 0.445 | -1.230 | 0.176 | -2.517 |
| PTO | 0.872 | +0.448 | 0.237 | -0.755 | 0.451 | -1.225 | 0.185 | -2.508 |

### Group 02 · Linear

- Linear · 模块 `query` · FX 节点 `linear` · `clip.py:30`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.176 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.979 | -0.197 | 1.03× |
| Ascend | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.132 | -0.045 | 1.01× |
| PTO | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.126 | -0.050 | 1.01× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.087 | — | 5.273 | — | 0.853 | — | 2.549 | — | 0.001 | — | 1.644 | — |
| npugraph_ex | 4.044 | -0.043 | 4.896 | -0.377 | 0.844 | -0.009 | 2.140 | -0.409 | 0.001 | 0.000 | 1.269 | -0.375 |
| Ascend | 4.006 | -0.081 | 5.057 | -0.216 | 0.836 | -0.017 | 2.698 | +0.149 | 0.001 | 0.000 | 1.258 | -0.385 |
| PTO | 4.029 | -0.058 | 5.038 | -0.235 | 0.841 | -0.012 | 2.610 | +0.061 | 0.001 | 0.000 | 1.267 | -0.377 |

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
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.038 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.570 | -0.468 | 1.07× |
| Ascend | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.546 | -0.492 | 1.08× |
| PTO | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.585 | -0.453 | 1.07× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.112 | — | 5.106 | — | 0.858 | — | 2.163 | — | 0.001 | — | 1.673 | — |
| npugraph_ex | 4.076 | -0.036 | 4.949 | -0.157 | 0.850 | -0.008 | 1.971 | -0.193 | 0.001 | 0.000 | 1.357 | -0.316 |
| Ascend | 4.064 | -0.048 | 4.930 | -0.176 | 0.848 | -0.010 | 1.978 | -0.185 | 0.001 | 0.000 | 1.357 | -0.316 |
| PTO | 4.079 | -0.032 | 4.963 | -0.143 | 0.851 | -0.007 | 1.990 | -0.173 | 0.001 | 0.000 | 1.362 | -0.310 |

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
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.037 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.566 | -0.471 | 1.07× |
| Ascend | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.599 | -0.438 | 1.07× |
| PTO | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.583 | -0.454 | 1.07× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.106 | — | 5.114 | — | 0.857 | — | 2.173 | — | 0.001 | — | 1.662 | — |
| npugraph_ex | 4.081 | -0.025 | 4.942 | -0.172 | 0.851 | -0.005 | 1.937 | -0.236 | 0.001 | 0.000 | 1.364 | -0.298 |
| Ascend | 4.086 | -0.020 | 4.955 | -0.160 | 0.852 | -0.004 | 1.955 | -0.218 | 0.001 | 0.000 | 1.376 | -0.286 |
| PTO | 4.077 | -0.029 | 4.963 | -0.151 | 0.851 | -0.006 | 2.004 | -0.169 | 0.001 | 0.000 | 1.364 | -0.298 |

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
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 5 | 22.249 | — | — |
| npugraph_ex | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 5 | 19.715 | -2.534 | 1.13× |
| Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 1 | 5.877 | -16.372 | 3.79× |
| PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 1 | 5.886 | -16.363 | 3.78× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.405 | — | 0.149 | — | 0.216 | — | 0.576 | — | 0.001 | — | 3.408 | — |
| npugraph_ex | 1.356 | -0.049 | 0.144 | -0.005 | 0.209 | -0.007 | 0.562 | -0.014 | 0.001 | 0.000 | 3.225 | -0.183 |
| Ascend | 1.339 | -0.065 | 0.142 | -0.007 | 0.206 | -0.010 | 0.456 | -0.120 | 0.001 | 0.000 | 3.145 | -0.264 |
| PTO | 1.346 | -0.058 | 0.143 | -0.006 | 0.207 | -0.009 | 0.467 | -0.109 | 0.001 | 0.000 | 3.154 | -0.254 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 3.446 | — | 4.230 | — | 0.536 | — | 10.559 | — |
| npugraph_ex | 3.355 | -0.092 | 2.625 | -1.605 | 0.660 | +0.125 | 9.193 | -1.366 |
| Ascend | 0.273 | -3.174 | 0.166 | -4.064 | 0.645 | +0.110 | 3.207 | -7.352 |
| PTO | 0.274 | -3.172 | 0.163 | -4.068 | 0.642 | +0.107 | 3.203 | -7.356 |

### Group 12 · Linear + add + layer_norm + Linear + add

- Linear · 模块 `output` · FX 节点 `linear_3` · `clip.py:34`
- add · FX 节点 `residual` · `clip.py:34` · `residual = tokens + self.output(context.transpose(1, 2).reshape(tokens.shape))`
- layer_norm · 模块 `norm2` · FX 节点 `layer_norm_1` · `clip.py:35`
- Linear · 模块 `fc2` · FX 节点 `linear_5` · `clip.py:36`
- add · FX 节点 `add_1` · `clip.py:36` · `return residual + self.fc2(quick_gelu(hidden))`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` × 2<br>`aclnnAdd_AddAiCore_Add` × 2<br>`aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5 | 36.167 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` × 2<br>`aclnnAdd_AddAiCore_Add` × 2<br>`aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5 | 34.759 | -1.408 | 1.04× |
| Ascend | `aclnnMm_MatMulV3Common_MatMulV3` × 2<br>`tl_add_add_sum_div_add_add_sub_square_sum_a_98a2b272_kernel`<br>`tl_add_add_add_add_f44e63c6_kernel` | 4 | 30.878 | -5.289 | 1.17× |
| PTO | `aclnnMm_MatMulV3Common_MatMulV3` × 2<br>`tl_add_add_sum_div_add_add_sub_square_sum_a_8917ced8_kernel`<br>`tl_add_add_add_add_0db21bab_kernel` | 4 | 31.711 | -4.456 | 1.14× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 19.469 | — | 21.664 | — | 4.123 | — | 14.409 | — | 0.002 | — | 4.559 | — |
| npugraph_ex | 19.415 | -0.054 | 21.195 | -0.469 | 4.111 | -0.011 | 12.863 | -1.546 | 0.002 | 0.000 | 3.946 | -0.612 |
| Ascend | 19.426 | -0.043 | 21.201 | -0.463 | 4.107 | -0.016 | 14.816 | +0.407 | 0.002 | 0.000 | 3.961 | -0.597 |
| PTO | 19.438 | -0.031 | 21.219 | -0.445 | 4.109 | -0.013 | 14.705 | +0.296 | 0.002 | 0.000 | 3.959 | -0.600 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.740 | — | 2.530 | — | 3.071 | — | 4.543 | — |
| npugraph_ex | 1.016 | +0.276 | 2.635 | +0.104 | 2.538 | -0.532 | 3.122 | -1.421 |
| Ascend | 0.940 | +0.199 | 1.033 | -1.498 | 0.960 | -2.111 | 0.416 | -4.127 |
| PTO | 1.828 | +1.088 | 1.043 | -1.487 | 0.980 | -2.091 | 0.398 | -4.145 |

### Group 13 · Linear + mul + Sigmoid + mul

- Linear · 模块 `fc1` · FX 节点 `hidden` · `clip.py:35`
- mul · FX 节点 `mul` · `pointwise.py:23` · `return x * torch.sigmoid(1.702 * x)`
- Sigmoid · FX 节点 `sigmoid` · `pointwise.py:23` · `return x * torch.sigmoid(1.702 * x)`
- mul · FX 节点 `mul_1` · `pointwise.py:23` · `return x * torch.sigmoid(1.702 * x)`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnMuls_MulAiCore_Mul`<br>`aclnnSigmoid_SigmoidAiCore_Sigmoid`<br>`aclnnMul_MulAiCore_Mul` | 4 | 26.358 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnMuls_MulAiCore_Mul`<br>`aclnnInplaceSigmoid_SigmoidAiCore_Sigmoid`<br>`aclnnInplaceMul_MulAiCore_Mul` | 4 | 24.824 | -1.534 | 1.06× |
| Ascend | `aclnnMm_MatMulV3Common_MatMulV3`<br>`tl_add_add_mul_sigmoid_mul_7511f1f5_kernel` | 2 | 21.668 | -4.690 | 1.22× |
| PTO | `aclnnMm_MatMulV3Common_MatMulV3`<br>`tl_add_add_mul_sigmoid_mul_d2b43faa_kernel` | 2 | 22.131 | -4.227 | 1.19× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 13.518 | — | 11.537 | — | 1.614 | — | 3.878 | — | 0.001 | — | 2.290 | — |
| npugraph_ex | 13.480 | -0.038 | 11.537 | 0.000 | 1.604 | -0.010 | 3.505 | -0.374 | 0.001 | 0.000 | 1.925 | -0.365 |
| Ascend | 13.478 | -0.039 | 11.511 | -0.025 | 1.589 | -0.026 | 3.882 | +0.004 | 0.001 | 0.000 | 1.905 | -0.385 |
| PTO | 13.490 | -0.027 | 11.547 | +0.011 | 1.599 | -0.015 | 4.022 | +0.144 | 0.001 | 0.000 | 1.900 | -0.390 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.941 | — | 2.484 | — | 1.232 | — | 3.562 | — |
| npugraph_ex | 0.993 | +0.052 | 2.275 | -0.209 | 1.193 | -0.039 | 2.162 | -1.400 |
| Ascend | 1.641 | +0.700 | 0.966 | -1.518 | 1.280 | +0.048 | 0.290 | -3.272 |
| PTO | 1.492 | +0.551 | 0.960 | -1.524 | 1.182 | -0.050 | 0.235 | -3.327 |

## transformer/qwen3-0_6b-prefill

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 主报告任务数 | 主报告耗时 (µs) | 主报告加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 43 | 333.285 | 1.00× | 43 | 344.748 | 1.00× | 一致 |
| npugraph_ex | 45 | 328.679 | 1.01× | 45 | 341.977 | 1.01× | 一致 |
| Ascend | 19 | 264.199 | 1.26× | 19 | 273.933 | 1.26× | 一致 |
| PTO | 19 | 267.446 | 1.25× | 19 | 270.943 | 1.27× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 860/860 | 100.0% | ok |
| npugraph_ex | 900/900 | 100.0% | ok |
| Ascend | 380/380 | 100.0% | ok |
| PTO | 380/380 | 100.0% | ok |

- npugraph_ex · 图输入拷贝 11.242 µs/次，计入总耗时，单独统计。
- Ascend · 图输入拷贝 11.634 µs/次，计入总耗时，单独统计。
- PTO · 图输入拷贝 12.075 µs/次，计入总耗时，单独统计。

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
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 6 | 17.350 | — | — |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul`<br>`aclnnInplaceMul_MulAiCore_Mul` | 6 | 15.842 | -1.508 | 1.10× |
| Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_a9e829fa_kernel` | 1 | 3.837 | -13.513 | 4.52× |
| PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_aee30219_kernel` | 1 | 4.407 | -12.943 | 3.94× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.210 | — | 4.240 | — | 1.409 | — | 6.968 | — |
| npugraph_ex | 1.367 | +0.157 | 3.539 | -0.700 | 1.216 | -0.194 | 4.739 | -2.229 |
| Ascend | 1.000 | -0.210 | 0.821 | -3.419 | 0.920 | -0.489 | 0.260 | -6.708 |
| PTO | 1.373 | +0.163 | 0.865 | -3.375 | 0.880 | -0.529 | 0.242 | -6.726 |

### Group 03 · to

- to · 模块 `input_layernorm` · FX 节点 `to` · `qwen3.py:44`

无设备任务。

### Group 04 · Linear

- Linear · 模块 `self_attn.q_proj` · FX 节点 `linear` · `qwen3.py:59`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 29.415 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 29.536 | +0.121 | 1.00× |
| Ascend | `tl_mm_977d9a89_kernel` | 1 | 28.915 | -0.500 | 1.02× |
| PTO | `tl_mm_03450305_kernel` | 1 | 28.793 | -0.622 | 1.02× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 25.603 | — | 16.685 | — | 2.358 | — | 8.296 | — | 0.001 | — | 2.353 | — |
| npugraph_ex | 25.540 | -0.063 | 16.641 | -0.045 | 2.352 | -0.006 | 7.913 | -0.383 | 0.001 | 0.000 | 1.959 | -0.395 |
| Ascend | 25.555 | -0.048 | 1.219 | -15.467 | 3.618 | +1.260 | 16.073 | +7.777 | 0.001 | 0.000 | 0.724 | -1.629 |
| PTO | 25.587 | -0.016 | 1.223 | -15.463 | 3.597 | +1.239 | 16.290 | +7.994 | 0.001 | 0.000 | 0.919 | -1.434 |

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
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 7 | 23.508 | — | — |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnInplaceMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 7 | 20.053 | -3.454 | 1.17× |
| Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_667a503a_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 9.247 | -14.261 | 2.54× |
| PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_531db6e8_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 7.974 | -15.534 | 2.95× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.005 | — | 6.820 | — | 2.621 | — | 9.411 | — |
| npugraph_ex | 2.084 | +0.079 | 5.864 | -0.956 | 2.244 | -0.376 | 6.087 | -3.324 |
| Ascend | 1.914 | -0.091 | 2.076 | -4.744 | 0.935 | -1.686 | 1.535 | -7.876 |
| PTO | 1.607 | -0.398 | 1.957 | -4.863 | 0.900 | -1.720 | 1.407 | -8.004 |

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
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 16.625 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 16.269 | -0.356 | 1.02× |
| Ascend | `tl_mm_77b52018_kernel` | 1 | 15.588 | -1.037 | 1.07× |
| PTO | `tl_mm_f9a2fe57_kernel` | 1 | 15.282 | -1.343 | 1.09× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 13.019 | — | 8.409 | — | 1.734 | — | 5.413 | — | 0.001 | — | 2.130 | — |
| npugraph_ex | 12.943 | -0.076 | 8.432 | +0.023 | 1.724 | -0.010 | 5.075 | -0.338 | 0.001 | 0.000 | 1.871 | -0.259 |
| Ascend | 13.148 | +0.129 | 0.643 | -7.766 | 1.878 | +0.144 | 7.873 | +2.459 | 0.001 | 0.000 | 0.456 | -1.674 |
| PTO | 13.017 | -0.002 | 0.634 | -7.775 | 1.880 | +0.146 | 8.779 | +3.366 | 0.001 | 0.000 | 0.452 | -1.677 |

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
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 7 | 20.704 | — | — |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnInplaceMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 7 | 18.249 | -2.454 | 1.13× |
| Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_122407d0_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 7.788 | -12.916 | 2.66× |
| PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_a78e1db8_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 6.333 | -14.371 | 3.27× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.606 | — | 6.994 | — | 2.375 | — | 8.764 | — |
| npugraph_ex | 1.663 | +0.057 | 6.368 | -0.625 | 2.292 | -0.083 | 6.851 | -1.913 |
| Ascend | 1.471 | -0.135 | 1.687 | -5.307 | 0.775 | -1.600 | 1.963 | -6.801 |
| PTO | 1.133 | -0.472 | 1.497 | -5.496 | 0.754 | -1.621 | 1.587 | -7.177 |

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
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 16.766 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 16.429 | -0.337 | 1.02× |
| Ascend | `tl_mm_77b52018_kernel` | 1 | 14.904 | -1.862 | 1.12× |
| PTO | `tl_mm_f9a2fe57_kernel` | 1 | 14.778 | -1.988 | 1.13× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 13.054 | — | 8.425 | — | 1.739 | — | 5.451 | — | 0.001 | — | 2.195 | — |
| npugraph_ex | 13.038 | -0.016 | 8.406 | -0.019 | 1.737 | -0.002 | 5.149 | -0.301 | 0.001 | 0.000 | 2.010 | -0.186 |
| Ascend | 12.990 | -0.064 | 0.509 | -7.916 | 1.858 | +0.119 | 8.353 | +2.902 | 0.001 | 0.000 | 0.646 | -1.549 |
| PTO | 12.958 | -0.096 | 0.516 | -7.909 | 1.861 | +0.122 | 8.613 | +3.163 | 0.001 | 0.000 | 0.534 | -1.661 |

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
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 6 | 39.949 | — | — |
| npugraph_ex | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 6 | 37.717 | -2.232 | 1.06× |
| Ascend | `tl_logical_not_07b7d0af_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 20.701 | -19.247 | 1.93× |
| PTO | `tl_logical_not_160190b7_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 20.481 | -19.467 | 1.95× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 10.858 | — | 0.405 | — | 0.812 | — | 1.563 | — | 0.001 | — | 3.520 | — |
| npugraph_ex | 10.663 | -0.194 | 0.398 | -0.007 | 0.797 | -0.014 | 1.535 | -0.029 | 0.001 | 0.000 | 3.429 | -0.091 |
| Ascend | 10.894 | +0.036 | 0.406 | +0.001 | 0.797 | -0.015 | 1.817 | +0.254 | 0.001 | 0.000 | 3.548 | +0.028 |
| PTO | 10.835 | -0.022 | 0.404 | -0.001 | 0.795 | -0.017 | 1.775 | +0.211 | 0.001 | 0.000 | 3.570 | +0.050 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 8.006 | — | 4.350 | — | 1.113 | — | 12.575 | — |
| npugraph_ex | 7.943 | -0.063 | 3.448 | -0.903 | 1.157 | +0.043 | 11.460 | -1.115 |
| Ascend | 1.088 | -6.918 | 0.868 | -3.482 | 1.453 | +0.340 | 5.281 | -7.294 |
| PTO | 1.137 | -6.868 | 0.802 | -3.548 | 1.440 | +0.326 | 5.365 | -7.210 |

### Group 18 · Linear

- Linear · 模块 `self_attn.o_proj` · FX 节点 `linear_3` · `qwen3.py:69`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 29.245 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 29.287 | +0.041 | 1.00× |
| Ascend | `tl_mm_20367e4f_kernel` | 1 | 27.624 | -1.622 | 1.06× |
| PTO | `tl_mm_515a7b0c_kernel` | 1 | 27.713 | -1.532 | 1.06× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 25.419 | — | 16.725 | — | 3.406 | — | 10.653 | — | 0.001 | — | 3.044 | — |
| npugraph_ex | 25.445 | +0.026 | 16.787 | +0.062 | 3.409 | +0.004 | 10.365 | -0.287 | 0.001 | 0.000 | 2.741 | -0.303 |
| Ascend | 25.544 | +0.125 | 0.553 | -16.172 | 3.561 | +0.155 | 17.692 | +7.040 | 0.001 | 0.000 | 0.624 | -2.420 |
| PTO | 25.523 | +0.104 | 0.583 | -16.142 | 3.574 | +0.168 | 18.595 | +7.943 | 0.001 | 0.000 | 0.801 | -2.242 |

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
| Eager | `aclnnAdd_AddAiCore_Add` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 8 | 23.184 | — | — |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul`<br>`aclnnInplaceMul_MulAiCore_Mul` | 8 | 19.834 | -3.350 | 1.17× |
| Ascend | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_66060d4c_kernel`<br>`tl_add_add_7b425360_kernel` | 2 | 9.219 | -13.965 | 2.51× |
| PTO | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_0a66146d_kernel`<br>`tl_add_add_76f73f02_kernel` | 2 | 9.257 | -13.927 | 2.50× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.523 | — | 6.031 | — | 2.962 | — | 8.638 | — |
| npugraph_ex | 1.592 | +0.070 | 5.454 | -0.577 | 2.272 | -0.690 | 6.052 | -2.586 |
| Ascend | 2.011 | +0.488 | 2.060 | -3.972 | 2.013 | -0.948 | 0.632 | -8.006 |
| PTO | 2.027 | +0.505 | 1.895 | -4.137 | 1.922 | -1.040 | 0.940 | -7.698 |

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
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3`<br>`aclnnSilu_SiluAiCore_Swish`<br>`aclnnMul_MulAiCore_Mul` | 3 | 47.431 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3`<br>`aclnnSilu_SiluAiCore_Swish`<br>`aclnnInplaceMul_MulAiCore_Mul` | 3 | 46.965 | -0.467 | 1.01× |
| Ascend | `tl_mm_18f4130e_kernel`<br>`tl_neg_exp_add_div_mul_6634622e_kernel` | 2 | 45.148 | -2.284 | 1.05× |
| PTO | `tl_mm_4dd1757b_kernel`<br>`tl_neg_exp_add_div_mul_ad976726_kernel` | 2 | 44.430 | -3.002 | 1.07× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 35.776 | — | 23.254 | — | 2.682 | — | 9.506 | — | 0.001 | — | 2.352 | — |
| npugraph_ex | 35.551 | -0.224 | 23.122 | -0.132 | 2.665 | -0.017 | 8.771 | -0.736 | 0.001 | 0.000 | 2.004 | -0.348 |
| Ascend | 35.958 | +0.183 | 1.621 | -21.634 | 4.230 | +1.549 | 18.065 | +8.559 | 0.001 | 0.000 | 0.628 | -1.725 |
| PTO | 35.856 | +0.080 | 1.463 | -21.791 | 4.218 | +1.536 | 19.324 | +9.818 | 0.001 | 0.000 | 0.862 | -1.491 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.819 | — | 2.432 | — | 1.369 | — | 1.630 | — |
| npugraph_ex | 0.829 | +0.010 | 2.548 | +0.116 | 1.041 | -0.327 | 0.798 | -0.832 |
| Ascend | 2.657 | +1.838 | 2.239 | -0.193 | 2.335 | +0.966 | 0.575 | -1.055 |
| PTO | 2.452 | +1.633 | 2.197 | -0.235 | 2.193 | +0.824 | 0.551 | -1.079 |

### Group 23 · Linear

- Linear · 模块 `mlp.up_proj` · FX 节点 `linear_5` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 39.358 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 39.219 | -0.139 | 1.00× |
| Ascend | `tl_mm_18f4130e_kernel` | 1 | 38.719 | -0.639 | 1.02× |
| PTO | `tl_mm_4dd1757b_kernel` | 1 | 39.184 | -0.173 | 1.00× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 35.531 | — | 22.871 | — | 2.663 | — | 8.721 | — | 0.001 | — | 2.289 | — |
| npugraph_ex | 35.523 | -0.008 | 23.009 | +0.138 | 2.663 | -0.001 | 8.433 | -0.288 | 0.001 | 0.000 | 2.103 | -0.186 |
| Ascend | 35.792 | +0.261 | 1.371 | -21.501 | 4.228 | +1.564 | 16.533 | +7.812 | 0.001 | 0.000 | 0.746 | -1.543 |
| PTO | 35.927 | +0.396 | 1.612 | -21.260 | 4.229 | +1.566 | 16.348 | +7.627 | 0.001 | 0.000 | 0.971 | -1.318 |

### Group 24 · Linear

- Linear · 模块 `mlp.down_proj` · FX 节点 `linear_6` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 41.214 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 41.335 | +0.122 | 1.00× |
| Ascend | `tl_mm_d0dcf733_kernel` | 1 | 40.611 | -0.603 | 1.01× |
| PTO | `tl_mm_99057651_kernel` | 1 | 40.235 | -0.978 | 1.02× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 37.753 | — | 24.699 | — | 5.067 | — | 16.041 | — | 0.001 | — | 3.941 | — |
| npugraph_ex | 37.787 | +0.034 | 24.802 | +0.103 | 5.072 | +0.005 | 16.031 | -0.010 | 0.001 | 0.000 | 3.638 | -0.303 |
| Ascend | 37.971 | +0.217 | 0.616 | -24.083 | 5.279 | +0.212 | 29.504 | +13.463 | 0.001 | 0.000 | 0.896 | -3.045 |
| PTO | 37.941 | +0.188 | 0.633 | -24.066 | 5.324 | +0.256 | 30.204 | +14.163 | 0.001 | 0.000 | 0.997 | -2.944 |

## transformer/qwen3-0_6b-prefill-bf16

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 主报告任务数 | 主报告耗时 (µs) | 主报告加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 51 | 181.507 | 1.00× | 51 | 196.759 | 1.00× | 一致 |
| npugraph_ex | 53 | 168.946 | 1.07× | 53 | 184.288 | 1.07× | 一致 |
| Ascend | 19 | 93.655 | 1.94× | 19 | 99.390 | 1.98× | 一致 |
| PTO | 19 | 93.909 | 1.93× | 19 | 98.660 | 1.99× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 1020/1020 | 100.0% | ok |
| npugraph_ex | 1060/1060 | 100.0% | ok |
| Ascend | 380/380 | 100.0% | ok |
| PTO | 380/380 | 100.0% | ok |

- npugraph_ex · 图输入拷贝 10.207 µs/次，计入总耗时，单独统计。
- Ascend · 图输入拷贝 10.306 µs/次，计入总耗时，单独统计。
- PTO · 图输入拷贝 10.355 µs/次，计入总耗时，单独统计。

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
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 8 | 24.194 | — | — |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnInplaceMul_MulAiCore_Mul` × 2 | 8 | 21.931 | -2.263 | 1.10× |
| Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_d77ae12d_kernel` | 1 | 4.281 | -19.913 | 5.65× |
| PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_0a3fed5c_kernel` | 1 | 4.825 | -19.369 | 5.01× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.943 | — | 4.470 | — | 1.991 | — | 9.158 | — |
| npugraph_ex | 2.292 | +0.350 | 3.847 | -0.623 | 1.871 | -0.119 | 5.893 | -3.266 |
| Ascend | 1.400 | -0.543 | 0.995 | -3.475 | 0.985 | -1.005 | 0.683 | -8.475 |
| PTO | 1.792 | -0.150 | 0.775 | -3.695 | 0.933 | -1.057 | 0.709 | -8.449 |

### Group 02 · Linear

- Linear · 模块 `self_attn.q_proj` · FX 节点 `linear` · `qwen3.py:59`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 6.889 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 6.127 | -0.762 | 1.12× |
| Ascend | `tl_mm_199fd140_kernel` | 1 | 6.225 | -0.665 | 1.11× |
| PTO | `tl_mm_b4b3caac_kernel` | 1 | 6.154 | -0.735 | 1.12× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.976 | — | 4.702 | — | 1.224 | — | 4.057 | — | 0.001 | — | 1.914 | — |
| npugraph_ex | 1.923 | -0.053 | 3.961 | -0.741 | 1.191 | -0.033 | 3.469 | -0.587 | 0.001 | 0.000 | 1.411 | -0.503 |
| Ascend | 2.176 | +0.201 | 0.626 | -4.076 | 1.805 | +0.581 | 4.361 | +0.305 | 0.001 | 0.000 | 0.317 | -1.597 |
| PTO | 2.182 | +0.206 | 0.625 | -4.077 | 1.795 | +0.571 | 4.438 | +0.382 | 0.001 | 0.000 | 0.260 | -1.654 |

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
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 9 | 28.720 | — | — |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnInplaceMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 9 | 24.650 | -4.071 | 1.17× |
| Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_4031ea61_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 7.347 | -21.374 | 3.91× |
| PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_8361915e_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 7.052 | -21.668 | 4.07× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.809 | — | 6.306 | — | 2.750 | — | 11.286 | — |
| npugraph_ex | 2.961 | +0.152 | 5.479 | -0.827 | 2.253 | -0.498 | 7.601 | -3.685 |
| Ascend | 2.021 | -0.788 | 1.658 | -4.647 | 0.802 | -1.949 | 1.399 | -9.887 |
| PTO | 1.862 | -0.947 | 1.565 | -4.741 | 0.788 | -1.963 | 1.344 | -9.942 |

### Group 04 · Linear

- Linear · 模块 `self_attn.k_proj` · FX 节点 `linear_1` · `qwen3.py:60`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 5.458 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 4.913 | -0.545 | 1.11× |
| Ascend | `tl_mm_85f87b75_kernel` | 1 | 4.133 | -1.325 | 1.32× |
| PTO | `tl_mm_f5b87d94_kernel` | 1 | 4.170 | -1.287 | 1.31× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.140 | — | 3.383 | — | 0.908 | — | 2.761 | — | 0.001 | — | 1.818 | — |
| npugraph_ex | 1.129 | -0.011 | 3.140 | -0.243 | 0.900 | -0.009 | 2.517 | -0.244 | 0.001 | 0.000 | 1.516 | -0.302 |
| Ascend | 1.360 | +0.220 | 0.429 | -2.953 | 1.370 | +0.461 | 2.662 | -0.099 | 0.001 | 0.000 | 0.274 | -1.544 |
| PTO | 1.351 | +0.211 | 0.418 | -2.964 | 1.373 | +0.465 | 2.724 | -0.037 | 0.001 | 0.000 | 0.275 | -1.543 |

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
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 9 | 26.670 | — | — |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnInplaceMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 9 | 22.303 | -4.367 | 1.20× |
| Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_76821e74_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 6.682 | -19.989 | 3.99× |
| PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_9f186cbc_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 5.738 | -20.933 | 4.65× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.448 | — | 6.326 | — | 2.559 | — | 11.399 | — |
| npugraph_ex | 2.445 | -0.003 | 5.380 | -0.945 | 2.511 | -0.048 | 7.704 | -3.695 |
| Ascend | 1.648 | -0.800 | 1.478 | -4.848 | 0.568 | -1.991 | 1.650 | -9.748 |
| PTO | 1.250 | -1.199 | 1.411 | -4.915 | 0.561 | -1.998 | 1.530 | -9.869 |

### Group 06 · Linear

- Linear · 模块 `self_attn.v_proj` · FX 节点 `linear_2` · `qwen3.py:61`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 5.429 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 5.238 | -0.191 | 1.04× |
| Ascend | `tl_mm_85f87b75_kernel` | 1 | 4.155 | -1.273 | 1.31× |
| PTO | `tl_mm_f5b87d94_kernel` | 1 | 4.103 | -1.325 | 1.32× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.134 | — | 3.388 | — | 0.904 | — | 2.770 | — | 0.001 | — | 1.786 | — |
| npugraph_ex | 1.176 | +0.042 | 3.373 | -0.014 | 0.937 | +0.033 | 2.745 | -0.025 | 0.001 | 0.000 | 1.594 | -0.192 |
| Ascend | 1.378 | +0.243 | 0.398 | -2.990 | 1.419 | +0.515 | 2.846 | +0.076 | 0.001 | 0.000 | 0.444 | -1.342 |
| PTO | 1.383 | +0.249 | 0.403 | -2.985 | 1.413 | +0.509 | 2.792 | +0.022 | 0.001 | 0.000 | 0.453 | -1.333 |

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
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 6 | 31.543 | — | — |
| npugraph_ex | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 6 | 27.538 | -4.005 | 1.15× |
| Ascend | `tl_logical_not_07b7d0af_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 11.628 | -19.916 | 2.71× |
| PTO | `tl_logical_not_160190b7_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 11.041 | -20.503 | 2.86× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.063 | — | 0.574 | — | 0.504 | — | 1.079 | — | 0.002 | — | 4.879 | — |
| npugraph_ex | 1.026 | -0.037 | 0.551 | -0.022 | 0.487 | -0.017 | 1.121 | +0.042 | 0.002 | 0.000 | 4.543 | -0.336 |
| Ascend | 0.995 | -0.068 | 0.538 | -0.035 | 0.472 | -0.032 | 1.192 | +0.113 | 0.002 | 0.000 | 4.228 | -0.651 |
| PTO | 1.012 | -0.050 | 0.546 | -0.028 | 0.480 | -0.024 | 1.231 | +0.152 | 0.002 | 0.000 | 4.366 | -0.513 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 8.954 | — | 4.433 | — | 0.722 | — | 12.953 | — |
| npugraph_ex | 8.354 | -0.600 | 3.172 | -1.261 | 0.785 | +0.063 | 10.841 | -2.112 |
| Ascend | 1.732 | -7.221 | 0.671 | -3.761 | 1.192 | +0.470 | 5.088 | -7.865 |
| PTO | 1.650 | -7.304 | 0.646 | -3.786 | 1.195 | +0.473 | 4.951 | -8.002 |

### Group 12 · Linear

- Linear · 模块 `self_attn.o_proj` · FX 节点 `linear_3` · `qwen3.py:69`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 7.625 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 7.046 | -0.579 | 1.08× |
| Ascend | `tl_mm_b0e1869d_kernel` | 1 | 7.146 | -0.479 | 1.07× |
| PTO | `tl_mm_ff0b3395_kernel` | 1 | 7.050 | -0.576 | 1.08× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.240 | — | 2.606 | — | 1.783 | — | 5.002 | — | 0.001 | — | 2.334 | — |
| npugraph_ex | 2.179 | -0.062 | 2.644 | +0.038 | 1.734 | -0.049 | 4.659 | -0.344 | 0.001 | 0.000 | 1.987 | -0.347 |
| Ascend | 2.617 | +0.376 | 0.376 | -2.230 | 2.714 | +0.931 | 5.297 | +0.294 | 0.001 | 0.000 | 0.516 | -1.818 |
| PTO | 2.618 | +0.378 | 0.390 | -2.216 | 2.597 | +0.813 | 5.616 | +0.614 | 0.001 | 0.000 | 0.456 | -1.878 |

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
| Eager | `aclnnAdd_AddAiCore_Add` × 2<br>`aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 10 | 29.245 | — | — |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` × 2<br>`aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnInplaceMul_MulAiCore_Mul` × 2 | 10 | 25.186 | -4.059 | 1.16× |
| Ascend | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_b11b56cf_kernel`<br>`tl_cast_cast_cast_cast_add_cast_cast_cast_c_2ff50c8d_kernel` | 2 | 7.614 | -21.631 | 3.84× |
| PTO | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_bd116b2d_kernel`<br>`tl_cast_cast_cast_cast_add_cast_cast_cast_c_9e71afdf_kernel` | 2 | 9.321 | -19.924 | 3.14× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.659 | — | 6.170 | — | 3.459 | — | 10.632 | — |
| npugraph_ex | 2.906 | +0.246 | 5.564 | -0.605 | 2.963 | -0.496 | 6.959 | -3.673 |
| Ascend | 2.048 | -0.611 | 1.783 | -4.386 | 1.783 | -1.676 | 0.970 | -9.662 |
| PTO | 3.365 | +0.705 | 1.553 | -4.617 | 1.851 | -1.607 | 1.003 | -9.628 |

### Group 14 · Linear + silu + mul

- Linear · 模块 `mlp.gate_proj` · FX 节点 `linear_4` · `qwen3.py:80`
- silu · 模块 `mlp` · FX 节点 `silu` · `qwen3.py:80`
- mul · 模块 `mlp` · FX 节点 `mul_8` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3`<br>`aclnnSilu_SiluAiCore_Swish`<br>`aclnnMul_MulAiCore_Mul` | 3 | 14.226 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3`<br>`aclnnSilu_SiluAiCore_Swish`<br>`aclnnInplaceMul_MulAiCore_Mul` | 3 | 12.903 | -1.322 | 1.10× |
| Ascend | `tl_mm_1ce5ad41_kernel`<br>`tl_cast_cast_neg_exp_add_div_cast_cast_cast_6560235c_kernel` | 2 | 13.029 | -1.197 | 1.09× |
| PTO | `tl_mm_781bfb8b_kernel`<br>`tl_cast_cast_neg_exp_add_div_cast_cast_cast_bb9560d5_kernel` | 2 | 12.037 | -2.189 | 1.18× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.423 | — | 3.055 | — | 1.633 | — | 4.227 | — | 0.001 | — | 2.004 | — |
| npugraph_ex | 2.418 | -0.006 | 3.010 | -0.045 | 1.627 | -0.007 | 3.903 | -0.323 | 0.001 | 0.000 | 1.634 | -0.370 |
| Ascend | 2.903 | +0.480 | 0.712 | -2.343 | 2.288 | +0.655 | 4.447 | +0.220 | 0.001 | 0.000 | 0.339 | -1.665 |
| PTO | 2.891 | +0.467 | 0.721 | -2.335 | 2.240 | +0.607 | 4.717 | +0.490 | 0.001 | 0.000 | 0.267 | -1.737 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.252 | — | 1.518 | — | 1.043 | — | 1.682 | — |
| npugraph_ex | 1.288 | +0.036 | 1.641 | +0.123 | 0.738 | -0.305 | 0.757 | -0.925 |
| Ascend | 3.174 | +1.922 | 2.161 | +0.643 | 2.742 | +1.699 | 0.427 | -1.255 |
| PTO | 2.933 | +1.681 | 2.130 | +0.613 | 2.606 | +1.563 | 0.357 | -1.325 |

### Group 15 · Linear

- Linear · 模块 `mlp.up_proj` · FX 节点 `linear_5` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 7.509 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 7.187 | -0.322 | 1.04× |
| Ascend | `tl_mm_1ce5ad41_kernel` | 1 | 5.712 | -1.798 | 1.31× |
| PTO | `tl_mm_781bfb8b_kernel` | 1 | 5.747 | -1.762 | 1.31× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.429 | — | 2.975 | — | 1.640 | — | 3.923 | — | 0.001 | — | 2.012 | — |
| npugraph_ex | 2.444 | +0.015 | 3.065 | +0.090 | 1.647 | +0.007 | 3.737 | -0.186 | 0.001 | 0.000 | 1.782 | -0.230 |
| Ascend | 2.818 | +0.388 | 0.736 | -2.238 | 2.414 | +0.775 | 3.834 | -0.089 | 0.001 | 0.000 | 0.467 | -1.545 |
| PTO | 2.882 | +0.453 | 0.750 | -2.225 | 2.484 | +0.845 | 3.883 | -0.040 | 0.001 | 0.000 | 0.430 | -1.582 |

### Group 16 · Linear

- Linear · 模块 `mlp.down_proj` · FX 节点 `linear_6` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 9.250 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 9.058 | -0.192 | 1.02× |
| Ascend | `tl_mm_d0f45704_kernel` | 1 | 11.132 | +1.882 | 0.83× |
| PTO | `tl_mm_58806232_kernel` | 1 | 11.068 | +1.818 | 0.84× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 3.273 | — | 2.475 | — | 2.604 | — | 6.628 | — | 0.001 | — | 2.790 | — |
| npugraph_ex | 3.244 | -0.029 | 2.539 | +0.064 | 2.581 | -0.023 | 6.462 | -0.166 | 0.001 | 0.000 | 2.321 | -0.469 |
| Ascend | 3.711 | +0.437 | 0.383 | -2.092 | 3.778 | +1.173 | 9.647 | +3.019 | 0.001 | 0.000 | 0.583 | -2.207 |
| PTO | 3.664 | +0.390 | 0.395 | -2.079 | 3.705 | +1.100 | 9.699 | +3.072 | 0.001 | 0.000 | 0.528 | -2.262 |
