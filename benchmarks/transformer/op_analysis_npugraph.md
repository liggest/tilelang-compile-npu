# 算子组与流水线分析 · transformer · ACLGraph

[ACLGraph性能报告](report_npugraph.md) · [算子分析表格](op_table_npugraph.md)

本次在 0 号卡运行 `aa9117f`，开启 ACLGraph。分组仅列通过校验的后端，Triton-Ascend 的录图和精度问题见主报告。

主报告和诊断各采集 20 次 forward，kernel 名称、核类型和 Block 数逐条一致。分组耗时和流水线数据来自诊断采集。诊断时跟踪 FX 节点替换和原生注意力调用，按同一组原始算子比较各后端。

Qwen3 的 Q、K 分别成组，每组包含按 head 的 RMSNorm 和 RoPE。两种精度下，TileLang Ascend 和 PTO 在每组都只执行一个 kernel。图输入拷贝单独列出，计入总耗时。

耗时单位为 µs。加速比 = 同轮采集的 Eager 耗时 / 后端耗时，Δ = 后端 − Eager。流水线可并行，耗时不能直接相加。— 表示不适用或基准项，N/A 表示无可比较的基准或缺少数据。

## transformer/clip-vit-b32

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 主报告任务数 | 主报告耗时 (µs) | 主报告加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 18 | 105.971 | 1.00× | 18 | 111.403 | 1.00× | 一致 |
| npugraph_ex | 18 | 99.759 | 1.06× | 18 | 105.166 | 1.06× | 一致 |
| Ascend | 12 | 76.622 | 1.38× | 12 | 80.568 | 1.38× | 一致 |
| PTO | 12 | 76.523 | 1.38× | 12 | 80.043 | 1.39× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 360/360 | 100.0% | ok |
| npugraph_ex | 360/360 | 100.0% | ok |
| Ascend | 240/240 | 100.0% | ok |
| PTO | 240/240 | 100.0% | ok |

- Ascend · 图输入拷贝 5.315 µs/次，计入总耗时，单独统计。
- PTO · 图输入拷贝 5.200 µs/次，计入总耗时，单独统计。

### Group 01 · layer_norm

- layer_norm · 模块 `norm1` · FX 节点 `x` · `clip.py:28`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 1 | 5.240 | — | — |
| npugraph_ex | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 1 | 5.678 | +0.439 | 0.92× |
| Ascend | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_51b31d04_kernel` | 1 | 2.701 | -2.538 | 1.94× |
| PTO | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_f793dcf6_kernel` | 1 | 2.741 | -2.499 | 1.91× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.437 | — | 1.025 | — | 1.619 | — | 2.695 | — |
| npugraph_ex | 0.547 | +0.109 | 1.498 | +0.473 | 1.592 | -0.027 | 1.977 | -0.718 |
| Ascend | 0.875 | +0.438 | 0.243 | -0.781 | 0.455 | -1.164 | 0.181 | -2.513 |
| PTO | 0.880 | +0.443 | 0.240 | -0.785 | 0.458 | -1.161 | 0.184 | -2.511 |

### Group 02 · Linear

- Linear · 模块 `query` · FX 节点 `linear` · `clip.py:30`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.166 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.994 | -0.172 | 1.02× |
| Ascend | `tl_addmm_2b353518_kernel` | 1 | 6.380 | -0.787 | 1.12× |
| PTO | `tl_addmm_ea7eb78a_kernel` | 1 | 6.392 | -0.775 | 1.12× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.071 | — | 5.252 | — | 0.849 | — | 2.556 | — | 0.001 | — | 1.637 | — |
| npugraph_ex | 4.055 | -0.016 | 4.905 | -0.347 | 0.846 | -0.003 | 2.144 | -0.413 | 0.001 | 0.000 | 1.273 | -0.364 |
| Ascend | 4.290 | +0.219 | 0.052 | -5.200 | 1.392 | +0.543 | 4.415 | +1.859 | 0.001 | 0.000 | 0.505 | -1.132 |
| PTO | 4.275 | +0.203 | 0.052 | -5.200 | 1.392 | +0.543 | 4.401 | +1.845 | 0.001 | 0.000 | 0.498 | -1.140 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | — | — | — | — | — | — | — | — |
| npugraph_ex | — | — | — | — | — | — | — | — |
| Ascend | 0.055 | N/A | 0.096 | N/A | 0.183 | N/A | 0.311 | N/A |
| PTO | 0.041 | N/A | 0.098 | N/A | 0.184 | N/A | 0.313 | N/A |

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
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.042 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.590 | -0.452 | 1.07× |
| Ascend | `tl_addmm_2b353518_kernel` | 1 | 6.090 | -0.952 | 1.16× |
| PTO | `tl_addmm_ea7eb78a_kernel` | 1 | 5.994 | -1.049 | 1.17× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.107 | — | 5.085 | — | 0.857 | — | 2.140 | — | 0.001 | — | 1.675 | — |
| npugraph_ex | 4.076 | -0.032 | 4.961 | -0.124 | 0.850 | -0.007 | 1.982 | -0.158 | 0.001 | 0.000 | 1.361 | -0.315 |
| Ascend | 4.332 | +0.224 | 0.054 | -5.031 | 1.162 | +0.305 | 2.937 | +0.797 | 0.001 | 0.000 | 0.805 | -0.870 |
| PTO | 4.290 | +0.182 | 0.054 | -5.031 | 1.141 | +0.284 | 2.826 | +0.685 | 0.001 | 0.000 | 0.815 | -0.860 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | — | — | — | — | — | — | — | — |
| npugraph_ex | — | — | — | — | — | — | — | — |
| Ascend | 0.055 | N/A | 0.143 | N/A | 0.236 | N/A | 0.537 | N/A |
| PTO | 0.041 | N/A | 0.097 | N/A | 0.236 | N/A | 0.548 | N/A |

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
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.021 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.596 | -0.425 | 1.06× |
| Ascend | `tl_addmm_2b353518_kernel` | 1 | 6.063 | -0.958 | 1.16× |
| PTO | `tl_addmm_ea7eb78a_kernel` | 1 | 6.016 | -1.005 | 1.17× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.094 | — | 5.091 | — | 0.854 | — | 2.167 | — | 0.001 | — | 1.647 | — |
| npugraph_ex | 4.076 | -0.017 | 4.973 | -0.118 | 0.850 | -0.004 | 1.989 | -0.178 | 0.001 | 0.000 | 1.360 | -0.287 |
| Ascend | 4.313 | +0.220 | 0.053 | -5.038 | 1.153 | +0.299 | 2.855 | +0.689 | 0.001 | 0.000 | 0.809 | -0.837 |
| PTO | 4.296 | +0.203 | 0.054 | -5.037 | 1.159 | +0.305 | 2.947 | +0.780 | 0.001 | 0.000 | 0.814 | -0.833 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | — | — | — | — | — | — | — | — |
| npugraph_ex | — | — | — | — | — | — | — | — |
| Ascend | 0.055 | N/A | 0.142 | N/A | 0.248 | N/A | 0.540 | N/A |
| PTO | 0.041 | N/A | 0.093 | N/A | 0.248 | N/A | 0.549 | N/A |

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
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 5 | 22.666 | — | — |
| npugraph_ex | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 5 | 19.637 | -3.029 | 1.15× |
| Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 1 | 5.879 | -16.787 | 3.86× |
| PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 1 | 5.898 | -16.769 | 3.84× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.374 | — | 0.146 | — | 0.211 | — | 0.564 | — | 0.001 | — | 3.286 | — |
| npugraph_ex | 1.348 | -0.026 | 0.143 | -0.003 | 0.207 | -0.004 | 0.561 | -0.003 | 0.001 | 0.000 | 3.147 | -0.139 |
| Ascend | 1.349 | -0.026 | 0.143 | -0.003 | 0.208 | -0.004 | 0.464 | -0.101 | 0.001 | 0.000 | 3.153 | -0.133 |
| PTO | 1.340 | -0.034 | 0.142 | -0.004 | 0.206 | -0.005 | 0.467 | -0.098 | 0.001 | 0.000 | 3.144 | -0.142 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 3.367 | — | 4.233 | — | 0.541 | — | 11.137 | — |
| npugraph_ex | 3.347 | -0.020 | 2.694 | -1.539 | 0.663 | +0.122 | 9.126 | -2.011 |
| Ascend | 0.274 | -3.093 | 0.167 | -4.067 | 0.643 | +0.102 | 3.201 | -7.935 |
| PTO | 0.273 | -3.094 | 0.163 | -4.070 | 0.648 | +0.107 | 3.177 | -7.960 |

### Group 12 · Linear + add + layer_norm + Linear + add

- Linear · 模块 `output` · FX 节点 `linear_3` · `clip.py:34`
- add · FX 节点 `residual` · `clip.py:34` · `residual = tokens + self.output(context.transpose(1, 2).reshape(tokens.shape))`
- layer_norm · 模块 `norm2` · FX 节点 `layer_norm_1` · `clip.py:35`
- Linear · 模块 `fc2` · FX 节点 `linear_5` · `clip.py:36`
- add · FX 节点 `add_1` · `clip.py:36` · `return residual + self.fc2(quick_gelu(hidden))`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` × 2<br>`aclnnAdd_AddAiCore_Add` × 2<br>`aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5 | 36.019 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` × 2<br>`aclnnAdd_AddAiCore_Add` × 2<br>`aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5 | 34.845 | -1.174 | 1.03× |
| Ascend | `tl_mm_479823d7_kernel`<br>`tl_add_add_sum_div_add_add_sub_square_sum_a_98a2b272_kernel`<br>`tl_mm_8a6a0d44_kernel`<br>`tl_add_add_add_add_f44e63c6_kernel` | 4 | 28.531 | -7.488 | 1.26× |
| PTO | `tl_mm_db013bbf_kernel`<br>`tl_add_add_sum_div_add_add_sub_square_sum_a_8917ced8_kernel`<br>`tl_mm_4096b027_kernel`<br>`tl_add_add_add_add_0db21bab_kernel` | 4 | 28.239 | -7.781 | 1.28× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 19.433 | — | 21.637 | — | 4.115 | — | 14.517 | — | 0.002 | — | 4.568 | — |
| npugraph_ex | 19.403 | -0.030 | 21.265 | -0.372 | 4.109 | -0.006 | 12.806 | -1.711 | 0.002 | 0.000 | 3.924 | -0.644 |
| Ascend | 19.580 | +0.146 | 0.454 | -21.183 | 6.085 | +1.970 | 19.485 | +4.968 | 0.002 | 0.000 | 1.216 | -3.353 |
| PTO | 19.446 | +0.012 | 0.453 | -21.184 | 5.695 | +1.580 | 19.079 | +4.562 | 0.002 | 0.000 | 1.314 | -3.255 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.767 | — | 2.544 | — | 2.900 | — | 4.519 | — |
| npugraph_ex | 1.059 | +0.292 | 2.656 | +0.112 | 2.564 | -0.336 | 3.144 | -1.376 |
| Ascend | 0.949 | +0.182 | 1.024 | -1.520 | 0.931 | -1.969 | 0.362 | -4.157 |
| PTO | 1.008 | +0.241 | 1.044 | -1.500 | 0.923 | -1.977 | 0.493 | -4.027 |

### Group 13 · Linear + mul + Sigmoid + mul

- Linear · 模块 `fc1` · FX 节点 `hidden` · `clip.py:35`
- mul · FX 节点 `mul` · `pointwise.py:23` · `return x * torch.sigmoid(1.702 * x)`
- Sigmoid · FX 节点 `sigmoid` · `pointwise.py:23` · `return x * torch.sigmoid(1.702 * x)`
- mul · FX 节点 `mul_1` · `pointwise.py:23` · `return x * torch.sigmoid(1.702 * x)`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnMuls_MulAiCore_Mul`<br>`aclnnSigmoid_SigmoidAiCore_Sigmoid`<br>`aclnnMul_MulAiCore_Mul` | 4 | 26.248 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnMuls_MulAiCore_Mul`<br>`aclnnInplaceSigmoid_SigmoidAiCore_Sigmoid`<br>`aclnnInplaceMul_MulAiCore_Mul` | 4 | 24.825 | -1.423 | 1.06× |
| Ascend | `tl_mm_cc2d587e_kernel`<br>`tl_add_add_mul_sigmoid_mul_d9061867_kernel` | 2 | 19.608 | -6.640 | 1.34× |
| PTO | `tl_mm_e4d3766c_kernel`<br>`tl_add_add_mul_sigmoid_mul_1aa62e39_kernel` | 2 | 19.564 | -6.684 | 1.34× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 13.490 | — | 11.507 | — | 1.605 | — | 3.788 | — | 0.001 | — | 2.285 | — |
| npugraph_ex | 13.438 | -0.053 | 11.503 | -0.004 | 1.596 | -0.009 | 3.422 | -0.366 | 0.001 | 0.000 | 1.940 | -0.346 |
| Ascend | 13.559 | +0.069 | 0.532 | -10.975 | 1.685 | +0.080 | 7.287 | +3.499 | 0.001 | 0.000 | 0.345 | -1.941 |
| PTO | 13.545 | +0.054 | 0.538 | -10.969 | 1.683 | +0.078 | 7.597 | +3.810 | 0.001 | 0.000 | 0.356 | -1.930 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.933 | — | 2.471 | — | 1.214 | — | 3.492 | — |
| npugraph_ex | 1.015 | +0.082 | 2.264 | -0.207 | 1.206 | -0.008 | 2.141 | -1.352 |
| Ascend | 1.586 | +0.653 | 0.954 | -1.517 | 1.268 | +0.054 | 0.263 | -3.229 |
| PTO | 1.400 | +0.468 | 0.968 | -1.503 | 1.227 | +0.013 | 0.239 | -3.253 |

## transformer/qwen3-0_6b-prefill

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 主报告任务数 | 主报告耗时 (µs) | 主报告加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 43 | 333.146 | 1.00× | 43 | 345.905 | 1.00× | 一致 |
| npugraph_ex | 45 | 330.914 | 1.01× | 45 | 346.719 | 1.00× | 一致 |
| Ascend | 17 | 260.339 | 1.28× | 17 | 265.117 | 1.30× | 一致 |
| PTO | 17 | 256.665 | 1.30× | 17 | 265.658 | 1.30× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 860/860 | 100.0% | ok |
| npugraph_ex | 900/900 | 100.0% | ok |
| Ascend | 340/340 | 100.0% | ok |
| PTO | 340/340 | 100.0% | ok |

- npugraph_ex · 图输入拷贝 11.737 µs/次，计入总耗时，单独统计。
- Ascend · 图输入拷贝 10.455 µs/次，计入总耗时，单独统计。
- PTO · 图输入拷贝 11.009 µs/次，计入总耗时，单独统计。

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
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 6 | 17.385 | — | — |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul`<br>`aclnnInplaceMul_MulAiCore_Mul` | 6 | 16.278 | -1.107 | 1.07× |
| Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_a9e829fa_kernel` | 1 | 3.824 | -13.561 | 4.55× |
| PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_aee30219_kernel` | 1 | 4.836 | -12.549 | 3.59× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.205 | — | 4.343 | — | 1.403 | — | 6.862 | — |
| npugraph_ex | 1.350 | +0.145 | 3.532 | -0.811 | 1.196 | -0.208 | 4.738 | -2.124 |
| Ascend | 0.881 | -0.324 | 0.837 | -3.506 | 0.975 | -0.429 | 0.477 | -6.386 |
| PTO | 1.337 | +0.132 | 1.018 | -3.326 | 0.832 | -0.572 | 0.305 | -6.557 |

### Group 03 · to

- to · 模块 `input_layernorm` · FX 节点 `to` · `qwen3.py:44`

无设备任务。

### Group 04 · Linear

- Linear · 模块 `self_attn.q_proj` · FX 节点 `linear` · `qwen3.py:59`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 29.630 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 29.365 | -0.264 | 1.01× |
| Ascend | `tl_mm_977d9a89_kernel` | 1 | 28.824 | -0.806 | 1.03× |
| PTO | `tl_mm_03450305_kernel` | 1 | 29.367 | -0.263 | 1.01× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 25.747 | — | 16.791 | — | 2.371 | — | 8.420 | — | 0.001 | — | 2.375 | — |
| npugraph_ex | 25.511 | -0.236 | 16.622 | -0.169 | 2.349 | -0.022 | 8.183 | -0.237 | 0.001 | 0.000 | 1.956 | -0.419 |
| Ascend | 25.501 | -0.246 | 1.285 | -15.506 | 3.650 | +1.279 | 16.699 | +8.279 | 0.001 | 0.000 | 0.849 | -1.525 |
| PTO | 25.610 | -0.137 | 1.341 | -15.450 | 3.673 | +1.302 | 16.675 | +8.255 | 0.001 | 0.000 | 1.000 | -1.375 |

### Group 05 · view

- view · 模块 `self_attn` · FX 节点 `view` · `qwen3.py:59`

无设备任务。

### Group 06 · float

- float · 模块 `self_attn.q_norm` · FX 节点 `wide_1` · `qwen3.py:42`

无设备任务。

### Group 07 · Q 分支 RMSNorm + RoPE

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
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 7 | 24.207 | — | — |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnInplaceMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 7 | 21.172 | -3.035 | 1.14× |
| Ascend | `tl_rmsnorm_rope_5057d266_kernel` | 1 | 4.342 | -19.866 | 5.58× |
| PTO | `tl_rmsnorm_rope_385972e0_kernel` | 1 | 4.839 | -19.369 | 5.00× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.158 | — | 6.914 | — | 2.396 | — | 9.572 | — |
| npugraph_ex | 2.133 | -0.025 | 6.056 | -0.858 | 2.253 | -0.143 | 6.381 | -3.191 |
| Ascend | 1.967 | -0.190 | 0.677 | -6.238 | 0.476 | -1.920 | 0.411 | -9.162 |
| PTO | 2.163 | +0.005 | 0.728 | -6.186 | 0.475 | -1.920 | 0.302 | -9.271 |

### Group 08 · to

- to · 模块 `self_attn.q_norm` · FX 节点 `to_1` · `qwen3.py:44`

无设备任务。

### Group 09 · Linear

- Linear · 模块 `self_attn.k_proj` · FX 节点 `linear_1` · `qwen3.py:60`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 16.736 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 16.386 | -0.350 | 1.02× |
| Ascend | `tl_mm_77b52018_kernel` | 1 | 15.731 | -1.005 | 1.06× |
| PTO | `tl_mm_f9a2fe57_kernel` | 1 | 15.408 | -1.328 | 1.09× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 13.054 | — | 8.418 | — | 1.739 | — | 5.591 | — | 0.001 | — | 2.141 | — |
| npugraph_ex | 12.955 | -0.099 | 8.444 | +0.025 | 1.726 | -0.013 | 5.409 | -0.182 | 0.001 | 0.000 | 1.885 | -0.256 |
| Ascend | 13.145 | +0.091 | 0.676 | -7.743 | 1.879 | +0.140 | 8.172 | +2.581 | 0.001 | 0.000 | 0.508 | -1.633 |
| PTO | 13.107 | +0.053 | 0.708 | -7.710 | 1.888 | +0.149 | 8.639 | +3.049 | 0.001 | 0.000 | 0.488 | -1.653 |

### Group 10 · view

- view · 模块 `self_attn` · FX 节点 `view_1` · `qwen3.py:60`

无设备任务。

### Group 11 · float

- float · 模块 `self_attn.k_norm` · FX 节点 `wide_2` · `qwen3.py:42`

无设备任务。

### Group 12 · K 分支 RMSNorm + RoPE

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
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 7 | 20.616 | — | — |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnInplaceMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 7 | 18.696 | -1.919 | 1.10× |
| Ascend | `tl_rmsnorm_rope_09054631_kernel` | 1 | 4.069 | -16.547 | 5.07× |
| PTO | `tl_rmsnorm_rope_98c6a5f0_kernel` | 1 | 3.905 | -16.711 | 5.28× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.610 | — | 7.021 | — | 2.337 | — | 8.777 | — |
| npugraph_ex | 1.604 | -0.006 | 6.383 | -0.638 | 2.231 | -0.106 | 7.422 | -1.355 |
| Ascend | 1.400 | -0.210 | 0.311 | -6.710 | 0.484 | -1.853 | 0.366 | -8.411 |
| PTO | 1.372 | -0.237 | 0.436 | -6.584 | 0.470 | -1.867 | 0.327 | -8.449 |

### Group 13 · to

- to · 模块 `self_attn.k_norm` · FX 节点 `to_2` · `qwen3.py:44`

无设备任务。

### Group 14 · Linear

- Linear · 模块 `self_attn.v_proj` · FX 节点 `linear_2` · `qwen3.py:61`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 16.770 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 16.576 | -0.194 | 1.01× |
| Ascend | `tl_mm_77b52018_kernel` | 1 | 15.096 | -1.674 | 1.11× |
| PTO | `tl_mm_f9a2fe57_kernel` | 1 | 14.836 | -1.934 | 1.13× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 13.072 | — | 8.430 | — | 1.741 | — | 5.562 | — | 0.001 | — | 2.180 | — |
| npugraph_ex | 13.019 | -0.053 | 8.396 | -0.034 | 1.734 | -0.007 | 5.266 | -0.296 | 0.001 | 0.000 | 2.108 | -0.072 |
| Ascend | 13.017 | -0.055 | 0.588 | -7.842 | 1.872 | +0.131 | 8.650 | +3.088 | 0.001 | 0.000 | 0.655 | -1.525 |
| PTO | 12.962 | -0.111 | 0.567 | -7.863 | 1.861 | +0.120 | 8.720 | +3.157 | 0.001 | 0.000 | 0.529 | -1.651 |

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
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 6 | 40.002 | — | — |
| npugraph_ex | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 6 | 38.373 | -1.629 | 1.04× |
| Ascend | `tl_logical_not_07b7d0af_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 21.286 | -18.716 | 1.88× |
| PTO | `tl_logical_not_160190b7_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 20.592 | -19.410 | 1.94× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 10.839 | — | 0.404 | — | 0.811 | — | 1.562 | — | 0.001 | — | 3.286 | — |
| npugraph_ex | 10.723 | -0.116 | 0.400 | -0.004 | 0.802 | -0.009 | 1.554 | -0.008 | 0.001 | 0.000 | 3.518 | +0.232 |
| Ascend | 10.772 | -0.067 | 0.402 | -0.002 | 0.789 | -0.022 | 2.147 | +0.586 | 0.001 | 0.000 | 3.387 | +0.100 |
| PTO | 10.724 | -0.114 | 0.400 | -0.004 | 0.786 | -0.025 | 2.146 | +0.584 | 0.001 | 0.000 | 3.146 | -0.140 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 7.772 | — | 4.815 | — | 1.264 | — | 12.906 | — |
| npugraph_ex | 8.019 | +0.247 | 3.432 | -1.383 | 1.112 | -0.151 | 11.558 | -1.348 |
| Ascend | 1.371 | -6.401 | 1.008 | -3.808 | 1.429 | +0.166 | 5.379 | -7.527 |
| PTO | 1.106 | -6.667 | 0.912 | -3.903 | 1.442 | +0.179 | 5.098 | -7.808 |

### Group 20 · Linear

- Linear · 模块 `self_attn.o_proj` · FX 节点 `linear_3` · `qwen3.py:69`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 29.293 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 29.287 | -0.006 | 1.00× |
| Ascend | `tl_mm_20367e4f_kernel` | 1 | 27.951 | -1.342 | 1.05× |
| PTO | `tl_mm_515a7b0c_kernel` | 1 | 27.463 | -1.830 | 1.07× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 25.415 | — | 16.808 | — | 3.405 | — | 10.839 | — | 0.001 | — | 3.054 | — |
| npugraph_ex | 25.409 | -0.006 | 16.748 | -0.061 | 3.404 | -0.001 | 10.587 | -0.252 | 0.001 | 0.000 | 2.754 | -0.300 |
| Ascend | 25.403 | -0.012 | 0.553 | -16.256 | 3.544 | +0.139 | 17.973 | +7.134 | 0.001 | 0.000 | 0.699 | -2.355 |
| PTO | 25.448 | +0.033 | 0.585 | -16.223 | 3.558 | +0.153 | 18.347 | +7.508 | 0.001 | 0.000 | 0.636 | -2.418 |

### Group 21 · add + square + mean + add + rsqrt + mul + mul + add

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
| Eager | `aclnnAdd_AddAiCore_Add` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 8 | 23.181 | — | — |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul`<br>`aclnnInplaceMul_MulAiCore_Mul` | 8 | 20.138 | -3.044 | 1.15× |
| Ascend | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_66060d4c_kernel`<br>`tl_add_add_7b425360_kernel` | 2 | 9.478 | -13.703 | 2.45× |
| PTO | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_0a66146d_kernel`<br>`tl_add_add_76f73f02_kernel` | 2 | 9.171 | -14.010 | 2.53× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.517 | — | 6.052 | — | 2.831 | — | 8.619 | — |
| npugraph_ex | 1.748 | +0.231 | 5.468 | -0.584 | 2.328 | -0.503 | 6.193 | -2.426 |
| Ascend | 1.951 | +0.434 | 2.106 | -3.945 | 1.979 | -0.852 | 0.814 | -7.805 |
| PTO | 1.753 | +0.236 | 2.701 | -3.350 | 1.888 | -0.943 | 0.561 | -8.059 |

### Group 22 · float

- float · 模块 `post_attention_layernorm` · FX 节点 `wide_3` · `qwen3.py:42`

无设备任务。

### Group 23 · to

- to · 模块 `post_attention_layernorm` · FX 节点 `to_3` · `qwen3.py:44`

无设备任务。

### Group 24 · Linear + silu + mul

- Linear · 模块 `mlp.gate_proj` · FX 节点 `linear_4` · `qwen3.py:80`
- silu · 模块 `mlp` · FX 节点 `silu` · `qwen3.py:80`
- mul · 模块 `mlp` · FX 节点 `mul_8` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3`<br>`aclnnSilu_SiluAiCore_Swish`<br>`aclnnMul_MulAiCore_Mul` | 3 | 47.531 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3`<br>`aclnnSilu_SiluAiCore_Swish`<br>`aclnnInplaceMul_MulAiCore_Mul` | 3 | 47.721 | +0.190 | 1.00× |
| Ascend | `tl_mm_18f4130e_kernel`<br>`tl_neg_exp_add_div_mul_6634622e_kernel` | 2 | 44.809 | -2.721 | 1.06× |
| PTO | `tl_mm_4dd1757b_kernel`<br>`tl_neg_exp_add_div_mul_ad976726_kernel` | 2 | 44.831 | -2.700 | 1.06× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 35.728 | — | 23.214 | — | 2.678 | — | 9.382 | — | 0.001 | — | 2.364 | — |
| npugraph_ex | 35.458 | -0.270 | 23.078 | -0.136 | 2.658 | -0.020 | 8.933 | -0.449 | 0.001 | 0.000 | 2.202 | -0.162 |
| Ascend | 35.884 | +0.157 | 1.557 | -21.657 | 4.213 | +1.535 | 19.156 | +9.773 | 0.001 | 0.000 | 0.690 | -1.675 |
| PTO | 35.750 | +0.022 | 1.527 | -21.687 | 4.225 | +1.547 | 21.201 | +11.819 | 0.001 | 0.000 | 0.683 | -1.681 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.802 | — | 2.429 | — | 1.335 | — | 1.639 | — |
| npugraph_ex | 0.846 | +0.044 | 2.420 | -0.009 | 0.985 | -0.350 | 1.201 | -0.438 |
| Ascend | 2.483 | +1.682 | 2.240 | -0.189 | 2.146 | +0.811 | 0.519 | -1.120 |
| PTO | 2.655 | +1.854 | 2.299 | -0.130 | 2.281 | +0.946 | 0.496 | -1.143 |

### Group 25 · Linear

- Linear · 模块 `mlp.up_proj` · FX 节点 `linear_5` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 39.240 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 39.472 | +0.231 | 0.99× |
| Ascend | `tl_mm_18f4130e_kernel` | 1 | 39.029 | -0.212 | 1.01× |
| PTO | `tl_mm_4dd1757b_kernel` | 1 | 38.912 | -0.329 | 1.01× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 35.430 | — | 22.759 | — | 2.656 | — | 8.826 | — | 0.001 | — | 2.325 | — |
| npugraph_ex | 35.513 | +0.083 | 22.947 | +0.189 | 2.662 | +0.006 | 8.839 | +0.012 | 0.001 | 0.000 | 2.355 | +0.030 |
| Ascend | 35.852 | +0.422 | 1.526 | -21.232 | 4.226 | +1.571 | 17.066 | +8.240 | 0.001 | 0.000 | 0.875 | -1.450 |
| PTO | 35.817 | +0.387 | 1.514 | -21.244 | 4.237 | +1.581 | 16.940 | +8.114 | 0.001 | 0.000 | 0.788 | -1.537 |

### Group 26 · Linear

- Linear · 模块 `mlp.down_proj` · FX 节点 `linear_6` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 41.314 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 41.519 | +0.205 | 1.00× |
| Ascend | `tl_mm_d0dcf733_kernel` | 1 | 40.223 | -1.091 | 1.03× |
| PTO | `tl_mm_99057651_kernel` | 1 | 40.491 | -0.824 | 1.02× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 37.824 | — | 24.775 | — | 5.077 | — | 16.118 | — | 0.001 | — | 3.976 | — |
| npugraph_ex | 37.742 | -0.082 | 24.773 | -0.002 | 5.066 | -0.011 | 15.979 | -0.140 | 0.001 | 0.000 | 3.833 | -0.143 |
| Ascend | 37.849 | +0.025 | 0.605 | -24.170 | 5.255 | +0.178 | 29.291 | +13.172 | 0.001 | 0.000 | 0.981 | -2.995 |
| PTO | 38.067 | +0.243 | 0.650 | -24.125 | 5.349 | +0.272 | 30.452 | +14.334 | 0.001 | 0.000 | 0.921 | -3.055 |

## transformer/qwen3-0_6b-prefill-bf16

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 主报告任务数 | 主报告耗时 (µs) | 主报告加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 51 | 181.293 | 1.00× | 51 | 196.326 | 1.00× | 一致 |
| npugraph_ex | 53 | 170.244 | 1.06× | 53 | 187.630 | 1.05× | 一致 |
| Ascend | 17 | 88.687 | 2.04× | 17 | 95.432 | 2.06× | 一致 |
| PTO | 17 | 92.333 | 1.96× | 17 | 95.668 | 2.05× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 1020/1020 | 100.0% | ok |
| npugraph_ex | 1060/1060 | 100.0% | ok |
| Ascend | 340/340 | 100.0% | ok |
| PTO | 340/340 | 100.0% | ok |

- npugraph_ex · 图输入拷贝 10.091 µs/次，计入总耗时，单独统计。
- Ascend · 图输入拷贝 10.826 µs/次，计入总耗时，单独统计。
- PTO · 图输入拷贝 10.322 µs/次，计入总耗时，单独统计。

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
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 8 | 24.108 | — | — |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnInplaceMul_MulAiCore_Mul` × 2 | 8 | 22.314 | -1.794 | 1.08× |
| Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_d77ae12d_kernel` | 1 | 4.242 | -19.866 | 5.68× |
| PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_0a3fed5c_kernel` | 1 | 4.842 | -19.266 | 4.98× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.987 | — | 4.559 | — | 1.826 | — | 9.134 | — |
| npugraph_ex | 2.363 | +0.376 | 3.787 | -0.773 | 1.897 | +0.071 | 5.886 | -3.248 |
| Ascend | 1.352 | -0.635 | 0.977 | -3.583 | 0.971 | -0.856 | 0.668 | -8.466 |
| PTO | 1.786 | -0.201 | 0.843 | -3.716 | 0.943 | -0.884 | 0.730 | -8.404 |

### Group 02 · Linear

- Linear · 模块 `self_attn.q_proj` · FX 节点 `linear` · `qwen3.py:59`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 6.693 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 6.364 | -0.330 | 1.05× |
| Ascend | `tl_mm_199fd140_kernel` | 1 | 6.347 | -0.347 | 1.05× |
| PTO | `tl_mm_b4b3caac_kernel` | 1 | 6.190 | -0.503 | 1.08× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.971 | — | 4.565 | — | 1.221 | — | 3.927 | — | 0.001 | — | 1.852 | — |
| npugraph_ex | 1.950 | -0.021 | 4.093 | -0.472 | 1.208 | -0.013 | 3.626 | -0.302 | 0.001 | 0.000 | 1.481 | -0.371 |
| Ascend | 2.169 | +0.198 | 0.621 | -3.944 | 1.803 | +0.583 | 4.506 | +0.578 | 0.001 | 0.000 | 0.323 | -1.529 |
| PTO | 2.168 | +0.197 | 0.640 | -3.925 | 1.817 | +0.596 | 4.470 | +0.543 | 0.001 | 0.000 | 0.262 | -1.590 |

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
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 9 | 28.842 | — | — |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnInplaceMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 9 | 25.804 | -3.038 | 1.12× |
| Ascend | `tl_rmsnorm_rope_c3bb3299_kernel` | 1 | 5.148 | -23.694 | 5.60× |
| PTO | `tl_rmsnorm_rope_e26325f7_kernel` | 1 | 4.539 | -24.303 | 6.35× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.829 | — | 6.257 | — | 2.794 | — | 11.147 | — |
| npugraph_ex | 3.084 | +0.254 | 5.617 | -0.640 | 2.338 | -0.457 | 8.276 | -2.872 |
| Ascend | 2.749 | -0.080 | 0.490 | -5.766 | 0.430 | -2.364 | 0.263 | -10.885 |
| PTO | 2.585 | -0.244 | 0.505 | -5.752 | 0.417 | -2.377 | 0.171 | -10.976 |

### Group 05 · Linear

- Linear · 模块 `self_attn.k_proj` · FX 节点 `linear_1` · `qwen3.py:60`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 5.421 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 5.152 | -0.269 | 1.05× |
| Ascend | `tl_mm_85f87b75_kernel` | 1 | 4.599 | -0.821 | 1.18× |
| PTO | `tl_mm_f5b87d94_kernel` | 1 | 4.194 | -1.226 | 1.29× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.132 | — | 3.393 | — | 0.902 | — | 2.760 | — | 0.001 | — | 1.761 | — |
| npugraph_ex | 1.140 | +0.008 | 3.345 | -0.048 | 0.908 | +0.006 | 2.717 | -0.044 | 0.001 | 0.000 | 1.548 | -0.213 |
| Ascend | 1.324 | +0.192 | 0.448 | -2.945 | 1.293 | +0.391 | 2.876 | +0.116 | 0.001 | 0.000 | 0.329 | -1.433 |
| PTO | 1.288 | +0.156 | 0.441 | -2.952 | 1.353 | +0.452 | 2.742 | -0.018 | 0.001 | 0.000 | 0.270 | -1.491 |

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
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 9 | 26.752 | — | — |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnInplaceMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 9 | 22.678 | -4.073 | 1.18× |
| Ascend | `tl_rmsnorm_rope_abcb6d81_kernel` | 1 | 3.622 | -23.130 | 7.39× |
| PTO | `tl_rmsnorm_rope_6d69f75a_kernel` | 1 | 3.553 | -23.198 | 7.53× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.454 | — | 6.350 | — | 2.611 | — | 11.416 | — |
| npugraph_ex | 2.496 | +0.041 | 5.430 | -0.920 | 2.536 | -0.075 | 7.819 | -3.597 |
| Ascend | 1.636 | -0.819 | 0.210 | -6.140 | 0.452 | -2.158 | 0.192 | -11.223 |
| PTO | 1.611 | -0.844 | 0.207 | -6.144 | 0.442 | -2.169 | 0.187 | -11.229 |

### Group 08 · Linear

- Linear · 模块 `self_attn.v_proj` · FX 节点 `linear_2` · `qwen3.py:61`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 5.447 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 5.194 | -0.253 | 1.05× |
| Ascend | `tl_mm_85f87b75_kernel` | 1 | 4.376 | -1.071 | 1.24× |
| PTO | `tl_mm_f5b87d94_kernel` | 1 | 4.468 | -0.979 | 1.22× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.140 | — | 3.402 | — | 0.909 | — | 2.758 | — | 0.001 | — | 1.775 | — |
| npugraph_ex | 1.150 | +0.010 | 3.353 | -0.050 | 0.916 | +0.008 | 2.741 | -0.017 | 0.001 | 0.000 | 1.560 | -0.214 |
| Ascend | 1.337 | +0.197 | 0.397 | -3.005 | 1.355 | +0.446 | 3.077 | +0.319 | 0.001 | 0.000 | 0.431 | -1.343 |
| PTO | 1.382 | +0.242 | 0.398 | -3.004 | 1.407 | +0.498 | 3.154 | +0.396 | 0.002 | +0.001 | 0.453 | -1.322 |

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
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 6 | 31.055 | — | — |
| npugraph_ex | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 6 | 28.044 | -3.011 | 1.11× |
| Ascend | `tl_logical_not_07b7d0af_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 11.436 | -19.620 | 2.72× |
| PTO | `tl_logical_not_160190b7_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 11.582 | -19.473 | 2.68× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.044 | — | 0.565 | — | 0.495 | — | 1.063 | — | 0.002 | — | 4.821 | — |
| npugraph_ex | 1.034 | -0.010 | 0.556 | -0.009 | 0.490 | -0.005 | 1.131 | +0.068 | 0.002 | 0.000 | 4.358 | -0.462 |
| Ascend | 1.051 | +0.007 | 0.565 | 0.000 | 0.499 | +0.003 | 1.540 | +0.477 | 0.002 | 0.000 | 4.464 | -0.357 |
| PTO | 1.014 | -0.030 | 0.544 | -0.021 | 0.481 | -0.014 | 1.442 | +0.378 | 0.002 | 0.000 | 4.799 | -0.022 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 8.506 | — | 4.258 | — | 0.745 | — | 13.154 | — |
| npugraph_ex | 8.767 | +0.260 | 3.136 | -1.122 | 0.774 | +0.029 | 10.888 | -2.266 |
| Ascend | 1.681 | -6.825 | 0.714 | -3.544 | 1.249 | +0.504 | 4.964 | -8.190 |
| PTO | 1.602 | -6.905 | 0.661 | -3.597 | 1.178 | +0.433 | 5.386 | -7.769 |

### Group 14 · Linear

- Linear · 模块 `self_attn.o_proj` · FX 节点 `linear_3` · `qwen3.py:69`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 7.579 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 7.249 | -0.330 | 1.05× |
| Ascend | `tl_mm_b0e1869d_kernel` | 1 | 7.468 | -0.111 | 1.01× |
| PTO | `tl_mm_ff0b3395_kernel` | 1 | 7.128 | -0.452 | 1.06× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.226 | — | 2.673 | — | 1.772 | — | 4.864 | — | 0.001 | — | 2.347 | — |
| npugraph_ex | 2.191 | -0.035 | 2.754 | +0.081 | 1.744 | -0.028 | 4.841 | -0.023 | 0.001 | 0.000 | 2.004 | -0.344 |
| Ascend | 2.615 | +0.389 | 0.417 | -2.256 | 2.498 | +0.726 | 5.871 | +1.007 | 0.001 | 0.000 | 0.471 | -1.877 |
| PTO | 2.588 | +0.362 | 0.403 | -2.270 | 2.649 | +0.877 | 5.683 | +0.819 | 0.001 | 0.000 | 0.442 | -1.905 |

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
| Eager | `aclnnAdd_AddAiCore_Add` × 2<br>`aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 10 | 28.976 | — | — |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` × 2<br>`aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnInplaceMul_MulAiCore_Mul` × 2 | 10 | 25.319 | -3.657 | 1.14× |
| Ascend | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_b11b56cf_kernel`<br>`tl_cast_cast_cast_cast_add_cast_cast_cast_c_2ff50c8d_kernel` | 2 | 7.932 | -21.044 | 3.65× |
| PTO | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_bd116b2d_kernel`<br>`tl_cast_cast_cast_cast_add_cast_cast_cast_c_9e71afdf_kernel` | 2 | 8.630 | -20.345 | 3.36× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.669 | — | 6.113 | — | 3.196 | — | 10.597 | — |
| npugraph_ex | 2.937 | +0.268 | 5.579 | -0.535 | 2.991 | -0.205 | 6.930 | -3.667 |
| Ascend | 2.042 | -0.627 | 1.553 | -4.560 | 1.732 | -1.463 | 1.123 | -9.474 |
| PTO | 2.767 | +0.098 | 1.555 | -4.559 | 1.847 | -1.349 | 0.987 | -9.609 |

### Group 16 · Linear + silu + mul

- Linear · 模块 `mlp.gate_proj` · FX 节点 `linear_4` · `qwen3.py:80`
- silu · 模块 `mlp` · FX 节点 `silu` · `qwen3.py:80`
- mul · 模块 `mlp` · FX 节点 `mul_8` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3`<br>`aclnnSilu_SiluAiCore_Swish`<br>`aclnnMul_MulAiCore_Mul` | 3 | 14.295 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3`<br>`aclnnSilu_SiluAiCore_Swish`<br>`aclnnInplaceMul_MulAiCore_Mul` | 3 | 12.956 | -1.339 | 1.10× |
| Ascend | `tl_mm_1ce5ad41_kernel`<br>`tl_cast_cast_neg_exp_add_div_cast_cast_cast_6560235c_kernel` | 2 | 12.312 | -1.984 | 1.16× |
| PTO | `tl_mm_781bfb8b_kernel`<br>`tl_cast_cast_neg_exp_add_div_cast_cast_cast_bb9560d5_kernel` | 2 | 13.001 | -1.294 | 1.10× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.406 | — | 3.036 | — | 1.615 | — | 4.344 | — | 0.001 | — | 2.020 | — |
| npugraph_ex | 2.421 | +0.015 | 3.018 | -0.018 | 1.627 | +0.012 | 4.085 | -0.260 | 0.001 | 0.000 | 1.595 | -0.425 |
| Ascend | 2.886 | +0.479 | 0.783 | -2.253 | 2.269 | +0.654 | 4.922 | +0.577 | 0.001 | 0.000 | 0.333 | -1.687 |
| PTO | 2.935 | +0.529 | 0.736 | -2.300 | 2.353 | +0.738 | 4.792 | +0.448 | 0.001 | 0.000 | 0.262 | -1.758 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.244 | — | 1.534 | — | 1.041 | — | 1.678 | — |
| npugraph_ex | 1.285 | +0.040 | 1.608 | +0.074 | 0.743 | -0.298 | 0.770 | -0.909 |
| Ascend | 2.944 | +1.700 | 2.045 | +0.511 | 2.439 | +1.398 | 0.389 | -1.289 |
| PTO | 3.135 | +1.891 | 2.254 | +0.720 | 2.570 | +1.529 | 0.393 | -1.286 |

### Group 17 · Linear

- Linear · 模块 `mlp.up_proj` · FX 节点 `linear_5` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 7.539 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 7.281 | -0.258 | 1.04× |
| Ascend | `tl_mm_1ce5ad41_kernel` | 1 | 5.746 | -1.793 | 1.31× |
| PTO | `tl_mm_781bfb8b_kernel` | 1 | 5.793 | -1.746 | 1.30× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.427 | — | 2.973 | — | 1.632 | — | 3.964 | — | 0.001 | — | 2.008 | — |
| npugraph_ex | 2.441 | +0.014 | 3.109 | +0.136 | 1.641 | +0.009 | 3.862 | -0.102 | 0.001 | 0.000 | 1.748 | -0.260 |
| Ascend | 2.798 | +0.371 | 0.711 | -2.261 | 2.405 | +0.773 | 3.922 | -0.043 | 0.001 | 0.000 | 0.460 | -1.548 |
| PTO | 2.846 | +0.418 | 0.744 | -2.229 | 2.443 | +0.810 | 3.967 | +0.003 | 0.001 | 0.000 | 0.424 | -1.584 |

### Group 18 · Linear

- Linear · 模块 `mlp.down_proj` · FX 节点 `linear_6` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 9.618 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 9.182 | -0.436 | 1.05× |
| Ascend | `tl_mm_d0f45704_kernel` | 1 | 11.378 | +1.760 | 0.85× |
| PTO | `tl_mm_58806232_kernel` | 1 | 11.425 | +1.807 | 0.84× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 3.261 | — | 2.582 | — | 2.594 | — | 7.022 | — | 0.001 | — | 2.766 | — |
| npugraph_ex | 3.210 | -0.051 | 2.541 | -0.041 | 2.554 | -0.040 | 6.612 | -0.410 | 0.001 | 0.000 | 2.292 | -0.474 |
| Ascend | 3.657 | +0.396 | 0.412 | -2.170 | 3.679 | +1.084 | 9.653 | +2.630 | 0.001 | 0.000 | 0.583 | -2.184 |
| PTO | 3.707 | +0.446 | 0.420 | -2.162 | 3.705 | +1.110 | 9.841 | +2.819 | 0.001 | 0.000 | 0.548 | -2.218 |
