# 算子组与流水线分析 · transformer · ACLGraph

[ACLGraph 性能报告](report_npugraph.md) · [算子分析表格](op_table_npugraph.md)

本次在 4 号卡运行 `ec8b378`，开启 ACLGraph。Triton-Ascend 未通过录图或精度校验，错误见主报告。

主报告和诊断各采集 20 次 forward，kernel 名称、核类型和 Block 数逐条一致。分组耗时和流水线数据来自诊断采集。

补采的 FX 节点映射仅用于分组，已逐次核对对应的设备任务。TileLang 直接生成所需的注意力输出布局，因此将注意力与后续转置和 reshape 或 flatten 放在同一组比较。

耗时单位为 µs。加速比 = Eager 耗时 / 后端耗时，Δ = 后端 − Eager。图输入拷贝计入总耗时，单独列出。各流水线可并行，耗时不能直接相加。— 表示不适用或基准项。CLIP 的前三个 Linear 中，Eager 仅使用 Cube，Vector 耗时没有可比较的基准，Δ 列显示 N/A。

## transformer/clip-vit-b32

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 主报告任务数 | 主报告耗时 (µs) | 主报告加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 18 | 115.329 | 1.00× | 18 | 120.639 | 1.00× | 一致 |
| npugraph_ex | 18 | 108.771 | 1.06× | 18 | 114.694 | 1.05× | 一致 |
| Ascend | 12 | 89.192 | 1.29× | 12 | 89.939 | 1.34× | 一致 |
| PTO | 12 | 90.551 | 1.27× | 12 | 90.193 | 1.34× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 360/360 | 100.0% | ok |
| npugraph_ex | 360/360 | 100.0% | ok |
| Ascend | 240/240 | 100.0% | ok |
| PTO | 240/240 | 100.0% | ok |

- Ascend · 图输入拷贝 9.711 µs/次，计入总耗时，单独统计。
- PTO · 图输入拷贝 9.662 µs/次，计入总耗时，单独统计。

### Group 01 · layer_norm

- layer_norm · 模块 `norm1` · FX 节点 `x` · `clip.py:28`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 1 | 5.735 | — | — |
| npugraph_ex | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 1 | 6.006 | +0.272 | 0.95× |
| Ascend | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_51b31d04_kernel` | 1 | 2.721 | -3.014 | 2.11× |
| PTO | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_f793dcf6_kernel` | 1 | 2.702 | -3.033 | 2.12× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.407 | — | 0.963 | — | 1.807 | — | 3.239 | — |
| npugraph_ex | 0.552 | +0.145 | 1.519 | +0.556 | 1.614 | -0.193 | 2.574 | -0.665 |
| Ascend | 0.888 | +0.481 | 0.238 | -0.725 | 0.453 | -1.354 | 0.188 | -3.051 |
| PTO | 0.877 | +0.469 | 0.239 | -0.725 | 0.461 | -1.346 | 0.174 | -3.066 |

### Group 02 · Linear

- Linear · 模块 `query` · FX 节点 `linear` · `clip.py:30`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.430 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.236 | -0.194 | 1.03× |
| Ascend | `tl_addmm_2b353518_kernel` | 1 | 6.453 | -0.977 | 1.15× |
| PTO | `tl_addmm_ea7eb78a_kernel` | 1 | 6.286 | -1.144 | 1.18× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.076 | — | 5.225 | — | 0.850 | — | 2.493 | — | 0.001 | — | 1.947 | — |
| npugraph_ex | 4.021 | -0.055 | 4.878 | -0.347 | 0.839 | -0.012 | 2.159 | -0.333 | 0.001 | 0.000 | 1.616 | -0.331 |
| Ascend | 4.316 | +0.240 | 0.051 | -5.174 | 1.404 | +0.553 | 4.499 | +2.006 | 0.001 | 0.000 | 0.492 | -1.454 |
| PTO | 4.202 | +0.126 | 0.052 | -5.173 | 1.343 | +0.492 | 4.152 | +1.660 | 0.001 | 0.000 | 0.491 | -1.456 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | — | — | — | — | — | — | — | — |
| npugraph_ex | — | — | — | — | — | — | — | — |
| Ascend | 0.055 | N/A | 0.097 | N/A | 0.183 | N/A | 0.311 | N/A |
| PTO | 0.041 | N/A | 0.098 | N/A | 0.182 | N/A | 0.311 | N/A |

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
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.225 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.859 | -0.366 | 1.05× |
| Ascend | `tl_addmm_2b353518_kernel` | 1 | 6.026 | -1.199 | 1.20× |
| PTO | `tl_addmm_ea7eb78a_kernel` | 1 | 6.018 | -1.207 | 1.20× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.081 | — | 5.016 | — | 0.851 | — | 2.079 | — | 0.001 | — | 1.949 | — |
| npugraph_ex | 4.054 | -0.027 | 4.925 | -0.091 | 0.846 | -0.006 | 1.954 | -0.125 | 0.001 | 0.000 | 1.673 | -0.276 |
| Ascend | 4.311 | +0.230 | 0.053 | -4.963 | 1.148 | +0.296 | 2.848 | +0.769 | 0.001 | 0.000 | 0.794 | -1.155 |
| PTO | 4.302 | +0.221 | 0.054 | -4.962 | 1.157 | +0.305 | 2.931 | +0.852 | 0.001 | 0.000 | 0.790 | -1.158 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | — | — | — | — | — | — | — | — |
| npugraph_ex | — | — | — | — | — | — | — | — |
| Ascend | 0.055 | N/A | 0.097 | N/A | 0.237 | N/A | 0.531 | N/A |
| PTO | 0.041 | N/A | 0.096 | N/A | 0.235 | N/A | 0.559 | N/A |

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
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.251 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.901 | -0.350 | 1.05× |
| Ascend | `tl_addmm_2b353518_kernel` | 1 | 6.038 | -1.212 | 1.20× |
| PTO | `tl_addmm_ea7eb78a_kernel` | 1 | 6.096 | -1.154 | 1.19× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.089 | — | 5.052 | — | 0.853 | — | 2.109 | — | 0.001 | — | 1.936 | — |
| npugraph_ex | 4.076 | -0.013 | 4.942 | -0.110 | 0.850 | -0.003 | 1.946 | -0.164 | 0.001 | 0.000 | 1.695 | -0.241 |
| Ascend | 4.313 | +0.225 | 0.053 | -4.999 | 1.150 | +0.297 | 2.815 | +0.706 | 0.001 | 0.000 | 0.811 | -1.125 |
| PTO | 4.340 | +0.251 | 0.054 | -4.997 | 1.173 | +0.320 | 2.986 | +0.877 | 0.001 | 0.000 | 0.831 | -1.105 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | — | — | — | — | — | — | — | — |
| npugraph_ex | — | — | — | — | — | — | — | — |
| Ascend | 0.055 | N/A | 0.093 | N/A | 0.249 | N/A | 0.535 | N/A |
| PTO | 0.041 | N/A | 0.094 | N/A | 0.249 | N/A | 0.548 | N/A |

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
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 5 | 29.250 | — | — |
| npugraph_ex | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 5 | 26.712 | -2.538 | 1.10× |
| Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 1 | 11.100 | -18.150 | 2.64× |
| PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 1 | 11.150 | -18.100 | 2.62× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.395 | — | 0.148 | — | 0.214 | — | 0.571 | — | 0.001 | — | 8.149 | — |
| npugraph_ex | 1.363 | -0.031 | 0.144 | -0.003 | 0.210 | -0.005 | 0.564 | -0.006 | 0.001 | 0.000 | 7.834 | -0.315 |
| Ascend | 1.366 | -0.028 | 0.145 | -0.003 | 0.210 | -0.004 | 0.470 | -0.101 | 0.001 | 0.000 | 7.962 | -0.187 |
| PTO | 1.377 | -0.017 | 0.146 | -0.002 | 0.212 | -0.003 | 0.481 | -0.090 | 0.001 | 0.000 | 7.998 | -0.151 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 3.344 | — | 3.860 | — | 0.508 | — | 19.086 | — |
| npugraph_ex | 3.271 | -0.073 | 2.559 | -1.301 | 0.620 | +0.113 | 17.618 | -1.467 |
| Ascend | 0.323 | -3.021 | 0.169 | -3.691 | 0.605 | +0.097 | 8.595 | -10.491 |
| PTO | 0.325 | -3.019 | 0.163 | -3.697 | 0.608 | +0.100 | 8.603 | -10.482 |

### Group 12 · Linear + add + layer_norm + Linear + add

- Linear · 模块 `output` · FX 节点 `linear_3` · `clip.py:34`
- add · FX 节点 `residual` · `clip.py:34` · `residual = tokens + self.output(context.transpose(1, 2).reshape(tokens.shape))`
- layer_norm · 模块 `norm2` · FX 节点 `layer_norm_1` · `clip.py:35`
- Linear · 模块 `fc2` · FX 节点 `linear_5` · `clip.py:36`
- add · FX 节点 `add_1` · `clip.py:36` · `return residual + self.fc2(quick_gelu(hidden))`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` × 2<br>`aclnnAdd_AddAiCore_Add` × 2<br>`aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5 | 36.905 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` × 2<br>`aclnnAdd_AddAiCore_Add` × 2<br>`aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5 | 35.765 | -1.141 | 1.03× |
| Ascend | `tl_mm_479823d7_kernel`<br>`tl_add_add_sum_div_add_add_sub_square_sum_a_98a2b272_kernel`<br>`tl_mm_8a6a0d44_kernel`<br>`tl_add_add_add_add_f44e63c6_kernel` | 4 | 28.215 | -8.690 | 1.31× |
| PTO | `tl_mm_db013bbf_kernel`<br>`tl_add_add_sum_div_add_add_sub_square_sum_a_8917ced8_kernel`<br>`tl_mm_4096b027_kernel`<br>`tl_add_add_add_add_0db21bab_kernel` | 4 | 28.666 | -8.239 | 1.29× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 19.445 | — | 21.583 | — | 4.118 | — | 14.352 | — | 0.002 | — | 5.151 | — |
| npugraph_ex | 19.353 | -0.091 | 21.110 | -0.473 | 4.098 | -0.019 | 12.858 | -1.494 | 0.002 | 0.000 | 4.540 | -0.611 |
| Ascend | 19.572 | +0.127 | 0.452 | -21.130 | 5.982 | +1.864 | 19.457 | +5.105 | 0.002 | 0.000 | 1.213 | -3.938 |
| PTO | 19.694 | +0.250 | 0.455 | -21.127 | 5.952 | +1.834 | 19.509 | +5.157 | 0.002 | 0.000 | 1.215 | -3.936 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.753 | — | 2.500 | — | 2.962 | — | 5.137 | — |
| npugraph_ex | 1.004 | +0.251 | 2.666 | +0.166 | 2.549 | -0.413 | 3.875 | -1.262 |
| Ascend | 0.908 | +0.156 | 0.986 | -1.513 | 0.919 | -2.043 | 0.364 | -4.772 |
| PTO | 1.033 | +0.280 | 1.013 | -1.487 | 0.945 | -2.018 | 0.385 | -4.751 |

### Group 13 · Linear + mul + Sigmoid + mul

- Linear · 模块 `fc1` · FX 节点 `hidden` · `clip.py:35`
- mul · FX 节点 `mul` · `pointwise.py:23` · `return x * torch.sigmoid(1.702 * x)`
- Sigmoid · FX 节点 `sigmoid` · `pointwise.py:23` · `return x * torch.sigmoid(1.702 * x)`
- mul · FX 节点 `mul_1` · `pointwise.py:23` · `return x * torch.sigmoid(1.702 * x)`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnMuls_MulAiCore_Mul`<br>`aclnnSigmoid_SigmoidAiCore_Sigmoid`<br>`aclnnMul_MulAiCore_Mul` | 4 | 26.843 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnMuls_MulAiCore_Mul`<br>`aclnnInplaceSigmoid_SigmoidAiCore_Sigmoid`<br>`aclnnInplaceMul_MulAiCore_Mul` | 4 | 25.216 | -1.627 | 1.06× |
| Ascend | `tl_mm_cc2d587e_kernel`<br>`tl_add_add_mul_sigmoid_mul_7511f1f5_kernel` | 2 | 19.675 | -7.168 | 1.36× |
| PTO | `tl_mm_e4d3766c_kernel`<br>`tl_add_add_mul_sigmoid_mul_d2b43faa_kernel` | 2 | 19.613 | -7.230 | 1.37× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 13.583 | — | 11.620 | — | 1.621 | — | 3.838 | — | 0.001 | — | 2.544 | — |
| npugraph_ex | 13.463 | -0.120 | 11.524 | -0.096 | 1.599 | -0.022 | 3.388 | -0.451 | 0.001 | 0.000 | 2.199 | -0.345 |
| Ascend | 13.574 | -0.009 | 0.535 | -11.085 | 1.688 | +0.067 | 7.313 | +3.474 | 0.001 | 0.000 | 0.505 | -2.039 |
| PTO | 13.536 | -0.047 | 0.542 | -11.078 | 1.680 | +0.059 | 7.482 | +3.644 | 0.001 | 0.000 | 0.492 | -2.052 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.923 | — | 2.410 | — | 1.219 | — | 4.003 | — |
| npugraph_ex | 0.984 | +0.061 | 2.229 | -0.182 | 1.175 | -0.044 | 2.705 | -1.298 |
| Ascend | 1.636 | +0.713 | 0.969 | -1.442 | 1.282 | +0.063 | 0.268 | -3.736 |
| PTO | 1.397 | +0.473 | 0.967 | -1.443 | 1.222 | +0.003 | 0.243 | -3.761 |

## transformer/qwen3-0_6b-prefill

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 主报告任务数 | 主报告耗时 (µs) | 主报告加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 43 | 349.761 | 1.00× | 43 | 365.943 | 1.00× | 一致 |
| npugraph_ex | 45 | 363.939 | 0.96× | 45 | 388.642 | 0.94× | 一致 |
| Ascend | 19 | 291.961 | 1.20× | 19 | 299.699 | 1.22× | 一致 |
| PTO | 19 | 294.518 | 1.19× | 19 | 294.682 | 1.24× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 860/860 | 100.0% | ok |
| npugraph_ex | 900/900 | 100.0% | ok |
| Ascend | 380/380 | 100.0% | ok |
| PTO | 380/380 | 100.0% | ok |

- npugraph_ex · 图输入拷贝 24.659 µs/次，计入总耗时，单独统计。
- Ascend · 图输入拷贝 25.650 µs/次，计入总耗时，单独统计。
- PTO · 图输入拷贝 24.519 µs/次，计入总耗时，单独统计。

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
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 6 | 19.784 | — | — |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul`<br>`aclnnInplaceMul_MulAiCore_Mul` | 6 | 19.708 | -0.076 | 1.00× |
| Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_a9e829fa_kernel` | 1 | 4.740 | -15.043 | 4.17× |
| PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_aee30219_kernel` | 1 | 5.483 | -14.301 | 3.61× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.219 | — | 4.466 | — | 1.401 | — | 9.402 | — |
| npugraph_ex | 1.309 | +0.090 | 4.539 | +0.073 | 1.223 | -0.178 | 8.111 | -1.290 |
| Ascend | 1.460 | +0.241 | 0.819 | -3.647 | 0.961 | -0.441 | 0.427 | -8.975 |
| PTO | 1.792 | +0.573 | 1.251 | -3.215 | 0.920 | -0.482 | 0.337 | -9.065 |

### Group 03 · to

- to · 模块 `input_layernorm` · FX 节点 `to` · `qwen3.py:44`

无设备任务。

### Group 04 · Linear

- Linear · 模块 `self_attn.q_proj` · FX 节点 `linear` · `qwen3.py:59`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 29.584 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 30.773 | +1.189 | 0.96× |
| Ascend | `tl_mm_977d9a89_kernel` | 1 | 29.254 | -0.330 | 1.01× |
| PTO | `tl_mm_03450305_kernel` | 1 | 28.688 | -0.896 | 1.03× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 25.552 | — | 16.634 | — | 2.353 | — | 8.264 | — | 0.001 | — | 2.614 | — |
| npugraph_ex | 25.919 | +0.367 | 17.030 | +0.397 | 2.387 | +0.034 | 8.193 | -0.071 | 0.001 | 0.000 | 2.485 | -0.129 |
| Ascend | 25.830 | +0.279 | 1.303 | -15.331 | 3.637 | +1.284 | 16.030 | +7.767 | 0.001 | 0.000 | 0.894 | -1.720 |
| PTO | 25.508 | -0.044 | 1.229 | -15.405 | 3.677 | +1.324 | 16.318 | +8.054 | 0.001 | 0.000 | 1.286 | -1.328 |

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
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 7 | 26.073 | — | — |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnInplaceMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 7 | 25.872 | -0.200 | 1.01× |
| Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_667a503a_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 9.716 | -16.356 | 2.68× |
| PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_531db6e8_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 9.209 | -16.863 | 2.83× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.050 | — | 6.751 | — | 2.557 | — | 12.519 | — |
| npugraph_ex | 2.144 | +0.094 | 6.846 | +0.095 | 2.232 | -0.324 | 10.952 | -1.567 |
| Ascend | 1.876 | -0.174 | 1.938 | -4.813 | 0.912 | -1.644 | 2.517 | -10.002 |
| PTO | 1.483 | -0.566 | 2.142 | -4.609 | 0.877 | -1.680 | 2.715 | -9.804 |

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
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 17.058 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 16.853 | -0.205 | 1.01× |
| Ascend | `tl_mm_77b52018_kernel` | 1 | 15.728 | -1.330 | 1.08× |
| PTO | `tl_mm_f9a2fe57_kernel` | 1 | 15.282 | -1.776 | 1.12× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 13.101 | — | 8.497 | — | 1.745 | — | 5.356 | — | 0.001 | — | 2.471 | — |
| npugraph_ex | 12.962 | -0.139 | 8.448 | -0.048 | 1.727 | -0.019 | 5.459 | +0.102 | 0.001 | 0.000 | 2.366 | -0.104 |
| Ascend | 13.265 | +0.164 | 0.680 | -7.817 | 1.897 | +0.152 | 8.425 | +3.068 | 0.001 | 0.000 | 0.593 | -1.878 |
| PTO | 13.085 | -0.016 | 0.680 | -7.816 | 1.881 | +0.136 | 8.261 | +2.904 | 0.001 | 0.000 | 0.599 | -1.872 |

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
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 7 | 22.643 | — | — |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnInplaceMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 7 | 20.921 | -1.722 | 1.08× |
| Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_122407d0_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 7.864 | -14.778 | 2.88× |
| PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_a78e1db8_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 7.099 | -15.544 | 3.19× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.586 | — | 6.809 | — | 2.323 | — | 11.929 | — |
| npugraph_ex | 1.564 | -0.021 | 6.446 | -0.363 | 2.159 | -0.164 | 10.549 | -1.380 |
| Ascend | 1.418 | -0.168 | 1.370 | -5.440 | 0.767 | -1.556 | 2.616 | -9.313 |
| PTO | 1.085 | -0.501 | 1.517 | -5.292 | 0.732 | -1.591 | 2.758 | -9.170 |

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
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 17.020 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 16.762 | -0.258 | 1.02× |
| Ascend | `tl_mm_77b52018_kernel` | 1 | 14.838 | -2.182 | 1.15× |
| PTO | `tl_mm_f9a2fe57_kernel` | 1 | 14.773 | -2.246 | 1.15× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 13.074 | — | 8.431 | — | 1.741 | — | 5.330 | — | 0.001 | — | 2.471 | — |
| npugraph_ex | 12.994 | -0.080 | 8.385 | -0.045 | 1.731 | -0.011 | 5.328 | -0.002 | 0.001 | 0.000 | 2.327 | -0.145 |
| Ascend | 13.023 | -0.050 | 0.512 | -7.918 | 1.872 | +0.130 | 8.530 | +3.200 | 0.001 | 0.000 | 0.662 | -1.810 |
| PTO | 12.933 | -0.140 | 0.507 | -7.923 | 1.851 | +0.109 | 8.088 | +2.758 | 0.001 | 0.000 | 0.739 | -1.732 |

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
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 6 | 50.954 | — | — |
| npugraph_ex | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 6 | 50.223 | -0.731 | 1.01× |
| Ascend | `tl_logical_not_07b7d0af_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 29.363 | -21.591 | 1.74× |
| PTO | `tl_logical_not_160190b7_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 28.583 | -22.370 | 1.78× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 11.628 | — | 0.435 | — | 0.870 | — | 1.559 | — | 0.001 | — | 11.247 | — |
| npugraph_ex | 11.576 | -0.052 | 0.432 | -0.003 | 0.864 | -0.006 | 1.546 | -0.013 | 0.001 | 0.000 | 9.718 | -1.530 |
| Ascend | 11.335 | -0.293 | 0.423 | -0.012 | 0.833 | -0.037 | 1.672 | +0.113 | 0.001 | 0.000 | 11.265 | +0.017 |
| PTO | 11.287 | -0.341 | 0.421 | -0.013 | 0.832 | -0.038 | 1.652 | +0.093 | 0.001 | 0.000 | 10.084 | -1.163 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 7.892 | — | 4.578 | — | 1.110 | — | 23.648 | — |
| npugraph_ex | 7.859 | -0.034 | 3.779 | -0.800 | 1.134 | +0.024 | 23.634 | -0.015 |
| Ascend | 1.306 | -6.587 | 0.601 | -3.977 | 1.421 | +0.311 | 14.063 | -9.585 |
| PTO | 1.244 | -6.649 | 0.590 | -3.989 | 1.398 | +0.288 | 13.629 | -10.019 |

### Group 18 · Linear

- Linear · 模块 `self_attn.o_proj` · FX 节点 `linear_3` · `qwen3.py:69`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 29.464 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 29.738 | +0.274 | 0.99× |
| Ascend | `tl_mm_20367e4f_kernel` | 1 | 28.284 | -1.180 | 1.04× |
| PTO | `tl_mm_515a7b0c_kernel` | 1 | 27.755 | -1.709 | 1.06× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 25.340 | — | 16.644 | — | 3.395 | — | 10.785 | — | 0.001 | — | 3.339 | — |
| npugraph_ex | 25.331 | -0.009 | 16.734 | +0.091 | 3.394 | -0.001 | 10.637 | -0.149 | 0.001 | 0.000 | 3.238 | -0.101 |
| Ascend | 25.630 | +0.290 | 0.573 | -16.070 | 3.571 | +0.176 | 17.527 | +6.741 | 0.001 | 0.000 | 0.953 | -2.386 |
| PTO | 25.542 | +0.202 | 0.565 | -16.079 | 3.572 | +0.177 | 18.099 | +7.314 | 0.001 | 0.000 | 0.863 | -2.476 |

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
| Eager | `aclnnAdd_AddAiCore_Add` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 8 | 24.936 | — | — |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul`<br>`aclnnInplaceMul_MulAiCore_Mul` | 8 | 23.804 | -1.132 | 1.05× |
| Ascend | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_66060d4c_kernel`<br>`tl_add_add_7b425360_kernel` | 2 | 8.673 | -16.263 | 2.88× |
| PTO | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_0a66146d_kernel`<br>`tl_add_add_76f73f02_kernel` | 2 | 9.304 | -15.632 | 2.68× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.538 | — | 5.996 | — | 3.006 | — | 11.215 | — |
| npugraph_ex | 1.533 | -0.005 | 6.686 | +0.689 | 2.267 | -0.740 | 9.663 | -1.553 |
| Ascend | 1.839 | +0.301 | 1.956 | -4.041 | 1.789 | -1.217 | 1.115 | -10.101 |
| PTO | 1.858 | +0.320 | 2.337 | -3.659 | 1.853 | -1.153 | 0.811 | -10.404 |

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
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3`<br>`aclnnSilu_SiluAiCore_Swish`<br>`aclnnMul_MulAiCore_Mul` | 3 | 47.371 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3`<br>`aclnnSilu_SiluAiCore_Swish`<br>`aclnnInplaceMul_MulAiCore_Mul` | 3 | 47.689 | +0.318 | 0.99× |
| Ascend | `tl_mm_18f4130e_kernel`<br>`tl_neg_exp_add_div_mul_6634622e_kernel` | 2 | 45.876 | -1.495 | 1.03× |
| PTO | `tl_mm_4dd1757b_kernel`<br>`tl_neg_exp_add_div_mul_ad976726_kernel` | 2 | 44.889 | -2.481 | 1.06× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 35.533 | — | 23.048 | — | 2.663 | — | 9.242 | — | 0.001 | — | 2.648 | — |
| npugraph_ex | 35.537 | +0.004 | 23.131 | +0.082 | 2.664 | 0.000 | 9.005 | -0.237 | 0.001 | 0.000 | 2.431 | -0.217 |
| Ascend | 35.842 | +0.310 | 1.663 | -21.386 | 4.224 | +1.561 | 19.697 | +10.455 | 0.001 | 0.000 | 0.914 | -1.734 |
| PTO | 35.909 | +0.376 | 1.623 | -21.425 | 4.216 | +1.553 | 20.057 | +10.815 | 0.001 | 0.000 | 0.912 | -1.736 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.818 | — | 2.458 | — | 1.341 | — | 1.731 | — |
| npugraph_ex | 0.863 | +0.045 | 2.507 | +0.049 | 1.030 | -0.311 | 1.073 | -0.658 |
| Ascend | 2.738 | +1.920 | 2.330 | -0.128 | 2.305 | +0.965 | 0.629 | -1.102 |
| PTO | 2.504 | +1.686 | 2.251 | -0.206 | 2.201 | +0.860 | 0.430 | -1.300 |

### Group 23 · Linear

- Linear · 模块 `mlp.up_proj` · FX 节点 `linear_5` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 39.577 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 39.797 | +0.221 | 0.99× |
| Ascend | `tl_mm_18f4130e_kernel` | 1 | 39.079 | -0.498 | 1.01× |
| PTO | `tl_mm_4dd1757b_kernel` | 1 | 38.880 | -0.696 | 1.02× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 35.468 | — | 22.792 | — | 2.658 | — | 8.874 | — | 0.001 | — | 2.608 | — |
| npugraph_ex | 35.552 | +0.085 | 23.030 | +0.238 | 2.665 | +0.006 | 9.347 | +0.473 | 0.001 | 0.000 | 2.504 | -0.105 |
| Ascend | 35.866 | +0.398 | 1.565 | -21.227 | 4.220 | +1.562 | 16.477 | +7.603 | 0.001 | 0.000 | 1.058 | -1.550 |
| PTO | 35.831 | +0.364 | 1.481 | -21.311 | 4.213 | +1.554 | 16.361 | +7.487 | 0.001 | 0.000 | 1.018 | -1.590 |

### Group 24 · Linear

- Linear · 模块 `mlp.down_proj` · FX 节点 `linear_6` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 41.480 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 41.843 | +0.363 | 0.99× |
| Ascend | `tl_mm_d0dcf733_kernel` | 1 | 40.633 | -0.847 | 1.02× |
| PTO | `tl_mm_99057651_kernel` | 1 | 40.215 | -1.265 | 1.03× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 37.764 | — | 24.695 | — | 5.069 | — | 16.115 | — | 0.001 | — | 4.212 | — |
| npugraph_ex | 37.791 | +0.027 | 24.815 | +0.120 | 5.072 | +0.003 | 16.001 | -0.114 | 0.001 | 0.000 | 4.000 | -0.213 |
| Ascend | 37.930 | +0.166 | 0.589 | -24.106 | 5.266 | +0.197 | 29.403 | +13.288 | 0.001 | 0.000 | 1.101 | -3.111 |
| PTO | 37.978 | +0.213 | 0.612 | -24.084 | 5.304 | +0.235 | 29.956 | +13.841 | 0.001 | 0.000 | 1.068 | -3.144 |

## transformer/qwen3-0_6b-prefill-bf16

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 主报告任务数 | 主报告耗时 (µs) | 主报告加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 51 | 200.382 | 1.00× | 51 | 211.312 | 1.00× | 一致 |
| npugraph_ex | 53 | 193.353 | 1.04× | 53 | 218.785 | 0.97× | 一致 |
| Ascend | 19 | 109.064 | 1.84× | 19 | 114.172 | 1.85× | 一致 |
| PTO | 19 | 113.066 | 1.77× | 19 | 122.294 | 1.73× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 1020/1020 | 100.0% | ok |
| npugraph_ex | 1060/1060 | 100.0% | ok |
| Ascend | 380/380 | 100.0% | ok |
| PTO | 380/380 | 100.0% | ok |

- npugraph_ex · 图输入拷贝 22.808 µs/次，计入总耗时，单独统计。
- Ascend · 图输入拷贝 19.344 µs/次，计入总耗时，单独统计。
- PTO · 图输入拷贝 22.291 µs/次，计入总耗时，单独统计。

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
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 8 | 25.495 | — | — |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnInplaceMul_MulAiCore_Mul` × 2 | 8 | 23.213 | -2.282 | 1.10× |
| Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_d77ae12d_kernel` | 1 | 4.116 | -21.379 | 6.19× |
| PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_0a3fed5c_kernel` | 1 | 4.920 | -20.575 | 5.18× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.949 | — | 4.432 | — | 1.988 | — | 10.970 | — |
| npugraph_ex | 2.236 | +0.286 | 3.636 | -0.795 | 1.832 | -0.155 | 8.511 | -2.459 |
| Ascend | 1.342 | -0.607 | 0.805 | -3.627 | 0.963 | -1.024 | 0.660 | -10.310 |
| PTO | 1.794 | -0.155 | 0.869 | -3.563 | 0.946 | -1.041 | 0.776 | -10.194 |

### Group 02 · Linear

- Linear · 模块 `self_attn.q_proj` · FX 节点 `linear` · `qwen3.py:59`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 6.814 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 6.356 | -0.458 | 1.07× |
| Ascend | `tl_mm_199fd140_kernel` | 1 | 6.253 | -0.561 | 1.09× |
| PTO | `tl_mm_b4b3caac_kernel` | 1 | 6.041 | -0.773 | 1.13× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.960 | — | 4.357 | — | 1.214 | — | 3.735 | — | 0.001 | — | 2.180 | — |
| npugraph_ex | 1.909 | -0.051 | 3.876 | -0.482 | 1.182 | -0.032 | 3.378 | -0.357 | 0.001 | 0.000 | 1.729 | -0.451 |
| Ascend | 2.168 | +0.208 | 0.632 | -3.725 | 1.796 | +0.582 | 4.392 | +0.658 | 0.001 | 0.000 | 0.475 | -1.705 |
| PTO | 2.174 | +0.214 | 0.625 | -3.732 | 1.784 | +0.570 | 4.278 | +0.543 | 0.001 | 0.000 | 0.324 | -1.856 |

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
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 9 | 30.777 | — | — |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnInplaceMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 9 | 27.177 | -3.600 | 1.13× |
| Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_4031ea61_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 8.020 | -22.757 | 3.84× |
| PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_8361915e_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 8.049 | -22.729 | 3.82× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.828 | — | 6.304 | — | 2.653 | — | 14.171 | — |
| npugraph_ex | 2.955 | +0.127 | 5.444 | -0.860 | 2.219 | -0.435 | 11.359 | -2.812 |
| Ascend | 2.016 | -0.813 | 1.550 | -4.754 | 0.787 | -1.866 | 2.393 | -11.778 |
| PTO | 1.891 | -0.938 | 1.610 | -4.694 | 0.781 | -1.872 | 2.493 | -11.678 |

### Group 04 · Linear

- Linear · 模块 `self_attn.k_proj` · FX 节点 `linear_1` · `qwen3.py:60`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 5.708 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 5.371 | -0.337 | 1.06× |
| Ascend | `tl_mm_85f87b75_kernel` | 1 | 4.397 | -1.311 | 1.30× |
| PTO | `tl_mm_f5b87d94_kernel` | 1 | 4.394 | -1.314 | 1.30× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.139 | — | 3.319 | — | 0.907 | — | 2.688 | — | 0.001 | — | 2.131 | — |
| npugraph_ex | 1.126 | -0.012 | 3.241 | -0.077 | 0.897 | -0.010 | 2.611 | -0.077 | 0.001 | 0.000 | 1.876 | -0.255 |
| Ascend | 1.380 | +0.242 | 0.451 | -2.868 | 1.472 | +0.565 | 2.884 | +0.196 | 0.002 | +0.001 | 0.279 | -1.852 |
| PTO | 1.330 | +0.191 | 0.412 | -2.907 | 1.394 | +0.487 | 2.901 | +0.213 | 0.001 | 0.000 | 0.325 | -1.806 |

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
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 9 | 28.384 | — | — |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnInplaceMul_MulAiCore_Mul` × 2<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 9 | 25.932 | -2.452 | 1.09× |
| Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_76821e74_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 6.983 | -21.402 | 4.07× |
| PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_9f186cbc_kernel`<br>`aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2 | 6.809 | -21.576 | 4.17× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.481 | — | 6.139 | — | 2.719 | — | 14.042 | — |
| npugraph_ex | 2.412 | -0.069 | 5.460 | -0.679 | 2.464 | -0.255 | 12.193 | -1.848 |
| Ascend | 1.500 | -0.981 | 1.308 | -4.831 | 0.568 | -2.151 | 2.581 | -11.461 |
| PTO | 1.259 | -1.222 | 1.358 | -4.781 | 0.543 | -2.176 | 2.848 | -11.193 |

### Group 06 · Linear

- Linear · 模块 `self_attn.v_proj` · FX 节点 `linear_2` · `qwen3.py:61`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 5.742 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 5.940 | +0.199 | 0.97× |
| Ascend | `tl_mm_85f87b75_kernel` | 1 | 4.006 | -1.736 | 1.43× |
| PTO | `tl_mm_f5b87d94_kernel` | 1 | 4.060 | -1.681 | 1.41× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.144 | — | 3.363 | — | 0.912 | — | 2.744 | — | 0.001 | — | 2.120 | — |
| npugraph_ex | 1.173 | +0.029 | 3.424 | +0.060 | 0.935 | +0.023 | 2.806 | +0.062 | 0.001 | 0.000 | 2.239 | +0.119 |
| Ascend | 1.339 | +0.195 | 0.390 | -2.973 | 1.380 | +0.468 | 2.715 | -0.029 | 0.001 | 0.000 | 0.433 | -1.688 |
| PTO | 1.336 | +0.192 | 0.390 | -2.973 | 1.332 | +0.421 | 2.722 | -0.022 | 0.001 | 0.000 | 0.500 | -1.621 |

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
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 6 | 38.132 | — | — |
| npugraph_ex | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot`<br>`aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 6 | 37.859 | -0.273 | 1.01× |
| Ascend | `tl_logical_not_07b7d0af_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 16.982 | -21.150 | 2.25× |
| PTO | `tl_logical_not_160190b7_kernel`<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 2 | 20.110 | -18.022 | 1.90× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.931 | — | 0.498 | — | 0.441 | — | 0.922 | — | 0.002 | — | 9.784 | — |
| npugraph_ex | 1.044 | +0.114 | 0.565 | +0.066 | 0.495 | +0.054 | 1.040 | +0.117 | 0.002 | 0.000 | 10.564 | +0.780 |
| Ascend | 0.917 | -0.013 | 0.492 | -0.006 | 0.435 | -0.006 | 1.059 | +0.136 | 0.002 | 0.000 | 9.410 | -0.374 |
| PTO | 1.091 | +0.160 | 0.586 | +0.087 | 0.517 | +0.076 | 1.248 | +0.325 | 0.002 | 0.000 | 11.414 | +1.630 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 8.162 | — | 4.123 | — | 0.735 | — | 21.562 | — |
| npugraph_ex | 8.351 | +0.188 | 3.127 | -0.996 | 0.787 | +0.052 | 20.301 | -1.261 |
| Ascend | 1.817 | -6.346 | 0.598 | -3.525 | 1.103 | +0.368 | 11.047 | -10.515 |
| PTO | 1.607 | -6.556 | 0.584 | -3.540 | 1.151 | +0.416 | 11.262 | -10.300 |

### Group 12 · Linear

- Linear · 模块 `self_attn.o_proj` · FX 节点 `linear_3` · `qwen3.py:69`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 7.573 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 7.655 | +0.081 | 0.99× |
| Ascend | `tl_mm_b0e1869d_kernel` | 1 | 7.068 | -0.505 | 1.07× |
| PTO | `tl_mm_ff0b3395_kernel` | 1 | 6.894 | -0.679 | 1.10× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.213 | — | 2.533 | — | 1.761 | — | 4.707 | — | 0.001 | — | 2.572 | — |
| npugraph_ex | 2.237 | +0.024 | 2.615 | +0.082 | 1.780 | +0.019 | 4.607 | -0.100 | 0.001 | 0.000 | 2.651 | +0.079 |
| Ascend | 2.602 | +0.389 | 0.403 | -2.130 | 2.688 | +0.927 | 5.430 | +0.723 | 0.001 | 0.000 | 0.708 | -1.864 |
| PTO | 2.573 | +0.361 | 0.384 | -2.149 | 2.590 | +0.829 | 5.489 | +0.782 | 0.001 | 0.000 | 0.601 | -1.971 |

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
| Eager | `aclnnAdd_AddAiCore_Add` × 2<br>`aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnMul_MulAiCore_Mul` × 2 | 10 | 30.889 | — | — |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` × 2<br>`aclnnInplaceCopy_CastAiCore_Cast` × 2<br>`aclnnPowTensorScalar_SquareAiCore_Square`<br>`aclnnMean_ReduceMeanAiCore_ReduceMean`<br>`aclnnAdds_AddAiCore_Add`<br>`aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt`<br>`aclnnInplaceMul_MulAiCore_Mul` × 2 | 10 | 26.673 | -4.216 | 1.16× |
| Ascend | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_b11b56cf_kernel`<br>`tl_cast_cast_cast_cast_add_cast_cast_cast_c_2ff50c8d_kernel` | 2 | 7.578 | -23.312 | 4.08× |
| PTO | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_bd116b2d_kernel`<br>`tl_cast_cast_cast_cast_add_cast_cast_cast_c_9e71afdf_kernel` | 2 | 9.234 | -21.656 | 3.35× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.576 | — | 6.116 | — | 3.338 | — | 13.478 | — |
| npugraph_ex | 2.756 | +0.180 | 5.392 | -0.724 | 2.913 | -0.425 | 9.746 | -3.731 |
| Ascend | 2.026 | -0.550 | 1.602 | -4.514 | 1.744 | -1.594 | 1.145 | -12.333 |
| PTO | 3.280 | +0.704 | 1.504 | -4.612 | 1.842 | -1.496 | 1.100 | -12.378 |

### Group 14 · Linear + silu + mul

- Linear · 模块 `mlp.gate_proj` · FX 节点 `linear_4` · `qwen3.py:80`
- silu · 模块 `mlp` · FX 节点 `silu` · `qwen3.py:80`
- mul · 模块 `mlp` · FX 节点 `mul_8` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3`<br>`aclnnSilu_SiluAiCore_Swish`<br>`aclnnMul_MulAiCore_Mul` | 3 | 14.535 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3`<br>`aclnnSilu_SiluAiCore_Swish`<br>`aclnnInplaceMul_MulAiCore_Mul` | 3 | 13.188 | -1.348 | 1.10× |
| Ascend | `tl_mm_1ce5ad41_kernel`<br>`tl_cast_cast_neg_exp_add_div_cast_cast_cast_6560235c_kernel` | 2 | 12.188 | -2.347 | 1.19× |
| PTO | `tl_mm_781bfb8b_kernel`<br>`tl_cast_cast_neg_exp_add_div_cast_cast_cast_bb9560d5_kernel` | 2 | 12.217 | -2.318 | 1.19× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.421 | — | 2.995 | — | 1.633 | — | 4.196 | — | 0.001 | — | 2.335 | — |
| npugraph_ex | 2.416 | -0.006 | 3.014 | +0.019 | 1.629 | -0.004 | 3.775 | -0.422 | 0.001 | 0.000 | 1.897 | -0.438 |
| Ascend | 2.880 | +0.459 | 0.694 | -2.301 | 2.193 | +0.560 | 4.921 | +0.725 | 0.001 | 0.000 | 0.497 | -1.838 |
| PTO | 2.886 | +0.465 | 0.684 | -2.312 | 2.270 | +0.637 | 4.756 | +0.559 | 0.001 | 0.000 | 0.257 | -2.078 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.266 | — | 1.579 | — | 1.003 | — | 1.855 | — |
| npugraph_ex | 1.295 | +0.029 | 1.690 | +0.111 | 0.744 | -0.259 | 0.990 | -0.865 |
| Ascend | 2.953 | +1.687 | 2.041 | +0.462 | 2.618 | +1.615 | 0.396 | -1.459 |
| PTO | 2.983 | +1.717 | 2.100 | +0.521 | 2.571 | +1.568 | 0.352 | -1.503 |

### Group 15 · Linear

- Linear · 模块 `mlp.up_proj` · FX 节点 `linear_5` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 7.687 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 7.313 | -0.373 | 1.05× |
| Ascend | `tl_mm_1ce5ad41_kernel` | 1 | 5.984 | -1.703 | 1.28× |
| PTO | `tl_mm_781bfb8b_kernel` | 1 | 5.740 | -1.947 | 1.34× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 2.413 | — | 2.961 | — | 1.627 | — | 3.815 | — | 0.001 | — | 2.253 | — |
| npugraph_ex | 2.415 | +0.002 | 3.009 | +0.048 | 1.626 | -0.001 | 3.663 | -0.152 | 0.001 | 0.000 | 2.021 | -0.232 |
| Ascend | 2.901 | +0.488 | 0.761 | -2.200 | 2.470 | +0.843 | 3.863 | +0.048 | 0.001 | 0.000 | 0.807 | -1.446 |
| PTO | 2.830 | +0.418 | 0.771 | -2.190 | 2.440 | +0.813 | 3.850 | +0.035 | 0.001 | 0.000 | 0.434 | -1.820 |

### Group 16 · Linear

- Linear · 模块 `mlp.down_proj` · FX 节点 `linear_6` · `qwen3.py:80`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 9.575 | — | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 1 | 9.299 | -0.276 | 1.03× |
| Ascend | `tl_mm_d0f45704_kernel` | 1 | 11.254 | +1.679 | 0.85× |
| PTO | `tl_mm_58806232_kernel` | 1 | 11.536 | +1.961 | 0.83× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 3.322 | — | 2.542 | — | 2.643 | — | 6.633 | — | 0.001 | — | 3.112 | — |
| npugraph_ex | 3.210 | -0.113 | 2.526 | -0.016 | 2.554 | -0.089 | 6.385 | -0.247 | 0.001 | 0.000 | 2.633 | -0.480 |
| Ascend | 3.727 | +0.404 | 0.413 | -2.129 | 3.821 | +1.177 | 9.630 | +2.997 | 0.001 | 0.000 | 0.838 | -2.275 |
| PTO | 3.772 | +0.449 | 0.459 | -2.084 | 3.796 | +1.153 | 9.938 | +3.306 | 0.001 | 0.000 | 0.705 | -2.407 |
