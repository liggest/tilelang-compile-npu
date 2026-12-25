# 算子组与流水线分析 · transformer · ACLGraph

[ACLGraph性能报告](report_npugraph.md) · [算子分析表格](op_table_npugraph.md)

FP32 测例于 2026-12-25 在 6 号卡采集，使用 `644e8cb` 加短 M 块搬运和 UB 预算修复。Qwen3 BF16 同日在 0 号卡采集，另含 BF16 投影分块和 K 流水修复。分组仅列通过校验的后端，Triton-Ascend 的录图和精度问题见主报告。

主报告和诊断各采集 20 次 forward，kernel 名称、核类型和 Block 数逐条一致。分组耗时和流水线数据来自诊断采集。诊断时跟踪 FX 节点替换和原生注意力调用，按同一组原始算子比较各后端。

Qwen3 的 Q、K 分别成组，每组包含按 head 的 RMSNorm 和 RoPE。两种精度下，TileLang Ascend 和 PTO 在每组都只执行一个 kernel。图输入拷贝单独列出，计入总耗时。

耗时单位为 µs。加速比 = 同轮采集的 Eager 耗时 / 后端耗时，Δ = 后端 − Eager。流水线可并行，耗时不能直接相加。— 表示不适用或基准项，N/A 表示无可比较的基准或缺少数据。

## transformer/clip-vit-b32

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 主报告任务数 | 主报告耗时 (µs) | 主报告加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 18 | 105.793 | 1.00× | 18 | 110.687 | 1.00× | 一致 |
| npugraph_ex | 18 | 99.291 | 1.07× | 18 | 104.874 | 1.06× | 一致 |
| Ascend | 10 | 71.289 | 1.48× | 10 | 74.795 | 1.48× | 一致 |
| PTO | 10 | 73.251 | 1.44× | 10 | 77.493 | 1.43× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 360/360 | 100.0% | ok |
| npugraph_ex | 360/360 | 100.0% | ok |
| Ascend | 200/200 | 100.0% | ok |
| PTO | 200/200 | 100.0% | ok |

- Ascend · 图输入拷贝 5.350 µs/次，计入总耗时，单独统计。
- PTO · 图输入拷贝 5.469 µs/次，计入总耗时，单独统计。

### Group 01 · layer_norm

- layer_norm · 模块 `norm1` · FX 节点 `x` · `clip.py:28`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 1 | 5.261 | — | — |
| npugraph_ex | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 1 | 5.622 | +0.361 | 0.94× |
| Ascend | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_51b31d04_kernel` | 1 | 2.696 | -2.566 | 1.95× |
| PTO | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_f793dcf6_kernel` | 1 | 2.709 | -2.552 | 1.94× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.420 | — | 0.954 | — | 1.740 | — | 2.675 | — |
| npugraph_ex | 0.542 | +0.122 | 1.501 | +0.547 | 1.558 | -0.182 | 1.968 | -0.707 |
| Ascend | 0.897 | +0.477 | 0.234 | -0.719 | 0.428 | -1.313 | 0.183 | -2.492 |
| PTO | 0.865 | +0.444 | 0.269 | -0.684 | 0.416 | -1.324 | 0.245 | -2.430 |

### Group 02 · Linear

- Linear · 模块 `query` · FX 节点 `linear` · `clip.py:30`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 7.074 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.973 | -0.101 | 1.01× |
| Ascend | `tl_addmm_2b353518_kernel` | 1 | 6.340 | -0.734 | 1.12× |
| PTO | `tl_addmm_ea7eb78a_kernel` | 1 | 6.306 | -0.768 | 1.12× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.066 | — | 5.198 | — | 0.848 | — | 2.537 | — | 0.001 | — | 1.621 | — |
| npugraph_ex | 4.041 | -0.025 | 4.862 | -0.335 | 0.843 | -0.005 | 2.168 | -0.369 | 0.001 | 0.000 | 1.278 | -0.343 |
| Ascend | 4.274 | +0.208 | 0.051 | -5.146 | 1.366 | +0.518 | 4.350 | +1.813 | 0.001 | 0.000 | 0.502 | -1.118 |
| PTO | 4.248 | +0.183 | 0.053 | -5.145 | 1.314 | +0.466 | 4.104 | +1.568 | 0.001 | 0.000 | 0.645 | -0.975 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | — | — | — | — | — | — | — | — |
| npugraph_ex | — | — | — | — | — | — | — | — |
| Ascend | 0.055 | N/A | 0.098 | N/A | 0.168 | N/A | 0.311 | N/A |
| PTO | 0.041 | N/A | 0.098 | N/A | 0.166 | N/A | 0.416 | N/A |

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
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.887 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.521 | -0.366 | 1.06× |
| Ascend | `tl_addmm_2b353518_kernel` | 1 | 6.022 | -0.865 | 1.14× |
| PTO | `tl_addmm_ea7eb78a_kernel` | 1 | 6.173 | -0.714 | 1.12× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.085 | — | 4.990 | — | 0.852 | — | 2.106 | — | 0.001 | — | 1.640 | — |
| npugraph_ex | 4.070 | -0.015 | 4.907 | -0.083 | 0.849 | -0.003 | 1.952 | -0.153 | 0.001 | 0.000 | 1.353 | -0.287 |
| Ascend | 4.301 | +0.216 | 0.053 | -4.937 | 1.145 | +0.293 | 2.852 | +0.746 | 0.001 | 0.000 | 0.798 | -0.841 |
| PTO | 4.290 | +0.205 | 0.054 | -4.937 | 1.147 | +0.294 | 2.897 | +0.791 | 0.001 | 0.000 | 0.947 | -0.693 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | — | — | — | — | — | — | — | — |
| npugraph_ex | — | — | — | — | — | — | — | — |
| Ascend | 0.055 | N/A | 0.102 | N/A | 0.222 | N/A | 0.531 | N/A |
| PTO | 0.041 | N/A | 0.099 | N/A | 0.223 | N/A | 0.672 | N/A |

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
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.923 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 1 | 6.515 | -0.407 | 1.06× |
| Ascend | `tl_addmm_2b353518_kernel` | 1 | 6.022 | -0.901 | 1.15× |
| PTO | `tl_addmm_ea7eb78a_kernel` | 1 | 6.135 | -0.788 | 1.13× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 4.081 | — | 5.016 | — | 0.851 | — | 2.145 | — | 0.001 | — | 1.644 | — |
| npugraph_ex | 4.064 | -0.017 | 4.906 | -0.110 | 0.848 | -0.004 | 1.968 | -0.177 | 0.001 | 0.000 | 1.351 | -0.293 |
| Ascend | 4.286 | +0.205 | 0.053 | -4.963 | 1.142 | +0.291 | 2.821 | +0.676 | 0.001 | 0.000 | 0.815 | -0.829 |
| PTO | 4.283 | +0.202 | 0.054 | -4.962 | 1.139 | +0.288 | 2.818 | +0.673 | 0.001 | 0.000 | 0.928 | -0.716 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | — | — | — | — | — | — | — | — |
| npugraph_ex | — | — | — | — | — | — | — | — |
| Ascend | 0.055 | N/A | 0.096 | N/A | 0.222 | N/A | 0.522 | N/A |
| PTO | 0.041 | N/A | 0.094 | N/A | 0.222 | N/A | 0.641 | N/A |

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
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 5 | 22.416 | — | — |
| npugraph_ex | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3<br>`aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore`<br>`aclnnInplaceCopy_TransposeAiCore_Transpose` | 5 | 19.850 | -2.567 | 1.13× |
| Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 1 | 5.836 | -16.580 | 3.84× |
| PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 1 | 5.898 | -16.518 | 3.80× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 1.400 | — | 0.148 | — | 0.215 | — | 0.578 | — | 0.001 | — | 3.340 | — |
| npugraph_ex | 1.347 | -0.053 | 0.143 | -0.006 | 0.207 | -0.008 | 0.564 | -0.014 | 0.001 | 0.000 | 3.162 | -0.179 |
| Ascend | 1.329 | -0.071 | 0.141 | -0.007 | 0.204 | -0.011 | 0.467 | -0.111 | 0.001 | 0.000 | 3.101 | -0.239 |
| PTO | 1.327 | -0.074 | 0.140 | -0.008 | 0.204 | -0.011 | 0.460 | -0.118 | 0.001 | 0.000 | 3.249 | -0.091 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 3.368 | — | 4.248 | — | 0.534 | — | 10.805 | — |
| npugraph_ex | 3.329 | -0.039 | 2.746 | -1.502 | 0.652 | +0.118 | 9.314 | -1.491 |
| Ascend | 0.274 | -3.094 | 0.168 | -4.080 | 0.629 | +0.095 | 3.156 | -7.649 |
| PTO | 0.273 | -3.095 | 0.169 | -4.079 | 0.646 | +0.111 | 3.214 | -7.591 |

### Group 12 · Linear + add + layer_norm + Linear + add

- Linear · 模块 `output` · FX 节点 `linear_3` · `clip.py:34`
- add · FX 节点 `residual` · `clip.py:34` · `residual = tokens + self.output(context.transpose(1, 2).reshape(tokens.shape))`
- layer_norm · 模块 `norm2` · FX 节点 `layer_norm_1` · `clip.py:35`
- Linear · 模块 `fc2` · FX 节点 `linear_5` · `clip.py:36`
- add · FX 节点 `add_1` · `clip.py:36` · `return residual + self.fc2(quick_gelu(hidden))`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` × 2<br>`aclnnAdd_AddAiCore_Add` × 2<br>`aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5 | 35.850 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` × 2<br>`aclnnAdd_AddAiCore_Add` × 2<br>`aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5 | 34.694 | -1.155 | 1.03× |
| Ascend | `tl_mm_479823d7_kernel`<br>`tl_add_add_sum_div_add_add_sub_square_sum_a_98a2b272_kernel`<br>`tl_mm_add_add_add_add_db5af180_kernel` | 3 | 25.904 | -9.946 | 1.38× |
| PTO | `tl_mm_db013bbf_kernel`<br>`tl_add_add_sum_div_add_add_sub_square_sum_a_8917ced8_kernel`<br>`tl_mm_add_add_add_add_a4b28b92_kernel` | 3 | 26.164 | -9.686 | 1.37× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 19.435 | — | 21.601 | — | 4.115 | — | 14.579 | — | 0.002 | — | 4.531 | — |
| npugraph_ex | 19.397 | -0.038 | 21.238 | -0.364 | 4.108 | -0.008 | 12.742 | -1.837 | 0.002 | 0.000 | 3.935 | -0.596 |
| Ascend | 19.670 | +0.235 | 0.205 | -21.397 | 5.513 | +1.397 | 17.554 | +2.975 | 0.002 | 0.000 | 1.365 | -3.165 |
| PTO | 19.707 | +0.272 | 0.204 | -21.398 | 5.437 | +1.322 | 17.433 | +2.854 | 0.002 | 0.000 | 1.545 | -2.986 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.729 | — | 2.521 | — | 2.967 | — | 4.428 | — |
| npugraph_ex | 1.062 | +0.333 | 2.640 | +0.120 | 2.440 | -0.527 | 3.091 | -1.337 |
| Ascend | 0.915 | +0.186 | 0.735 | -1.786 | 0.686 | -2.281 | 0.651 | -3.776 |
| PTO | 1.030 | +0.302 | 0.741 | -1.779 | 0.676 | -2.291 | 0.771 | -3.657 |

### Group 13 · Linear + mul + Sigmoid + mul

- Linear · 模块 `fc1` · FX 节点 `hidden` · `clip.py:35`
- mul · FX 节点 `mul` · `pointwise.py:23` · `return x * torch.sigmoid(1.702 * x)`
- Sigmoid · FX 节点 `sigmoid` · `pointwise.py:23` · `return x * torch.sigmoid(1.702 * x)`
- mul · FX 节点 `mul_1` · `pointwise.py:23` · `return x * torch.sigmoid(1.702 * x)`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnMuls_MulAiCore_Mul`<br>`aclnnSigmoid_SigmoidAiCore_Sigmoid`<br>`aclnnMul_MulAiCore_Mul` | 4 | 26.276 | — | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3`<br>`aclnnMuls_MulAiCore_Mul`<br>`aclnnInplaceSigmoid_SigmoidAiCore_Sigmoid`<br>`aclnnInplaceMul_MulAiCore_Mul` | 4 | 24.699 | -1.578 | 1.06× |
| Ascend | `tl_mm_add_add_mul_sigmoid_mul_22c04ba6_kernel` | 1 | 16.626 | -9.650 | 1.58× |
| PTO | `tl_mm_add_add_mul_sigmoid_mul_6298dbe3_kernel` | 1 | 18.638 | -7.638 | 1.41× |

**Cube 流水线耗时 (µs)**

| 后端 | MAC | Δ MAC | FIXPIPE | Δ FIXPIPE | MTE1 | Δ MTE1 | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 13.505 | — | 11.486 | — | 1.602 | — | 3.714 | — | 0.001 | — | 2.277 | — |
| npugraph_ex | 13.470 | -0.035 | 11.508 | +0.021 | 1.600 | -0.003 | 3.403 | -0.311 | 0.001 | 0.000 | 1.908 | -0.369 |
| Ascend | 13.880 | +0.375 | 0.102 | -11.384 | 1.728 | +0.126 | 6.982 | +3.267 | 0.001 | 0.000 | 0.505 | -1.772 |
| PTO | 13.801 | +0.296 | 0.102 | -11.384 | 1.712 | +0.109 | 6.922 | +3.207 | 0.001 | 0.000 | 0.539 | -1.738 |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 | SCALAR | Δ SCALAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 0.964 | — | 2.444 | — | 1.218 | — | 3.597 | — |
| npugraph_ex | 1.013 | +0.049 | 2.234 | -0.210 | 1.176 | -0.042 | 2.121 | -1.476 |
| Ascend | 0.811 | -0.153 | 0.122 | -2.321 | 0.321 | -0.896 | 0.545 | -3.052 |
| PTO | 2.745 | +1.781 | 0.122 | -2.322 | 0.323 | -0.894 | 0.606 | -2.991 |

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
