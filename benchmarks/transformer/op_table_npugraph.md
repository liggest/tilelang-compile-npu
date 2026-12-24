# 算子分析表格 · transformer · ACLGraph

[ACLGraph 性能报告](report_npugraph.md)

总表和分组均取诊断采集的每次 forward 均值。算子个数按 kernel 执行次数统计。组号沿用[详细报告](op_analysis_npugraph.md)，省略无设备任务的组。

加速比 = 同一测例或组内的 Eager kernel 总耗时 / 该后端 kernel 总耗时。耗时先汇总再取三位小数。

MTE2、MTE3、SCALAR 分别合计 Cube 和 Vector 的同名流水线耗时。— 表示不适用，N/A 表示数据缺失。

## transformer/clip-vit-b32

| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |
| --- | ---: | ---: | ---: |
| Eager | 18 | 120.639 | 1.00x |
| npugraph_ex | 18 | 114.694 | 1.05x |
| Triton | N/A | N/A | N/A |
| TileLang Ascend | 12 | 89.939 | 1.34x |
| TileLang PTO | 12 | 90.193 | 1.34x |

Triton 诊断失败，未列入分组。 TileLang Ascend 的图输入拷贝 9.711 μs 仅计入总表。 TileLang PTO 的图输入拷贝 9.662 μs 仅计入总表。

### 第 01 组 · layer_norm

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5.735 | 1.00x | — | — | — | 0.963 | 1.807 | 0.407 | 3.239 |
| npugraph_ex | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 6.006 | 0.95x | — | — | — | 1.519 | 1.614 | 0.552 | 2.574 |
| TileLang Ascend | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_51b31d04_kernel` | 2.721 | 2.11x | — | — | — | 0.238 | 0.453 | 0.888 | 0.188 |
| TileLang PTO | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_f793dcf6_kernel` | 2.702 | 2.12x | — | — | — | 0.239 | 0.461 | 0.877 | 0.174 |

### 第 02 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.430 | 1.00x | 4.076 | 5.225 | 0.850 | 2.493 | 0.001 | — | 1.947 |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.236 | 1.03x | 4.021 | 4.878 | 0.839 | 2.159 | 0.001 | — | 1.616 |
| TileLang Ascend | `tl_addmm_2b353518_kernel` | 6.453 | 1.15x | 4.316 | 0.051 | 1.404 | 4.596 | 0.184 | 0.055 | 0.804 |
| TileLang PTO | `tl_addmm_ea7eb78a_kernel` | 6.286 | 1.18x | 4.202 | 0.052 | 1.343 | 4.250 | 0.183 | 0.041 | 0.802 |

### 第 05 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.225 | 1.00x | 4.081 | 5.016 | 0.851 | 2.079 | 0.001 | — | 1.949 |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.859 | 1.05x | 4.054 | 4.925 | 0.846 | 1.954 | 0.001 | — | 1.673 |
| TileLang Ascend | `tl_addmm_2b353518_kernel` | 6.026 | 1.20x | 4.311 | 0.053 | 1.148 | 2.945 | 0.238 | 0.055 | 1.325 |
| TileLang PTO | `tl_addmm_ea7eb78a_kernel` | 6.018 | 1.20x | 4.302 | 0.054 | 1.157 | 3.027 | 0.236 | 0.041 | 1.350 |

### 第 08 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.251 | 1.00x | 4.089 | 5.052 | 0.853 | 2.109 | 0.001 | — | 1.936 |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.901 | 1.05x | 4.076 | 4.942 | 0.850 | 1.946 | 0.001 | — | 1.695 |
| TileLang Ascend | `tl_addmm_2b353518_kernel` | 6.038 | 1.20x | 4.313 | 0.053 | 1.150 | 2.908 | 0.250 | 0.055 | 1.346 |
| TileLang PTO | `tl_addmm_ea7eb78a_kernel` | 6.096 | 1.19x | 4.340 | 0.054 | 1.173 | 3.080 | 0.251 | 0.041 | 1.380 |

### 第 11 组 · scaled_dot_product_attention + transpose + reshape

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 13.005 |  | — | — | — | 2.755 | 0.009 | 2.036 | 7.691 |
| Eager | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 11.409 |  | 1.395 | 0.148 | 0.214 | 0.798 | 0.496 | 0.319 | 16.884 |
| Eager | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 4.836 |  | — | — | — | 0.878 | 0.003 | 0.989 | 2.659 |
| Eager | 单算子汇总 | 29.250 | 1.00x | 1.395 | 0.148 | 0.214 | 4.431 | 0.509 | 3.344 | 27.235 |
| npugraph_ex | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 11.775 |  | — | — | — | 1.790 | 0.009 | 2.004 | 6.870 |
| npugraph_ex | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 10.842 |  | 1.363 | 0.144 | 0.210 | 0.756 | 0.609 | 0.338 | 16.302 |
| npugraph_ex | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 4.095 |  | — | — | — | 0.578 | 0.003 | 0.929 | 2.280 |
| npugraph_ex | npugraph_ex 汇总 | 26.712 | 1.10x | 1.363 | 0.144 | 0.210 | 3.124 | 0.621 | 3.271 | 25.452 |
| TileLang Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 11.100 | 2.64x | 1.366 | 0.145 | 0.210 | 0.640 | 0.606 | 0.323 | 16.557 |
| TileLang PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 11.150 | 2.62x | 1.377 | 0.146 | 0.212 | 0.644 | 0.609 | 0.325 | 16.601 |

### 第 12 组 · Linear + add + layer_norm + Linear + add

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.417 |  | 4.073 | 5.213 | 0.850 | 2.542 | 0.001 | — | 1.942 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.696 |  | — | — | — | 0.811 | 0.625 | 0.092 | 0.998 |
| Eager | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5.746 |  | — | — | — | 0.999 | 1.785 | 0.557 | 2.981 |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 18.666 |  | 15.371 | 16.369 | 3.268 | 11.810 | 0.001 | — | 3.210 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.379 |  | — | — | — | 0.689 | 0.553 | 0.104 | 1.158 |
| Eager | 单算子汇总 | 36.905 | 1.00x | 19.445 | 21.583 | 4.118 | 16.852 | 2.964 | 0.753 | 10.288 |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.031 |  | 4.016 | 5.102 | 0.838 | 2.431 | 0.001 | — | 1.666 |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` | 2.506 |  | — | — | — | 0.880 | 0.644 | 0.093 | 0.528 |
| npugraph_ex | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5.953 |  | — | — | — | 1.079 | 1.631 | 0.812 | 2.605 |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 18.457 |  | 15.338 | 16.008 | 3.261 | 10.427 | 0.001 | — | 2.874 |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` | 1.819 |  | — | — | — | 0.707 | 0.274 | 0.099 | 0.742 |
| npugraph_ex | npugraph_ex 汇总 | 35.765 | 1.03x | 19.353 | 21.110 | 4.098 | 15.524 | 2.551 | 1.004 | 8.415 |
| TileLang Ascend | `tl_mm_479823d7_kernel` | 5.745 |  | 4.095 | 0.154 | 1.187 | 3.662 | 0.001 | — | 0.324 |
| TileLang Ascend | `tl_add_add_sum_div_add_add_sub_square_sum_a_98a2b272_kernel` | 2.869 |  | — | — | — | 0.476 | 0.452 | 0.816 | 0.182 |
| TileLang Ascend | `tl_mm_8a6a0d44_kernel` | 17.393 |  | 15.476 | 0.299 | 4.795 | 15.796 | 0.001 | — | 0.889 |
| TileLang Ascend | `tl_add_add_add_add_f44e63c6_kernel` | 2.209 |  | — | — | — | 0.510 | 0.467 | 0.093 | 0.182 |
| TileLang Ascend | TileLang Ascend 汇总 | 28.215 | 1.31x | 19.572 | 0.452 | 5.982 | 20.444 | 0.921 | 0.908 | 1.578 |
| TileLang PTO | `tl_mm_db013bbf_kernel` | 5.935 |  | 4.196 | 0.154 | 1.190 | 3.660 | 0.001 | — | 0.331 |
| TileLang PTO | `tl_add_add_sum_div_add_add_sub_square_sum_a_8917ced8_kernel` | 3.058 |  | — | — | — | 0.504 | 0.475 | 0.946 | 0.198 |
| TileLang PTO | `tl_mm_4096b027_kernel` | 17.455 |  | 15.498 | 0.301 | 4.761 | 15.850 | 0.001 | — | 0.884 |
| TileLang PTO | `tl_add_add_add_add_0db21bab_kernel` | 2.219 |  | — | — | — | 0.509 | 0.469 | 0.087 | 0.187 |
| TileLang PTO | TileLang PTO 汇总 | 28.666 | 1.29x | 19.694 | 0.455 | 5.952 | 20.522 | 0.947 | 1.033 | 1.601 |

### 第 13 组 · Linear + mul + Sigmoid + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 18.051 |  | 13.583 | 11.620 | 1.621 | 3.838 | 0.001 | — | 2.544 |
| Eager | `aclnnMuls_MulAiCore_Mul` | 3.078 |  | — | — | — | 0.805 | 0.644 | 0.477 | 1.193 |
| Eager | `aclnnSigmoid_SigmoidAiCore_Sigmoid` | 3.384 |  | — | — | — | 0.905 | 0.205 | 0.250 | 1.629 |
| Eager | `aclnnMul_MulAiCore_Mul` | 2.330 |  | — | — | — | 0.701 | 0.370 | 0.197 | 1.182 |
| Eager | 单算子汇总 | 26.843 | 1.00x | 13.583 | 11.620 | 1.621 | 6.249 | 1.220 | 0.923 | 6.548 |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 17.521 |  | 13.463 | 11.524 | 1.599 | 3.388 | 0.001 | — | 2.199 |
| npugraph_ex | `aclnnMuls_MulAiCore_Mul` | 2.403 |  | — | — | — | 0.926 | 0.358 | 0.502 | 0.748 |
| npugraph_ex | `aclnnInplaceSigmoid_SigmoidAiCore_Sigmoid` | 3.305 |  | — | — | — | 0.626 | 0.199 | 0.292 | 1.262 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 1.987 |  | — | — | — | 0.677 | 0.618 | 0.190 | 0.695 |
| npugraph_ex | npugraph_ex 汇总 | 25.216 | 1.06x | 13.463 | 11.524 | 1.599 | 5.616 | 1.176 | 0.984 | 4.905 |
| TileLang Ascend | `tl_mm_cc2d587e_kernel` | 15.776 |  | 13.574 | 0.535 | 1.688 | 7.313 | 0.001 | — | 0.505 |
| TileLang Ascend | `tl_add_add_mul_sigmoid_mul_7511f1f5_kernel` | 3.899 |  | — | — | — | 0.969 | 1.282 | 1.636 | 0.268 |
| TileLang Ascend | TileLang Ascend 汇总 | 19.675 | 1.36x | 13.574 | 0.535 | 1.688 | 8.282 | 1.283 | 1.636 | 0.773 |
| TileLang PTO | `tl_mm_e4d3766c_kernel` | 15.719 |  | 13.536 | 0.542 | 1.680 | 7.482 | 0.001 | — | 0.492 |
| TileLang PTO | `tl_add_add_mul_sigmoid_mul_d2b43faa_kernel` | 3.894 |  | — | — | — | 0.967 | 1.222 | 1.397 | 0.243 |
| TileLang PTO | TileLang PTO 汇总 | 19.613 | 1.37x | 13.536 | 0.542 | 1.680 | 8.450 | 1.223 | 1.397 | 0.735 |

## transformer/qwen3-0_6b-prefill

| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |
| --- | ---: | ---: | ---: |
| Eager | 43 | 365.943 | 1.00x |
| npugraph_ex | 45 | 388.642 | 0.94x |
| Triton | N/A | N/A | N/A |
| TileLang Ascend | 19 | 299.699 | 1.22x |
| TileLang PTO | 19 | 294.682 | 1.24x |

npugraph_ex 的图输入拷贝 24.659 μs 仅计入总表。 Triton 诊断失败，未列入分组。 TileLang Ascend 的图输入拷贝 25.650 μs 仅计入总表。 TileLang PTO 的图输入拷贝 24.519 μs 仅计入总表。

### 第 02 组 · square + mean + add + rsqrt + mul + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.822 |  | — | — | — | 0.405 | 0.368 | 0.081 | 1.240 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 5.658 |  | — | — | — | 1.018 | 0.201 | 0.239 | 2.717 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.351 |  | — | — | — | 0.127 | 0.103 | 0.150 | 0.647 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.488 |  | — | — | — | 0.124 | 0.100 | 0.088 | 0.769 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.685 |  | — | — | — | 1.795 | 0.334 | 0.245 | 1.994 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.780 |  | — | — | — | 0.995 | 0.296 | 0.415 | 2.034 |
| Eager | 单算子汇总 | 19.784 | 1.00x | — | — | — | 4.466 | 1.401 | 1.219 | 9.402 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 3.118 |  | — | — | — | 0.266 | 0.191 | 0.159 | 0.633 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 5.563 |  | — | — | — | 0.944 | 0.189 | 0.260 | 2.498 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.332 |  | — | — | — | 0.130 | 0.105 | 0.146 | 0.601 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.401 |  | — | — | — | 0.127 | 0.104 | 0.096 | 0.605 |
| npugraph_ex | `aclnnMul_MulAiCore_Mul` | 4.481 |  | — | — | — | 1.905 | 0.337 | 0.248 | 1.860 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.812 |  | — | — | — | 1.166 | 0.297 | 0.400 | 1.914 |
| npugraph_ex | npugraph_ex 汇总 | 19.708 | 1.00x | — | — | — | 4.539 | 1.223 | 1.309 | 8.111 |
| TileLang Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_a9e829fa_kernel` | 4.740 | 4.17x | — | — | — | 0.819 | 0.961 | 1.460 | 0.427 |
| TileLang PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_aee30219_kernel` | 5.483 | 3.61x | — | — | — | 1.251 | 0.920 | 1.792 | 0.337 |

### 第 04 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 29.584 | 1.00x | 25.552 | 16.634 | 2.353 | 8.264 | 0.001 | — | 2.614 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 30.773 | 0.96x | 25.919 | 17.030 | 2.387 | 8.193 | 0.001 | — | 2.485 |
| TileLang Ascend | `tl_mm_977d9a89_kernel` | 29.254 | 1.01x | 25.830 | 1.303 | 3.637 | 16.030 | 0.001 | — | 0.894 |
| TileLang PTO | `tl_mm_03450305_kernel` | 28.688 | 1.03x | 25.508 | 1.229 | 3.677 | 16.318 | 0.001 | — | 1.286 |

### 第 05 组 · view + square + mean + add + rsqrt + mul + mul + npu_rotary_mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 3.231 |  | — | — | — | 0.596 | 0.495 | 0.110 | 1.578 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.253 |  | — | — | — | 0.889 | 0.272 | 0.291 | 2.322 |
| Eager | `aclnnAdds_AddAiCore_Add` | 2.038 |  | — | — | — | 0.242 | 0.484 | 0.318 | 0.866 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.802 |  | — | — | — | 0.154 | 0.114 | 0.329 | 0.792 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.875 |  | — | — | — | 1.962 | 0.339 | 0.264 | 2.107 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.372 |  | — | — | — | 1.819 | 0.460 | 0.265 | 2.009 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 5.503 |  | — | — | — | 1.090 | 0.391 | 0.472 | 2.845 |
| Eager | 单算子汇总 | 26.073 | 1.00x | — | — | — | 6.751 | 2.557 | 2.050 | 12.519 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 3.102 |  | — | — | — | 0.531 | 0.472 | 0.118 | 0.635 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.977 |  | — | — | — | 1.008 | 0.210 | 0.336 | 2.221 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.709 |  | — | — | — | 0.275 | 0.219 | 0.288 | 0.819 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 2.085 |  | — | — | — | 0.166 | 0.135 | 0.356 | 0.645 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 5.019 |  | — | — | — | 1.970 | 0.462 | 0.266 | 2.140 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 4.353 |  | — | — | — | 1.916 | 0.344 | 0.266 | 2.015 |
| npugraph_ex | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 5.627 |  | — | — | — | 0.980 | 0.390 | 0.514 | 2.478 |
| npugraph_ex | npugraph_ex 汇总 | 25.872 | 1.01x | — | — | — | 6.846 | 2.232 | 2.144 | 10.952 |
| TileLang Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_667a503a_kernel` | 4.899 |  | — | — | — | 0.718 | 0.547 | 1.517 | 0.300 |
| TileLang Ascend | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.817 |  | — | — | — | 1.220 | 0.365 | 0.359 | 2.216 |
| TileLang Ascend | TileLang Ascend 汇总 | 9.716 | 2.68x | — | — | — | 1.938 | 0.912 | 1.876 | 2.517 |
| TileLang PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_531db6e8_kernel` | 3.640 |  | — | — | — | 0.782 | 0.495 | 1.064 | 0.253 |
| TileLang PTO | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 5.570 |  | — | — | — | 1.360 | 0.382 | 0.420 | 2.462 |
| TileLang PTO | TileLang PTO 汇总 | 9.209 | 2.83x | — | — | — | 2.142 | 0.877 | 1.483 | 2.715 |

### 第 08 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 17.058 | 1.00x | 13.101 | 8.497 | 1.745 | 5.356 | 0.001 | — | 2.471 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 16.853 | 1.01x | 12.962 | 8.448 | 1.727 | 5.459 | 0.001 | — | 2.366 |
| TileLang Ascend | `tl_mm_77b52018_kernel` | 15.728 | 1.08x | 13.265 | 0.680 | 1.897 | 8.425 | 0.001 | — | 0.593 |
| TileLang PTO | `tl_mm_f9a2fe57_kernel` | 15.282 | 1.12x | 13.085 | 0.680 | 1.881 | 8.261 | 0.001 | — | 0.599 |

### 第 09 组 · view + square + mean + add + rsqrt + mul + mul + npu_rotary_mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.711 |  | — | — | — | 0.569 | 0.298 | 0.077 | 1.292 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.358 |  | — | — | — | 0.984 | 0.191 | 0.244 | 2.102 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.798 |  | — | — | — | 0.256 | 0.404 | 0.262 | 0.885 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.919 |  | — | — | — | 0.339 | 0.307 | 0.302 | 0.709 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.372 |  | — | — | — | 2.076 | 0.335 | 0.255 | 1.934 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.073 |  | — | — | — | 1.689 | 0.453 | 0.251 | 1.861 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.411 |  | — | — | — | 0.896 | 0.335 | 0.195 | 3.145 |
| Eager | 单算子汇总 | 22.643 | 1.00x | — | — | — | 6.809 | 2.323 | 1.586 | 11.929 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.659 |  | — | — | — | 0.622 | 0.328 | 0.084 | 1.014 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.405 |  | — | — | — | 1.036 | 0.208 | 0.251 | 2.075 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.381 |  | — | — | — | 0.252 | 0.198 | 0.228 | 0.698 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.809 |  | — | — | — | 0.338 | 0.304 | 0.306 | 0.586 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 4.064 |  | — | — | — | 1.812 | 0.447 | 0.250 | 1.747 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.750 |  | — | — | — | 1.543 | 0.331 | 0.255 | 1.794 |
| npugraph_ex | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.853 |  | — | — | — | 0.842 | 0.342 | 0.191 | 2.635 |
| npugraph_ex | npugraph_ex 汇总 | 20.921 | 1.08x | — | — | — | 6.446 | 2.159 | 1.564 | 10.549 |
| TileLang Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_122407d0_kernel` | 3.992 |  | — | — | — | 0.270 | 0.450 | 1.232 | 0.235 |
| TileLang Ascend | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.872 |  | — | — | — | 1.099 | 0.317 | 0.186 | 2.381 |
| TileLang Ascend | TileLang Ascend 汇总 | 7.864 | 2.88x | — | — | — | 1.370 | 0.767 | 1.418 | 2.616 |
| TileLang PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_a78e1db8_kernel` | 3.017 |  | — | — | — | 0.387 | 0.413 | 0.896 | 0.195 |
| TileLang PTO | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.082 |  | — | — | — | 1.130 | 0.319 | 0.189 | 2.564 |
| TileLang PTO | TileLang PTO 汇总 | 7.099 | 3.19x | — | — | — | 1.517 | 0.732 | 1.085 | 2.758 |

### 第 12 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 17.020 | 1.00x | 13.074 | 8.431 | 1.741 | 5.330 | 0.001 | — | 2.471 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 16.762 | 1.02x | 12.994 | 8.385 | 1.731 | 5.328 | 0.001 | — | 2.327 |
| TileLang Ascend | `tl_mm_77b52018_kernel` | 14.838 | 1.15x | 13.023 | 0.512 | 1.872 | 8.530 | 0.001 | — | 0.662 |
| TileLang PTO | `tl_mm_f9a2fe57_kernel` | 14.773 | 1.15x | 12.933 | 0.507 | 1.851 | 8.088 | 0.001 | — | 0.739 |

### 第 17 组 · scaled_dot_product_attention + transpose + flatten

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot` | 2.197 |  | — | — | — | 0.518 | 0.275 | 0.193 | 0.631 |
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 16.500 |  | — | — | — | 2.866 | 0.009 | 4.727 | 8.003 |
| Eager | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 26.450 |  | 11.628 | 0.435 | 0.870 | 1.927 | 0.823 | 0.932 | 23.712 |
| Eager | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 5.807 |  | — | — | — | 0.826 | 0.003 | 2.042 | 2.550 |
| Eager | 单算子汇总 | 50.954 | 1.00x | 11.628 | 0.435 | 0.870 | 6.138 | 1.111 | 7.892 | 34.895 |
| npugraph_ex | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot` | 2.083 |  | — | — | — | 0.262 | 0.253 | 0.225 | 0.447 |
| npugraph_ex | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 16.765 |  | — | — | — | 2.293 | 0.009 | 4.787 | 8.198 |
| npugraph_ex | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 25.428 |  | 11.576 | 0.432 | 0.864 | 1.928 | 0.870 | 0.931 | 21.921 |
| npugraph_ex | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 5.947 |  | — | — | — | 0.841 | 0.003 | 1.916 | 2.785 |
| npugraph_ex | npugraph_ex 汇总 | 50.223 | 1.01x | 11.576 | 0.432 | 0.864 | 5.324 | 1.135 | 7.859 | 33.351 |
| TileLang Ascend | `tl_logical_not_07b7d0af_kernel` | 2.766 |  | — | — | — | 0.176 | 0.436 | 0.375 | 0.639 |
| TileLang Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 26.597 |  | 11.335 | 0.423 | 0.833 | 2.097 | 0.987 | 0.930 | 24.688 |
| TileLang Ascend | TileLang Ascend 汇总 | 29.363 | 1.74x | 11.335 | 0.423 | 0.833 | 2.273 | 1.422 | 1.306 | 25.328 |
| TileLang PTO | `tl_logical_not_160190b7_kernel` | 2.686 |  | — | — | — | 0.164 | 0.437 | 0.281 | 0.313 |
| TileLang PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 25.897 |  | 11.287 | 0.421 | 0.832 | 2.078 | 0.962 | 0.963 | 23.400 |
| TileLang PTO | TileLang PTO 汇总 | 28.583 | 1.78x | 11.287 | 0.421 | 0.832 | 2.241 | 1.399 | 1.244 | 23.713 |

### 第 18 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 29.464 | 1.00x | 25.340 | 16.644 | 3.395 | 10.785 | 0.001 | — | 3.339 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 29.738 | 0.99x | 25.331 | 16.734 | 3.394 | 10.637 | 0.001 | — | 3.238 |
| TileLang Ascend | `tl_mm_20367e4f_kernel` | 28.284 | 1.04x | 25.630 | 0.573 | 3.571 | 17.527 | 0.001 | — | 0.953 |
| TileLang PTO | `tl_mm_515a7b0c_kernel` | 27.755 | 1.06x | 25.542 | 0.565 | 3.572 | 18.099 | 0.001 | — | 0.863 |

### 第 19 组 · add + square + mean + add + rsqrt + mul + mul + add

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.808 |  | — | — | — | 0.955 | 0.674 | 0.155 | 0.827 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 3.076 |  | — | — | — | 0.248 | 0.368 | 0.082 | 1.616 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.985 |  | — | — | — | 0.902 | 0.198 | 0.251 | 2.495 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.577 |  | — | — | — | 0.123 | 0.265 | 0.144 | 0.704 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.509 |  | — | — | — | 0.124 | 0.099 | 0.088 | 0.797 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.367 |  | — | — | — | 1.766 | 0.336 | 0.247 | 1.917 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.850 |  | — | — | — | 1.011 | 0.410 | 0.413 | 1.969 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.764 |  | — | — | — | 0.868 | 0.656 | 0.158 | 0.889 |
| Eager | 单算子汇总 | 24.936 | 1.00x | — | — | — | 5.996 | 3.006 | 1.538 | 11.215 |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` | 2.704 |  | — | — | — | 0.972 | 0.649 | 0.154 | 0.722 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.433 |  | — | — | — | 0.268 | 0.246 | 0.087 | 0.962 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 5.274 |  | — | — | — | 1.174 | 0.174 | 0.219 | 2.394 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.243 |  | — | — | — | 0.117 | 0.092 | 0.137 | 0.558 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.383 |  | — | — | — | 0.113 | 0.089 | 0.110 | 0.603 |
| npugraph_ex | `aclnnMul_MulAiCore_Mul` | 4.503 |  | — | — | — | 1.965 | 0.342 | 0.248 | 1.852 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.920 |  | — | — | — | 1.196 | 0.312 | 0.413 | 1.968 |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` | 2.345 |  | — | — | — | 0.881 | 0.363 | 0.166 | 0.603 |
| npugraph_ex | npugraph_ex 汇总 | 23.804 | 1.05x | — | — | — | 6.686 | 2.267 | 1.533 | 9.663 |
| TileLang Ascend | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_66060d4c_kernel` | 4.526 |  | — | — | — | 1.019 | 1.031 | 1.308 | 0.603 |
| TileLang Ascend | `tl_add_add_7b425360_kernel` | 4.147 |  | — | — | — | 0.937 | 0.758 | 0.531 | 0.512 |
| TileLang Ascend | TileLang Ascend 汇总 | 8.673 | 2.88x | — | — | — | 1.956 | 1.789 | 1.839 | 1.115 |
| TileLang PTO | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_0a66146d_kernel` | 5.053 |  | — | — | — | 1.349 | 0.981 | 1.282 | 0.398 |
| TileLang PTO | `tl_add_add_76f73f02_kernel` | 4.251 |  | — | — | — | 0.988 | 0.873 | 0.576 | 0.413 |
| TileLang PTO | TileLang PTO 汇总 | 9.304 | 2.68x | — | — | — | 2.337 | 1.853 | 1.858 | 0.811 |

### 第 22 组 · Linear + silu + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 39.946 |  | 35.533 | 23.048 | 2.663 | 9.242 | 0.001 | — | 2.648 |
| Eager | `aclnnSilu_SiluAiCore_Swish` | 3.515 |  | — | — | — | 0.672 | 0.422 | 0.439 | 0.880 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.910 |  | — | — | — | 1.786 | 0.919 | 0.379 | 0.851 |
| Eager | 单算子汇总 | 47.371 | 1.00x | 35.533 | 23.048 | 2.663 | 11.700 | 1.342 | 0.818 | 4.379 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 40.177 |  | 35.537 | 23.131 | 2.664 | 9.005 | 0.001 | — | 2.431 |
| npugraph_ex | `aclnnSilu_SiluAiCore_Swish` | 4.077 |  | — | — | — | 0.701 | 0.454 | 0.483 | 0.499 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.435 |  | — | — | — | 1.806 | 0.576 | 0.380 | 0.574 |
| npugraph_ex | npugraph_ex 汇总 | 47.689 | 0.99x | 35.537 | 23.131 | 2.664 | 11.512 | 1.031 | 0.863 | 3.504 |
| TileLang Ascend | `tl_mm_18f4130e_kernel` | 39.810 |  | 35.842 | 1.663 | 4.224 | 19.697 | 0.001 | — | 0.914 |
| TileLang Ascend | `tl_neg_exp_add_div_mul_6634622e_kernel` | 6.065 |  | — | — | — | 2.330 | 2.305 | 2.738 | 0.629 |
| TileLang Ascend | TileLang Ascend 汇总 | 45.876 | 1.03x | 35.842 | 1.663 | 4.224 | 22.027 | 2.306 | 2.738 | 1.543 |
| TileLang PTO | `tl_mm_4dd1757b_kernel` | 39.760 |  | 35.909 | 1.623 | 4.216 | 20.057 | 0.001 | — | 0.912 |
| TileLang PTO | `tl_neg_exp_add_div_mul_ad976726_kernel` | 5.129 |  | — | — | — | 2.251 | 2.201 | 2.504 | 0.430 |
| TileLang PTO | TileLang PTO 汇总 | 44.889 | 1.06x | 35.909 | 1.623 | 4.216 | 22.309 | 2.202 | 2.504 | 1.343 |

### 第 23 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 39.577 | 1.00x | 35.468 | 22.792 | 2.658 | 8.874 | 0.001 | — | 2.608 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 39.797 | 0.99x | 35.552 | 23.030 | 2.665 | 9.347 | 0.001 | — | 2.504 |
| TileLang Ascend | `tl_mm_18f4130e_kernel` | 39.079 | 1.01x | 35.866 | 1.565 | 4.220 | 16.477 | 0.001 | — | 1.058 |
| TileLang PTO | `tl_mm_4dd1757b_kernel` | 38.880 | 1.02x | 35.831 | 1.481 | 4.213 | 16.361 | 0.001 | — | 1.018 |

### 第 24 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 41.480 | 1.00x | 37.764 | 24.695 | 5.069 | 16.115 | 0.001 | — | 4.212 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 41.843 | 0.99x | 37.791 | 24.815 | 5.072 | 16.001 | 0.001 | — | 4.000 |
| TileLang Ascend | `tl_mm_d0dcf733_kernel` | 40.633 | 1.02x | 37.930 | 0.589 | 5.266 | 29.403 | 0.001 | — | 1.101 |
| TileLang PTO | `tl_mm_99057651_kernel` | 40.215 | 1.03x | 37.978 | 0.612 | 5.304 | 29.956 | 0.001 | — | 1.068 |

## transformer/qwen3-0_6b-prefill-bf16

| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |
| --- | ---: | ---: | ---: |
| Eager | 51 | 211.312 | 1.00x |
| npugraph_ex | 53 | 218.785 | 0.97x |
| Triton | N/A | N/A | N/A |
| TileLang Ascend | 19 | 114.172 | 1.85x |
| TileLang PTO | 19 | 122.294 | 1.73x |

npugraph_ex 的图输入拷贝 22.808 μs 仅计入总表。 Triton 诊断失败，未列入分组。 TileLang Ascend 的图输入拷贝 19.344 μs 仅计入总表。 TileLang PTO 的图输入拷贝 22.291 μs 仅计入总表。

### 第 01 组 · float + square + mean + add + rsqrt + mul + to + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.508 |  | — | — | — | 0.221 | 0.298 | 0.264 | 1.132 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.723 |  | — | — | — | 0.218 | 0.371 | 0.073 | 0.923 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.902 |  | — | — | — | 0.874 | 0.185 | 0.224 | 2.474 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.391 |  | — | — | — | 0.128 | 0.104 | 0.147 | 0.657 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.532 |  | — | — | — | 0.125 | 0.102 | 0.083 | 0.779 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.310 |  | — | — | — | 1.772 | 0.337 | 0.247 | 1.881 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.321 |  | — | — | — | 0.237 | 0.358 | 0.359 | 1.079 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.809 |  | — | — | — | 0.857 | 0.233 | 0.553 | 2.045 |
| Eager | 单算子汇总 | 25.495 | 1.00x | — | — | — | 4.432 | 1.988 | 1.949 | 10.970 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 3.162 |  | — | — | — | 0.238 | 0.334 | 0.368 | 0.721 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.658 |  | — | — | — | 0.226 | 0.385 | 0.146 | 0.473 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.869 |  | — | — | — | 0.709 | 0.189 | 0.250 | 2.245 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.178 |  | — | — | — | 0.121 | 0.089 | 0.149 | 0.460 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.278 |  | — | — | — | 0.118 | 0.087 | 0.111 | 0.479 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.720 |  | — | — | — | 1.453 | 0.323 | 0.246 | 1.598 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 3.159 |  | — | — | — | 0.242 | 0.270 | 0.374 | 0.737 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.189 |  | — | — | — | 0.530 | 0.155 | 0.591 | 1.798 |
| npugraph_ex | npugraph_ex 汇总 | 23.213 | 1.10x | — | — | — | 3.636 | 1.832 | 2.236 | 8.511 |
| TileLang Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_d77ae12d_kernel` | 4.116 | 6.19x | — | — | — | 0.805 | 0.963 | 1.342 | 0.660 |
| TileLang PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_0a3fed5c_kernel` | 4.920 | 5.18x | — | — | — | 0.869 | 0.946 | 1.794 | 0.776 |

### 第 02 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 6.814 | 1.00x | 1.960 | 4.357 | 1.214 | 3.735 | 0.001 | — | 2.180 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 6.356 | 1.07x | 1.909 | 3.876 | 1.182 | 3.378 | 0.001 | — | 1.729 |
| TileLang Ascend | `tl_mm_199fd140_kernel` | 6.253 | 1.09x | 2.168 | 0.632 | 1.796 | 4.392 | 0.001 | — | 0.475 |
| TileLang PTO | `tl_mm_b4b3caac_kernel` | 6.041 | 1.13x | 2.174 | 0.625 | 1.784 | 4.278 | 0.001 | — | 0.324 |

### 第 03 组 · view + float + square + mean + add + rsqrt + mul + to + mul + npu_rotary_mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.067 |  | — | — | — | 0.471 | 0.398 | 0.162 | 1.031 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.771 |  | — | — | — | 0.316 | 0.326 | 0.106 | 0.910 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.742 |  | — | — | — | 0.945 | 0.197 | 0.275 | 2.139 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.975 |  | — | — | — | 0.272 | 0.355 | 0.350 | 0.870 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 2.223 |  | — | — | — | 0.161 | 0.128 | 0.352 | 0.884 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.877 |  | — | — | — | 1.977 | 0.341 | 0.265 | 2.098 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.034 |  | — | — | — | 0.371 | 0.399 | 0.249 | 1.388 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.265 |  | — | — | — | 0.890 | 0.250 | 0.535 | 2.285 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.823 |  | — | — | — | 0.899 | 0.259 | 0.535 | 2.565 |
| Eager | 单算子汇总 | 30.777 | 1.00x | — | — | — | 6.304 | 2.653 | 2.828 | 14.171 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 3.150 |  | — | — | — | 0.493 | 0.368 | 0.260 | 0.706 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.586 |  | — | — | — | 0.339 | 0.278 | 0.111 | 0.480 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.359 |  | — | — | — | 0.713 | 0.201 | 0.308 | 1.946 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.523 |  | — | — | — | 0.253 | 0.190 | 0.279 | 0.640 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.501 |  | — | — | — | 0.141 | 0.107 | 0.333 | 0.455 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 4.206 |  | — | — | — | 1.651 | 0.342 | 0.267 | 1.768 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 2.611 |  | — | — | — | 0.367 | 0.397 | 0.285 | 0.911 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.685 |  | — | — | — | 0.633 | 0.168 | 0.547 | 1.995 |
| npugraph_ex | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.556 |  | — | — | — | 0.854 | 0.167 | 0.567 | 2.459 |
| npugraph_ex | npugraph_ex 汇总 | 27.177 | 1.13x | — | — | — | 5.444 | 2.219 | 2.955 | 11.359 |
| TileLang Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_4031ea61_kernel` | 3.763 |  | — | — | — | 0.514 | 0.469 | 1.548 | 0.196 |
| TileLang Ascend | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.257 |  | — | — | — | 1.036 | 0.319 | 0.467 | 2.197 |
| TileLang Ascend | TileLang Ascend 汇总 | 8.020 | 3.84x | — | — | — | 1.550 | 0.787 | 2.016 | 2.393 |
| TileLang PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_8361915e_kernel` | 3.645 |  | — | — | — | 0.514 | 0.461 | 1.414 | 0.229 |
| TileLang PTO | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.403 |  | — | — | — | 1.096 | 0.320 | 0.477 | 2.264 |
| TileLang PTO | TileLang PTO 汇总 | 8.049 | 3.82x | — | — | — | 1.610 | 0.781 | 1.891 | 2.493 |

### 第 04 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 5.708 | 1.00x | 1.139 | 3.319 | 0.907 | 2.688 | 0.001 | — | 2.131 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 5.371 | 1.06x | 1.126 | 3.241 | 0.897 | 2.611 | 0.001 | — | 1.876 |
| TileLang Ascend | `tl_mm_85f87b75_kernel` | 4.397 | 1.30x | 1.380 | 0.451 | 1.472 | 2.884 | 0.002 | — | 0.279 |
| TileLang PTO | `tl_mm_f5b87d94_kernel` | 4.394 | 1.30x | 1.330 | 0.412 | 1.394 | 2.901 | 0.001 | — | 0.325 |

### 第 05 组 · view + float + square + mean + add + rsqrt + mul + to + mul + npu_rotary_mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 2.973 |  | — | — | — | 0.494 | 0.196 | 0.183 | 1.343 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.496 |  | — | — | — | 0.229 | 0.281 | 0.081 | 0.943 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.505 |  | — | — | — | 0.968 | 0.226 | 0.241 | 2.006 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.879 |  | — | — | — | 0.252 | 0.460 | 0.311 | 0.814 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.995 |  | — | — | — | 0.296 | 0.279 | 0.300 | 0.715 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.574 |  | — | — | — | 1.986 | 0.340 | 0.252 | 1.920 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.268 |  | — | — | — | 0.259 | 0.374 | 0.344 | 1.512 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.567 |  | — | — | — | 0.752 | 0.232 | 0.502 | 1.975 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.128 |  | — | — | — | 0.903 | 0.331 | 0.266 | 2.815 |
| Eager | 单算子汇总 | 28.384 | 1.00x | — | — | — | 6.139 | 2.719 | 2.481 | 14.042 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 2.595 |  | — | — | — | 0.506 | 0.325 | 0.150 | 0.874 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.318 |  | — | — | — | 0.246 | 0.305 | 0.092 | 0.513 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 2.934 |  | — | — | — | 0.624 | 0.222 | 0.244 | 1.751 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.452 |  | — | — | — | 0.280 | 0.229 | 0.255 | 0.632 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.764 |  | — | — | — | 0.315 | 0.263 | 0.305 | 0.419 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.993 |  | — | — | — | 1.655 | 0.342 | 0.254 | 1.640 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 3.346 |  | — | — | — | 0.260 | 0.377 | 0.334 | 1.516 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.369 |  | — | — | — | 0.653 | 0.166 | 0.515 | 1.925 |
| npugraph_ex | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.161 |  | — | — | — | 0.922 | 0.235 | 0.264 | 2.924 |
| npugraph_ex | npugraph_ex 汇总 | 25.932 | 1.09x | — | — | — | 5.460 | 2.464 | 2.412 | 12.193 |
| TileLang Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_76821e74_kernel` | 3.273 |  | — | — | — | 0.214 | 0.431 | 1.244 | 0.201 |
| TileLang Ascend | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.709 |  | — | — | — | 1.095 | 0.137 | 0.256 | 2.380 |
| TileLang Ascend | TileLang Ascend 汇总 | 6.983 | 4.07x | — | — | — | 1.308 | 0.568 | 1.500 | 2.581 |
| TileLang PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_9f186cbc_kernel` | 2.814 |  | — | — | — | 0.203 | 0.401 | 0.998 | 0.241 |
| TileLang PTO | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.994 |  | — | — | — | 1.154 | 0.142 | 0.261 | 2.607 |
| TileLang PTO | TileLang PTO 汇总 | 6.809 | 4.17x | — | — | — | 1.358 | 0.543 | 1.259 | 2.848 |

### 第 06 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 5.742 | 1.00x | 1.144 | 3.363 | 0.912 | 2.744 | 0.001 | — | 2.120 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 5.940 | 0.97x | 1.173 | 3.424 | 0.935 | 2.806 | 0.001 | — | 2.239 |
| TileLang Ascend | `tl_mm_85f87b75_kernel` | 4.006 | 1.43x | 1.339 | 0.390 | 1.380 | 2.715 | 0.001 | — | 0.433 |
| TileLang PTO | `tl_mm_f5b87d94_kernel` | 4.060 | 1.41x | 1.336 | 0.390 | 1.332 | 2.722 | 0.001 | — | 0.500 |

### 第 11 组 · scaled_dot_product_attention + transpose + flatten

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot` | 1.855 |  | — | — | — | 0.152 | 0.293 | 0.195 | 0.620 |
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 15.549 |  | — | — | — | 2.743 | 0.009 | 4.450 | 7.360 |
| Eager | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 14.997 |  | 0.931 | 0.498 | 0.441 | 1.326 | 0.433 | 1.465 | 20.856 |
| Eager | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 5.731 |  | — | — | — | 0.825 | 0.003 | 2.052 | 2.511 |
| Eager | 单算子汇总 | 38.132 | 1.00x | 0.931 | 0.498 | 0.441 | 5.046 | 0.737 | 8.162 | 31.346 |
| npugraph_ex | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot` | 1.887 |  | — | — | — | 0.267 | 0.339 | 0.223 | 0.470 |
| npugraph_ex | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 14.383 |  | — | — | — | 1.851 | 0.009 | 4.637 | 6.938 |
| npugraph_ex | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 16.586 |  | 1.044 | 0.565 | 0.495 | 1.458 | 0.438 | 1.532 | 21.327 |
| npugraph_ex | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 5.003 |  | — | — | — | 0.591 | 0.003 | 1.958 | 2.131 |
| npugraph_ex | npugraph_ex 汇总 | 37.859 | 1.01x | 1.044 | 0.565 | 0.495 | 4.167 | 0.789 | 8.351 | 30.865 |
| TileLang Ascend | `tl_logical_not_07b7d0af_kernel` | 2.266 |  | — | — | — | 0.164 | 0.458 | 0.295 | 0.198 |
| TileLang Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 14.716 |  | 0.917 | 0.492 | 0.435 | 1.493 | 0.647 | 1.521 | 20.258 |
| TileLang Ascend | TileLang Ascend 汇总 | 16.982 | 2.25x | 0.917 | 0.492 | 0.435 | 1.657 | 1.105 | 1.817 | 20.457 |
| TileLang PTO | `tl_logical_not_160190b7_kernel` | 2.047 |  | — | — | — | 0.185 | 0.505 | 0.105 | 0.210 |
| TileLang PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 18.063 |  | 1.091 | 0.586 | 0.517 | 1.647 | 0.648 | 1.502 | 22.466 |
| TileLang PTO | TileLang PTO 汇总 | 20.110 | 1.90x | 1.091 | 0.586 | 0.517 | 1.831 | 1.153 | 1.607 | 22.676 |

### 第 12 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.573 | 1.00x | 2.213 | 2.533 | 1.761 | 4.707 | 0.001 | — | 2.572 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.655 | 0.99x | 2.237 | 2.615 | 1.780 | 4.607 | 0.001 | — | 2.651 |
| TileLang Ascend | `tl_mm_b0e1869d_kernel` | 7.068 | 1.07x | 2.602 | 0.403 | 2.688 | 5.430 | 0.001 | — | 0.708 |
| TileLang PTO | `tl_mm_ff0b3395_kernel` | 6.894 | 1.10x | 2.573 | 0.384 | 2.590 | 5.489 | 0.001 | — | 0.601 |

### 第 13 组 · add + float + square + mean + add + rsqrt + mul + to + mul + add

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.736 |  | — | — | — | 0.835 | 0.635 | 0.364 | 1.015 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.122 |  | — | — | — | 0.228 | 0.414 | 0.204 | 1.414 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.577 |  | — | — | — | 0.241 | 0.339 | 0.098 | 1.015 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 5.277 |  | — | — | — | 0.924 | 0.182 | 0.223 | 2.471 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.503 |  | — | — | — | 0.125 | 0.103 | 0.144 | 0.739 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.492 |  | — | — | — | 0.125 | 0.103 | 0.083 | 0.770 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.300 |  | — | — | — | 1.756 | 0.334 | 0.246 | 1.889 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.317 |  | — | — | — | 0.233 | 0.350 | 0.285 | 1.051 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.840 |  | — | — | — | 0.814 | 0.236 | 0.559 | 2.115 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.725 |  | — | — | — | 0.835 | 0.642 | 0.370 | 0.997 |
| Eager | 单算子汇总 | 30.889 | 1.00x | — | — | — | 6.116 | 3.338 | 2.576 | 13.478 |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` | 2.452 |  | — | — | — | 0.890 | 0.577 | 0.394 | 0.677 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 2.652 |  | — | — | — | 0.234 | 0.426 | 0.242 | 0.768 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.241 |  | — | — | — | 0.246 | 0.403 | 0.094 | 0.545 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.687 |  | — | — | — | 0.677 | 0.193 | 0.231 | 2.153 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.212 |  | — | — | — | 0.131 | 0.105 | 0.147 | 0.426 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.284 |  | — | — | — | 0.130 | 0.104 | 0.098 | 0.471 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.729 |  | — | — | — | 1.459 | 0.325 | 0.246 | 1.606 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 3.017 |  | — | — | — | 0.236 | 0.349 | 0.294 | 0.714 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.219 |  | — | — | — | 0.533 | 0.158 | 0.591 | 1.819 |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` | 2.179 |  | — | — | — | 0.856 | 0.275 | 0.418 | 0.566 |
| npugraph_ex | npugraph_ex 汇总 | 26.673 | 1.16x | — | — | — | 5.392 | 2.913 | 2.756 | 9.746 |
| TileLang Ascend | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_b11b56cf_kernel` | 4.362 |  | — | — | — | 0.928 | 0.956 | 1.472 | 0.783 |
| TileLang Ascend | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_2ff50c8d_kernel` | 3.216 |  | — | — | — | 0.675 | 0.788 | 0.554 | 0.362 |
| TileLang Ascend | TileLang Ascend 汇总 | 7.578 | 4.08x | — | — | — | 1.602 | 1.744 | 2.026 | 1.145 |
| TileLang PTO | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_bd116b2d_kernel` | 5.274 |  | — | — | — | 0.870 | 0.974 | 2.268 | 0.871 |
| TileLang PTO | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_9e71afdf_kernel` | 3.960 |  | — | — | — | 0.634 | 0.868 | 1.012 | 0.229 |
| TileLang PTO | TileLang PTO 汇总 | 9.234 | 3.35x | — | — | — | 1.504 | 1.842 | 3.280 | 1.100 |

### 第 14 组 · Linear + silu + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 8.179 |  | 2.421 | 2.995 | 1.633 | 4.196 | 0.001 | — | 2.335 |
| Eager | `aclnnSilu_SiluAiCore_Swish` | 3.417 |  | — | — | — | 0.495 | 0.348 | 0.546 | 1.018 |
| Eager | `aclnnMul_MulAiCore_Mul` | 2.939 |  | — | — | — | 1.085 | 0.655 | 0.720 | 0.837 |
| Eager | 单算子汇总 | 14.535 | 1.00x | 2.421 | 2.995 | 1.633 | 5.776 | 1.004 | 1.266 | 4.190 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.589 |  | 2.416 | 3.014 | 1.629 | 3.775 | 0.001 | — | 1.897 |
| npugraph_ex | `aclnnSilu_SiluAiCore_Swish` | 2.981 |  | — | — | — | 0.538 | 0.363 | 0.549 | 0.421 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 2.617 |  | — | — | — | 1.152 | 0.381 | 0.746 | 0.569 |
| npugraph_ex | npugraph_ex 汇总 | 13.188 | 1.10x | 2.416 | 3.014 | 1.629 | 5.465 | 0.745 | 1.295 | 2.887 |
| TileLang Ascend | `tl_mm_1ce5ad41_kernel` | 6.996 |  | 2.880 | 0.694 | 2.193 | 4.921 | 0.001 | — | 0.497 |
| TileLang Ascend | `tl_cast_cast_neg_exp_add_div_cast_cast_cast_6560235c_kernel` | 5.192 |  | — | — | — | 2.041 | 2.618 | 2.953 | 0.396 |
| TileLang Ascend | TileLang Ascend 汇总 | 12.188 | 1.19x | 2.880 | 0.694 | 2.193 | 6.962 | 2.619 | 2.953 | 0.894 |
| TileLang PTO | `tl_mm_781bfb8b_kernel` | 6.659 |  | 2.886 | 0.684 | 2.270 | 4.756 | 0.001 | — | 0.257 |
| TileLang PTO | `tl_cast_cast_neg_exp_add_div_cast_cast_cast_bb9560d5_kernel` | 5.558 |  | — | — | — | 2.100 | 2.571 | 2.983 | 0.352 |
| TileLang PTO | TileLang PTO 汇总 | 12.217 | 1.19x | 2.886 | 0.684 | 2.270 | 6.856 | 2.571 | 2.983 | 0.609 |

### 第 15 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.687 | 1.00x | 2.413 | 2.961 | 1.627 | 3.815 | 0.001 | — | 2.253 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.313 | 1.05x | 2.415 | 3.009 | 1.626 | 3.663 | 0.001 | — | 2.021 |
| TileLang Ascend | `tl_mm_1ce5ad41_kernel` | 5.984 | 1.28x | 2.901 | 0.761 | 2.470 | 3.863 | 0.001 | — | 0.807 |
| TileLang PTO | `tl_mm_781bfb8b_kernel` | 5.740 | 1.34x | 2.830 | 0.771 | 2.440 | 3.850 | 0.001 | — | 0.434 |

### 第 16 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 9.575 | 1.00x | 3.322 | 2.542 | 2.643 | 6.633 | 0.001 | — | 3.112 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 9.299 | 1.03x | 3.210 | 2.526 | 2.554 | 6.385 | 0.001 | — | 2.633 |
| TileLang Ascend | `tl_mm_d0f45704_kernel` | 11.254 | 0.85x | 3.727 | 0.413 | 3.821 | 9.630 | 0.001 | — | 0.838 |
| TileLang PTO | `tl_mm_58806232_kernel` | 11.536 | 0.83x | 3.772 | 0.459 | 3.796 | 9.938 | 0.001 | — | 0.705 |
