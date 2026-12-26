# 算子分析表格 · ACLGraph

[ACLGraph 性能报告](report_npugraph.md)

总表和分组均取诊断采集的每次 forward 均值。算子个数按 kernel 执行次数统计。组号沿用[详细报告](op_analysis_npugraph.md)，省略无设备任务的组。

加速比 = 同一测例或组内的 Eager kernel 总耗时 / 该后端 kernel 总耗时。耗时先汇总再取三位小数。

MTE2、MTE3、SCALAR 分别合计 Cube 和 Vector 的同名流水线耗时。— 表示不适用，N/A 表示数据缺失。

## transformer/clip-vit-b32

| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |
| --- | ---: | ---: | ---: |
| Eager | 18 | 110.938 | 1.00x |
| npugraph_ex | 18 | 106.873 | 1.04x |
| Triton | N/A | N/A | N/A |
| TileLang Ascend | 10 | 75.333 | 1.47x |
| TileLang PTO | 10 | 75.108 | 1.48x |

Triton 诊断失败，未列入分组。 TileLang Ascend 的图输入拷贝 5.603 μs 仅计入总表。 TileLang PTO 的图输入拷贝 5.444 μs 仅计入总表。

### 第 01 组 · layer_norm

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5.315 | 1.00x | — | — | — | 0.977 | 1.845 | 0.427 | 2.604 |
| npugraph_ex | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5.654 | 0.94x | — | — | — | 1.509 | 1.539 | 0.518 | 2.044 |
| TileLang Ascend | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_51b31d04_kernel` | 2.745 | 1.94x | — | — | — | 0.237 | 0.431 | 0.890 | 0.179 |
| TileLang PTO | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_f793dcf6_kernel` | 2.705 | 1.96x | — | — | — | 0.229 | 0.428 | 0.874 | 0.176 |

### 第 02 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.075 | 1.00x | 4.070 | 5.188 | 0.849 | 2.501 | 0.001 | — | 1.629 |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.910 | 1.02x | 4.019 | 4.819 | 0.839 | 2.135 | 0.001 | — | 1.276 |
| TileLang Ascend | `tl_addmm_2b353518_kernel` | 6.419 | 1.10x | 4.294 | 0.052 | 1.394 | 4.507 | 0.168 | 0.055 | 0.826 |
| TileLang PTO | `tl_addmm_ea7eb78a_kernel` | 6.365 | 1.11x | 4.262 | 0.052 | 1.401 | 4.525 | 0.168 | 0.041 | 0.824 |

### 第 05 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.918 | 1.00x | 4.088 | 5.026 | 0.853 | 2.151 | 0.001 | — | 1.636 |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.709 | 1.03x | 4.159 | 5.039 | 0.868 | 2.051 | 0.001 | — | 1.411 |
| TileLang Ascend | `tl_addmm_2b353518_kernel` | 6.045 | 1.14x | 4.314 | 0.053 | 1.151 | 2.924 | 0.224 | 0.055 | 1.387 |
| TileLang PTO | `tl_addmm_ea7eb78a_kernel` | 6.008 | 1.15x | 4.289 | 0.054 | 1.141 | 2.925 | 0.224 | 0.041 | 1.410 |

### 第 08 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.912 | 1.00x | 4.088 | 5.030 | 0.853 | 2.147 | 0.001 | — | 1.624 |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.548 | 1.06x | 4.073 | 4.903 | 0.850 | 1.939 | 0.001 | — | 1.386 |
| TileLang Ascend | `tl_addmm_2b353518_kernel` | 6.025 | 1.15x | 4.287 | 0.053 | 1.141 | 2.931 | 0.224 | 0.055 | 1.390 |
| TileLang PTO | `tl_addmm_ea7eb78a_kernel` | 6.020 | 1.15x | 4.304 | 0.054 | 1.145 | 2.931 | 0.223 | 0.041 | 1.409 |

### 第 11 组 · scaled_dot_product_attention + transpose + reshape

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 11.586 |  | — | — | — | 2.999 | 0.009 | 2.085 | 5.471 |
| Eager | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 6.351 |  | 1.405 | 0.149 | 0.216 | 0.791 | 0.524 | 0.272 | 6.819 |
| Eager | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 4.422 |  | — | — | — | 0.884 | 0.003 | 1.011 | 2.004 |
| Eager | 单算子汇总 | 22.359 | 1.00x | 1.405 | 0.149 | 0.216 | 4.674 | 0.536 | 3.368 | 14.294 |
| npugraph_ex | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 11.709 |  | — | — | — | 2.131 | 0.011 | 2.746 | 5.179 |
| npugraph_ex | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 5.981 |  | 1.352 | 0.143 | 0.208 | 0.761 | 0.645 | 0.273 | 6.289 |
| npugraph_ex | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 3.575 |  | — | — | — | 0.663 | 0.003 | 0.952 | 1.470 |
| npugraph_ex | npugraph_ex 汇总 | 21.265 | 1.05x | 1.352 | 0.143 | 0.208 | 3.556 | 0.659 | 3.971 | 12.939 |
| TileLang Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 5.976 | 3.74x | 1.344 | 0.142 | 0.207 | 0.648 | 0.621 | 0.274 | 6.443 |
| TileLang PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 5.855 | 3.82x | 1.338 | 0.142 | 0.206 | 0.639 | 0.638 | 0.273 | 6.305 |

### 第 12 组 · Linear + add + layer_norm + Linear + add

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.088 |  | 4.064 | 5.198 | 0.848 | 2.509 | 0.001 | — | 1.633 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.758 |  | — | — | — | 0.820 | 0.615 | 0.093 | 1.011 |
| Eager | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5.489 |  | — | — | — | 1.005 | 1.933 | 0.555 | 2.385 |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 18.359 |  | 15.364 | 16.386 | 3.266 | 11.961 | 0.001 | — | 2.883 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.337 |  | — | — | — | 0.683 | 0.548 | 0.107 | 1.116 |
| Eager | 单算子汇总 | 36.031 | 1.00x | 19.427 | 21.585 | 4.114 | 16.979 | 3.099 | 0.755 | 9.028 |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.679 |  | 4.026 | 5.056 | 0.840 | 2.406 | 0.001 | — | 1.366 |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` | 2.441 |  | — | — | — | 0.863 | 0.626 | 0.090 | 0.468 |
| npugraph_ex | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5.775 |  | — | — | — | 1.186 | 1.640 | 0.883 | 2.069 |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 18.349 |  | 15.395 | 16.135 | 3.273 | 10.672 | 0.001 | — | 2.634 |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` | 1.745 |  | — | — | — | 0.687 | 0.288 | 0.100 | 0.690 |
| npugraph_ex | npugraph_ex 汇总 | 34.990 | 1.03x | 19.421 | 21.191 | 4.113 | 15.814 | 2.555 | 1.072 | 7.228 |
| TileLang Ascend | `tl_mm_479823d7_kernel` | 5.713 |  | 4.077 | 0.154 | 1.179 | 3.634 | 0.001 | — | 0.330 |
| TileLang Ascend | `tl_add_add_sum_div_add_add_sub_square_sum_a_98a2b272_kernel` | 2.873 |  | — | — | — | 0.473 | 0.450 | 0.825 | 0.188 |
| TileLang Ascend | `tl_mm_add_add_add_add_db5af180_kernel` | 17.320 |  | 15.599 | 0.049 | 4.296 | 14.041 | 0.226 | 0.073 | 1.588 |
| TileLang Ascend | TileLang Ascend 汇总 | 25.906 | 1.39x | 19.677 | 0.202 | 5.475 | 18.148 | 0.677 | 0.898 | 2.106 |
| TileLang PTO | `tl_mm_db013bbf_kernel` | 5.712 |  | 4.083 | 0.154 | 1.186 | 3.603 | 0.001 | — | 0.333 |
| TileLang PTO | `tl_add_add_sum_div_add_add_sub_square_sum_a_8917ced8_kernel` | 3.069 |  | — | — | — | 0.498 | 0.463 | 0.972 | 0.196 |
| TileLang PTO | `tl_mm_add_add_add_add_a4b28b92_kernel` | 17.271 |  | 15.612 | 0.049 | 4.317 | 13.888 | 0.226 | 0.059 | 1.532 |
| TileLang PTO | TileLang PTO 汇总 | 26.052 | 1.38x | 19.695 | 0.203 | 5.503 | 17.990 | 0.690 | 1.031 | 2.062 |

### 第 13 组 · Linear + mul + Sigmoid + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 17.619 |  | 13.499 | 11.492 | 1.602 | 3.705 | 0.001 | — | 2.266 |
| Eager | `aclnnMuls_MulAiCore_Mul` | 3.141 |  | — | — | — | 0.811 | 0.642 | 0.481 | 1.248 |
| Eager | `aclnnSigmoid_SigmoidAiCore_Sigmoid` | 3.268 |  | — | — | — | 0.935 | 0.210 | 0.261 | 1.285 |
| Eager | `aclnnMul_MulAiCore_Mul` | 2.300 |  | — | — | — | 0.724 | 0.372 | 0.198 | 1.134 |
| Eager | 单算子汇总 | 26.328 | 1.00x | 13.499 | 11.492 | 1.602 | 6.174 | 1.225 | 0.940 | 5.933 |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 17.254 |  | 13.470 | 11.508 | 1.607 | 3.506 | 0.001 | — | 1.948 |
| npugraph_ex | `aclnnMuls_MulAiCore_Mul` | 2.408 |  | — | — | — | 0.918 | 0.356 | 0.504 | 0.709 |
| npugraph_ex | `aclnnInplaceSigmoid_SigmoidAiCore_Sigmoid` | 3.206 |  | — | — | — | 0.679 | 0.205 | 0.297 | 0.862 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 1.929 |  | — | — | — | 0.690 | 0.613 | 0.192 | 0.637 |
| npugraph_ex | npugraph_ex 汇总 | 24.797 | 1.06x | 13.470 | 11.508 | 1.607 | 5.793 | 1.175 | 0.994 | 4.155 |
| TileLang Ascend | `tl_mm_add_add_mul_sigmoid_mul_3a75ce6d_kernel` | 16.615 | 1.58x | 13.920 | 0.103 | 1.731 | 7.148 | 0.318 | 0.806 | 1.077 |
| TileLang PTO | `tl_mm_add_add_mul_sigmoid_mul_a7839f45_kernel` | 16.659 | 1.58x | 13.884 | 0.103 | 1.731 | 7.549 | 0.324 | 0.840 | 1.093 |

## transformer/qwen3-0_6b-prefill

| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |
| --- | ---: | ---: | ---: |
| Eager | 43 | 342.236 | 1.00x |
| npugraph_ex | 45 | 338.265 | 1.01x |
| Triton | N/A | N/A | N/A |
| TileLang Ascend | 15 | 248.927 | 1.37x |
| TileLang PTO | 15 | 252.599 | 1.35x |

npugraph_ex 的图输入拷贝 10.527 μs 仅计入总表。 Triton 诊断失败，未列入分组。 TileLang Ascend 的图输入拷贝 10.881 μs 仅计入总表。 TileLang PTO 的图输入拷贝 11.051 μs 仅计入总表。

### 第 02 组 · square + mean + add + rsqrt + mul + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.515 |  | — | — | — | 0.247 | 0.347 | 0.085 | 1.093 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.669 |  | — | — | — | 0.964 | 0.192 | 0.227 | 1.963 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.315 |  | — | — | — | 0.125 | 0.100 | 0.165 | 0.614 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.369 |  | — | — | — | 0.120 | 0.099 | 0.089 | 0.592 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.036 |  | — | — | — | 1.808 | 0.343 | 0.252 | 1.243 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.403 |  | — | — | — | 1.066 | 0.300 | 0.415 | 1.421 |
| Eager | 单算子汇总 | 17.306 | 1.00x | — | — | — | 4.330 | 1.379 | 1.232 | 6.925 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.652 |  | — | — | — | 0.273 | 0.195 | 0.165 | 0.382 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.330 |  | — | — | — | 0.657 | 0.205 | 0.248 | 1.440 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.271 |  | — | — | — | 0.145 | 0.121 | 0.177 | 0.405 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.183 |  | — | — | — | 0.144 | 0.123 | 0.094 | 0.277 |
| npugraph_ex | `aclnnMul_MulAiCore_Mul` | 3.583 |  | — | — | — | 1.592 | 0.348 | 0.255 | 1.013 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 2.813 |  | — | — | — | 0.735 | 0.276 | 0.434 | 1.170 |
| npugraph_ex | npugraph_ex 汇总 | 15.832 | 1.09x | — | — | — | 3.545 | 1.268 | 1.373 | 4.686 |
| TileLang Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_a9e829fa_kernel` | 3.793 | 4.56x | — | — | — | 0.928 | 0.935 | 0.892 | 0.261 |
| TileLang PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_aee30219_kernel` | 4.381 | 3.95x | — | — | — | 0.984 | 0.917 | 1.294 | 0.255 |

### 第 04 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 29.472 | 1.00x | 25.652 | 16.766 | 2.362 | 8.085 | 0.001 | — | 2.351 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 29.158 | 1.01x | 25.494 | 16.518 | 2.348 | 7.543 | 0.001 | — | 1.956 |
| TileLang Ascend | `tl_mm_977d9a89_kernel` | 28.505 | 1.03x | 25.495 | 1.090 | 3.595 | 15.226 | 0.001 | — | 0.672 |
| TileLang PTO | `tl_mm_03450305_kernel` | 28.320 | 1.04x | 25.441 | 1.105 | 3.682 | 16.267 | 0.001 | — | 0.914 |

### 第 07 组 · square + mean + add + rsqrt + mul + mul + npu_rotary_mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 3.101 |  | — | — | — | 0.610 | 0.482 | 0.114 | 1.454 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.552 |  | — | — | — | 0.920 | 0.226 | 0.362 | 1.653 |
| Eager | `aclnnAdds_AddAiCore_Add` | 2.048 |  | — | — | — | 0.250 | 0.462 | 0.320 | 0.874 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.723 |  | — | — | — | 0.156 | 0.127 | 0.329 | 0.599 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.582 |  | — | — | — | 2.018 | 0.348 | 0.271 | 1.438 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.924 |  | — | — | — | 1.749 | 0.463 | 0.268 | 1.361 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.443 |  | — | — | — | 1.131 | 0.388 | 0.432 | 1.894 |
| Eager | 单算子汇总 | 23.373 | 1.00x | — | — | — | 6.834 | 2.497 | 2.096 | 9.272 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.908 |  | — | — | — | 0.557 | 0.432 | 0.131 | 0.324 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 2.959 |  | — | — | — | 0.727 | 0.216 | 0.307 | 1.330 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.485 |  | — | — | — | 0.269 | 0.217 | 0.261 | 0.541 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.495 |  | — | — | — | 0.160 | 0.130 | 0.333 | 0.280 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 4.044 |  | — | — | — | 1.711 | 0.466 | 0.273 | 1.130 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.287 |  | — | — | — | 1.465 | 0.346 | 0.273 | 1.129 |
| npugraph_ex | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.441 |  | — | — | — | 0.876 | 0.389 | 0.505 | 1.220 |
| npugraph_ex | npugraph_ex 汇总 | 20.620 | 1.13x | — | — | — | 5.766 | 2.196 | 2.082 | 5.956 |
| TileLang Ascend | `tl_rmsnorm_rope_5057d266_kernel` | 4.092 | 5.71x | — | — | — | 0.658 | 0.468 | 1.965 | 0.196 |
| TileLang PTO | `tl_rmsnorm_rope_385972e0_kernel` | 4.173 | 5.60x | — | — | — | 0.666 | 0.444 | 1.978 | 0.296 |

### 第 09 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 16.641 | 1.00x | 13.079 | 8.424 | 1.742 | 5.117 | 0.001 | — | 2.133 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 16.371 | 1.02x | 13.018 | 8.456 | 1.734 | 5.055 | 0.001 | — | 1.888 |
| TileLang Ascend | `tl_mm_77b52018_kernel` | 14.970 | 1.11x | 13.105 | 0.574 | 1.895 | 5.424 | 0.001 | — | 0.408 |
| TileLang PTO | `tl_mm_f9a2fe57_kernel` | 14.848 | 1.12x | 12.981 | 0.549 | 1.869 | 5.387 | 0.001 | — | 0.517 |

### 第 12 组 · square + mean + add + rsqrt + mul + mul + npu_rotary_mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.757 |  | — | — | — | 0.563 | 0.303 | 0.081 | 1.245 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 2.914 |  | — | — | — | 1.021 | 0.174 | 0.251 | 1.461 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.701 |  | — | — | — | 0.259 | 0.346 | 0.247 | 0.829 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.780 |  | — | — | — | 0.303 | 0.271 | 0.305 | 0.565 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.960 |  | — | — | — | 2.065 | 0.342 | 0.256 | 1.264 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.651 |  | — | — | — | 1.651 | 0.455 | 0.254 | 1.217 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.573 |  | — | — | — | 1.000 | 0.339 | 0.204 | 2.088 |
| Eager | 单算子汇总 | 20.336 | 1.00x | — | — | — | 6.861 | 2.230 | 1.598 | 8.670 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.277 |  | — | — | — | 0.572 | 0.306 | 0.082 | 0.724 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 2.458 |  | — | — | — | 0.725 | 0.186 | 0.259 | 1.284 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.370 |  | — | — | — | 0.300 | 0.246 | 0.250 | 0.589 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.514 |  | — | — | — | 0.323 | 0.271 | 0.317 | 0.253 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.557 |  | — | — | — | 1.747 | 0.467 | 0.262 | 1.049 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 2.981 |  | — | — | — | 1.323 | 0.337 | 0.260 | 0.990 |
| npugraph_ex | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2.757 |  | — | — | — | 0.862 | 0.352 | 0.205 | 1.402 |
| npugraph_ex | npugraph_ex 汇总 | 16.914 | 1.20x | — | — | — | 5.851 | 2.165 | 1.634 | 6.292 |
| TileLang Ascend | `tl_rmsnorm_rope_09054631_kernel` | 3.315 | 6.13x | — | — | — | 0.372 | 0.463 | 1.274 | 0.205 |
| TileLang PTO | `tl_rmsnorm_rope_98c6a5f0_kernel` | 3.353 | 6.06x | — | — | — | 0.392 | 0.455 | 1.275 | 0.252 |

### 第 14 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 16.748 | 1.00x | 13.119 | 8.448 | 1.747 | 5.163 | 0.001 | — | 2.195 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 16.306 | 1.03x | 13.028 | 8.389 | 1.735 | 5.089 | 0.001 | — | 1.887 |
| TileLang Ascend | `tl_mm_77b52018_kernel` | 14.641 | 1.14x | 12.949 | 0.546 | 1.860 | 6.096 | 0.001 | — | 0.515 |
| TileLang PTO | `tl_mm_f9a2fe57_kernel` | 14.857 | 1.13x | 13.004 | 0.553 | 1.859 | 7.989 | 0.001 | — | 0.564 |

### 第 19 组 · scaled_dot_product_attention + transpose + flatten

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot` | 2.035 |  | — | — | — | 0.324 | 0.247 | 0.199 | 0.618 |
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 13.579 |  | — | — | — | 2.826 | 0.009 | 4.190 | 5.136 |
| Eager | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 18.117 |  | 10.904 | 0.407 | 0.813 | 2.023 | 0.820 | 0.954 | 8.615 |
| Eager | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 5.182 |  | — | — | — | 0.838 | 0.003 | 2.044 | 1.723 |
| Eager | 单算子汇总 | 38.913 | 1.00x | 10.904 | 0.407 | 0.813 | 6.011 | 1.079 | 7.387 | 16.092 |
| npugraph_ex | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot` | 1.949 |  | — | — | — | 0.256 | 0.242 | 0.218 | 0.277 |
| npugraph_ex | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 12.888 |  | — | — | — | 1.883 | 0.009 | 4.388 | 4.459 |
| npugraph_ex | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 17.478 |  | 10.661 | 0.398 | 0.799 | 2.007 | 0.868 | 0.948 | 7.891 |
| npugraph_ex | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 4.307 |  | — | — | — | 0.551 | 0.003 | 1.880 | 1.332 |
| npugraph_ex | npugraph_ex 汇总 | 36.622 | 1.06x | 10.661 | 0.398 | 0.799 | 4.698 | 1.122 | 7.434 | 13.959 |
| TileLang Ascend | `tl_logical_not_07b7d0af_kernel` | 1.986 |  | — | — | — | 0.176 | 0.443 | 0.108 | 0.214 |
| TileLang Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 18.703 |  | 10.840 | 0.405 | 0.794 | 2.468 | 0.993 | 0.971 | 8.473 |
| TileLang Ascend | TileLang Ascend 汇总 | 20.689 | 1.88x | 10.840 | 0.405 | 0.794 | 2.644 | 1.436 | 1.079 | 8.687 |
| TileLang PTO | `tl_logical_not_160190b7_kernel` | 2.125 |  | — | — | — | 0.176 | 0.437 | 0.136 | 0.321 |
| TileLang PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 18.274 |  | 10.785 | 0.402 | 0.789 | 2.698 | 1.002 | 1.006 | 7.940 |
| TileLang PTO | TileLang PTO 汇总 | 20.399 | 1.91x | 10.785 | 0.402 | 0.789 | 2.874 | 1.439 | 1.142 | 8.261 |

### 第 20 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 29.273 | 1.00x | 25.440 | 16.699 | 3.408 | 10.564 | 0.001 | — | 3.037 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 29.185 | 1.00x | 25.442 | 16.730 | 3.409 | 9.347 | 0.001 | — | 2.727 |
| TileLang Ascend | `tl_mm_20367e4f_kernel` | 27.455 | 1.07x | 25.558 | 0.532 | 3.565 | 12.777 | 0.001 | — | 0.618 |
| TileLang PTO | `tl_mm_515a7b0c_kernel` | 27.458 | 1.07x | 25.494 | 0.531 | 3.548 | 14.657 | 0.001 | — | 0.716 |

### 第 21 组 · add + square + mean + add + rsqrt + mul + mul + Linear + add

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.772 |  | — | — | — | 0.929 | 0.653 | 0.156 | 0.754 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.688 |  | — | — | — | 0.256 | 0.359 | 0.084 | 1.247 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.600 |  | — | — | — | 0.896 | 0.200 | 0.252 | 1.889 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.522 |  | — | — | — | 0.121 | 0.222 | 0.158 | 0.714 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.392 |  | — | — | — | 0.119 | 0.098 | 0.089 | 0.621 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.054 |  | — | — | — | 1.803 | 0.343 | 0.252 | 1.262 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.501 |  | — | — | — | 1.074 | 0.427 | 0.415 | 1.377 |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 41.148 |  | 37.813 | 24.653 | 5.075 | 14.318 | 0.001 | — | 3.944 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.660 |  | — | — | — | 0.816 | 0.628 | 0.156 | 0.810 |
| Eager | 单算子汇总 | 64.336 | 1.00x | 37.813 | 24.653 | 5.075 | 20.331 | 2.932 | 1.562 | 12.619 |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` | 2.462 |  | — | — | — | 0.928 | 0.633 | 0.155 | 0.452 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.154 |  | — | — | — | 0.284 | 0.232 | 0.094 | 0.601 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.086 |  | — | — | — | 0.743 | 0.202 | 0.231 | 1.573 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.138 |  | — | — | — | 0.142 | 0.117 | 0.172 | 0.404 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.174 |  | — | — | — | 0.136 | 0.115 | 0.100 | 0.290 |
| npugraph_ex | `aclnnMul_MulAiCore_Mul` | 3.524 |  | — | — | — | 1.580 | 0.343 | 0.252 | 1.008 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 2.807 |  | — | — | — | 0.729 | 0.275 | 0.433 | 1.175 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 41.246 |  | 37.812 | 24.775 | 5.075 | 13.807 | 0.001 | — | 3.647 |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` | 2.204 |  | — | — | — | 0.823 | 0.335 | 0.160 | 0.452 |
| npugraph_ex | npugraph_ex 汇总 | 60.796 | 1.06x | 37.812 | 24.775 | 5.075 | 19.173 | 2.253 | 1.597 | 9.602 |
| TileLang Ascend | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_66060d4c_kernel` | 3.562 |  | — | — | — | 1.064 | 1.022 | 0.717 | 0.261 |
| TileLang Ascend | `tl_mm_add_add_b0ab0422_kernel` | 40.078 |  | 38.228 | 0.092 | 5.264 | 20.015 | 0.381 | 0.133 | 10.112 |
| TileLang Ascend | TileLang Ascend 汇总 | 43.640 | 1.47x | 38.228 | 0.092 | 5.264 | 21.079 | 1.403 | 0.850 | 10.373 |
| TileLang PTO | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_0a66146d_kernel` | 4.564 |  | — | — | — | 1.241 | 1.009 | 1.313 | 0.271 |
| TileLang PTO | `tl_mm_add_add_0cdfcd33_kernel` | 40.793 |  | 38.447 | 0.093 | 5.295 | 22.011 | 0.369 | 0.500 | 10.901 |
| TileLang PTO | TileLang PTO 汇总 | 45.357 | 1.42x | 38.447 | 0.093 | 5.295 | 23.252 | 1.378 | 1.813 | 11.172 |

### 第 24 组 · Linear + silu + Linear + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 39.420 |  | 35.516 | 22.865 | 2.662 | 9.111 | 0.001 | — | 2.339 |
| Eager | `aclnnSilu_SiluAiCore_Swish` | 3.461 |  | — | — | — | 0.654 | 0.390 | 0.438 | 0.776 |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 39.124 |  | 35.476 | 22.750 | 2.659 | 8.060 | 0.001 | — | 2.279 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.833 |  | — | — | — | 1.721 | 0.889 | 0.374 | 0.844 |
| Eager | 单算子汇总 | 85.838 | 1.00x | 70.992 | 45.615 | 5.321 | 19.546 | 1.281 | 0.812 | 6.238 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 39.422 |  | 35.412 | 22.976 | 2.654 | 7.787 | 0.001 | — | 2.012 |
| npugraph_ex | `aclnnSilu_SiluAiCore_Swish` | 4.129 |  | — | — | — | 0.683 | 0.444 | 0.471 | 0.362 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 39.014 |  | 35.573 | 22.878 | 2.667 | 7.641 | 0.001 | — | 2.104 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.368 |  | — | — | — | 1.788 | 0.584 | 0.380 | 0.448 |
| npugraph_ex | npugraph_ex 汇总 | 85.934 | 1.00x | 70.986 | 45.854 | 5.321 | 17.898 | 1.030 | 0.851 | 4.925 |
| TileLang Ascend | `tl_mm_18f4130e_kernel` | 38.205 |  | 35.548 | 0.821 | 4.187 | 19.885 | 0.001 | — | 0.594 |
| TileLang Ascend | `tl_mm_neg_exp_add_div_mul_c4f1ecd5_kernel` | 38.741 |  | 35.992 | 0.223 | 4.252 | 13.652 | 0.744 | 1.703 | 10.531 |
| TileLang Ascend | TileLang Ascend 汇总 | 76.946 | 1.12x | 71.540 | 1.044 | 8.439 | 33.537 | 0.745 | 1.703 | 11.125 |
| TileLang PTO | `tl_mm_4dd1757b_kernel` | 39.434 |  | 35.988 | 1.634 | 4.249 | 18.878 | 0.001 | — | 0.712 |
| TileLang PTO | `tl_mm_neg_exp_add_div_mul_e9c6aa67_kernel` | 38.967 |  | 36.015 | 0.234 | 4.250 | 14.498 | 0.733 | 1.744 | 25.055 |
| TileLang PTO | TileLang PTO 汇总 | 78.401 | 1.09x | 72.003 | 1.868 | 8.499 | 33.376 | 0.734 | 1.744 | 25.767 |

## transformer/qwen3-0_6b-prefill-bf16

| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |
| --- | ---: | ---: | ---: |
| Eager | 51 | 195.175 | 1.00x |
| npugraph_ex | 53 | 185.503 | 1.05x |
| Triton | N/A | N/A | N/A |
| TileLang Ascend | 15 | 86.205 | 2.26x |
| TileLang PTO | 15 | 89.033 | 2.19x |

npugraph_ex 的图输入拷贝 10.274 μs 仅计入总表。 Triton 诊断失败，未列入分组。 TileLang Ascend 的图输入拷贝 10.996 μs 仅计入总表。 TileLang PTO 的图输入拷贝 10.394 μs 仅计入总表。

### 第 01 组 · float + square + mean + add + rsqrt + mul + to + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.094 |  | — | — | — | 0.212 | 0.298 | 0.255 | 1.014 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.668 |  | — | — | — | 0.221 | 0.377 | 0.074 | 0.834 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.468 |  | — | — | — | 0.887 | 0.189 | 0.232 | 1.840 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.405 |  | — | — | — | 0.124 | 0.097 | 0.166 | 0.636 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.420 |  | — | — | — | 0.120 | 0.097 | 0.090 | 0.596 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.994 |  | — | — | — | 1.784 | 0.342 | 0.250 | 1.237 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.263 |  | — | — | — | 0.245 | 0.365 | 0.367 | 0.958 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.417 |  | — | — | — | 0.817 | 0.238 | 0.564 | 1.506 |
| Eager | 单算子汇总 | 23.730 | 1.00x | — | — | — | 4.410 | 2.003 | 1.998 | 8.620 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 3.061 |  | — | — | — | 0.243 | 0.341 | 0.383 | 0.508 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.583 |  | — | — | — | 0.231 | 0.391 | 0.134 | 0.348 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.445 |  | — | — | — | 0.728 | 0.196 | 0.260 | 1.536 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.234 |  | — | — | — | 0.138 | 0.113 | 0.171 | 0.415 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.200 |  | — | — | — | 0.136 | 0.115 | 0.090 | 0.289 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.470 |  | — | — | — | 1.498 | 0.336 | 0.257 | 1.018 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 3.123 |  | — | — | — | 0.253 | 0.278 | 0.378 | 0.492 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 2.805 |  | — | — | — | 0.515 | 0.161 | 0.603 | 1.237 |
| npugraph_ex | npugraph_ex 汇总 | 21.922 | 1.08x | — | — | — | 3.742 | 1.931 | 2.276 | 5.844 |
| TileLang Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_d77ae12d_kernel` | 4.294 | 5.53x | — | — | — | 1.117 | 1.000 | 1.342 | 0.698 |
| TileLang PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_0a3fed5c_kernel` | 4.886 | 4.86x | — | — | — | 0.791 | 0.930 | 1.843 | 0.724 |

### 第 02 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 6.775 | 1.00x | 1.981 | 4.613 | 1.227 | 3.994 | 0.001 | — | 1.884 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 6.309 | 1.07x | 1.941 | 4.102 | 1.202 | 3.605 | 0.001 | — | 1.441 |
| TileLang Ascend | `tl_mm_199fd140_kernel` | 6.199 | 1.09x | 2.176 | 0.632 | 1.831 | 4.113 | 0.001 | — | 0.325 |
| TileLang PTO | `tl_mm_b4b3caac_kernel` | 6.101 | 1.11x | 2.189 | 0.638 | 1.798 | 4.375 | 0.001 | — | 0.254 |

### 第 04 组 · float + square + mean + add + rsqrt + mul + to + mul + npu_rotary_mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.008 |  | — | — | — | 0.475 | 0.408 | 0.162 | 0.933 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.700 |  | — | — | — | 0.320 | 0.330 | 0.106 | 0.832 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.364 |  | — | — | — | 0.956 | 0.200 | 0.287 | 1.569 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.911 |  | — | — | — | 0.255 | 0.346 | 0.331 | 0.800 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.751 |  | — | — | — | 0.154 | 0.126 | 0.333 | 0.628 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.499 |  | — | — | — | 1.969 | 0.345 | 0.269 | 1.430 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 2.886 |  | — | — | — | 0.377 | 0.408 | 0.261 | 1.235 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.869 |  | — | — | — | 0.889 | 0.252 | 0.539 | 1.698 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.051 |  | — | — | — | 0.957 | 0.269 | 0.555 | 1.535 |
| Eager | 单算子汇总 | 28.039 | 1.00x | — | — | — | 6.351 | 2.683 | 2.843 | 10.661 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 3.019 |  | — | — | — | 0.455 | 0.375 | 0.287 | 0.487 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.534 |  | — | — | — | 0.345 | 0.268 | 0.114 | 0.361 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 2.984 |  | — | — | — | 0.738 | 0.226 | 0.308 | 1.347 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.494 |  | — | — | — | 0.287 | 0.233 | 0.268 | 0.555 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.543 |  | — | — | — | 0.173 | 0.141 | 0.347 | 0.290 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.952 |  | — | — | — | 1.730 | 0.351 | 0.274 | 1.139 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 2.548 |  | — | — | — | 0.364 | 0.410 | 0.268 | 0.789 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.379 |  | — | — | — | 0.644 | 0.175 | 0.571 | 1.437 |
| npugraph_ex | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.384 |  | — | — | — | 0.746 | 0.175 | 0.588 | 1.220 |
| npugraph_ex | npugraph_ex 汇总 | 24.836 | 1.13x | — | — | — | 5.481 | 2.354 | 3.026 | 7.625 |
| TileLang Ascend | `tl_rmsnorm_rope_c3bb3299_kernel` | 5.009 | 5.60x | — | — | — | 0.437 | 0.418 | 2.764 | 0.179 |
| TileLang PTO | `tl_rmsnorm_rope_e26325f7_kernel` | 5.205 | 5.39x | — | — | — | 0.496 | 0.436 | 2.744 | 0.225 |

### 第 05 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 5.463 | 1.00x | 1.131 | 3.423 | 0.901 | 2.793 | 0.001 | — | 1.784 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 5.080 | 1.08x | 1.124 | 3.306 | 0.896 | 2.679 | 0.001 | — | 1.516 |
| TileLang Ascend | `tl_mm_d2ff12cf_kernel` | 4.078 | 1.34x | 1.385 | 0.400 | 1.508 | 2.621 | 0.001 | — | 0.282 |
| TileLang PTO | `tl_mm_5f801acc_kernel` | 4.149 | 1.32x | 1.351 | 0.268 | 1.448 | 2.583 | 0.001 | — | 0.273 |

### 第 07 组 · float + square + mean + add + rsqrt + mul + to + mul + npu_rotary_mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 2.940 |  | — | — | — | 0.507 | 0.199 | 0.184 | 1.302 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.471 |  | — | — | — | 0.231 | 0.286 | 0.083 | 0.874 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.030 |  | — | — | — | 0.956 | 0.225 | 0.244 | 1.373 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.853 |  | — | — | — | 0.243 | 0.460 | 0.298 | 0.766 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.931 |  | — | — | — | 0.298 | 0.261 | 0.303 | 0.593 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.184 |  | — | — | — | 1.938 | 0.345 | 0.253 | 1.273 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.156 |  | — | — | — | 0.264 | 0.379 | 0.326 | 1.407 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.247 |  | — | — | — | 0.740 | 0.239 | 0.517 | 1.469 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.363 |  | — | — | — | 0.964 | 0.349 | 0.282 | 1.812 |
| Eager | 单算子汇总 | 26.175 | 1.00x | — | — | — | 6.140 | 2.742 | 2.489 | 10.870 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 2.491 |  | — | — | — | 0.536 | 0.333 | 0.143 | 0.745 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.310 |  | — | — | — | 0.259 | 0.318 | 0.093 | 0.404 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 2.552 |  | — | — | — | 0.683 | 0.235 | 0.252 | 1.160 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.463 |  | — | — | — | 0.270 | 0.214 | 0.249 | 0.559 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.695 |  | — | — | — | 0.320 | 0.275 | 0.310 | 0.251 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.809 |  | — | — | — | 1.751 | 0.359 | 0.268 | 1.076 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 2.850 |  | — | — | — | 0.259 | 0.370 | 0.377 | 0.924 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 2.676 |  | — | — | — | 0.486 | 0.167 | 0.526 | 1.192 |
| npugraph_ex | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2.749 |  | — | — | — | 0.850 | 0.248 | 0.277 | 1.424 |
| npugraph_ex | npugraph_ex 汇总 | 22.595 | 1.16x | — | — | — | 5.413 | 2.520 | 2.495 | 7.736 |
| TileLang Ascend | `tl_rmsnorm_rope_abcb6d81_kernel` | 3.599 | 7.27x | — | — | — | 0.360 | 0.446 | 1.567 | 0.191 |
| TileLang PTO | `tl_rmsnorm_rope_6d69f75a_kernel` | 3.640 | 7.19x | — | — | — | 0.208 | 0.447 | 1.637 | 0.189 |

### 第 08 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 5.493 | 1.00x | 1.147 | 3.436 | 0.914 | 2.811 | 0.001 | — | 1.799 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 5.214 | 1.05x | 1.158 | 3.384 | 0.923 | 2.759 | 0.001 | — | 1.557 |
| TileLang Ascend | `tl_mm_d2ff12cf_kernel` | 3.887 | 1.41x | 1.377 | 0.407 | 1.520 | 2.584 | 0.001 | — | 0.452 |
| TileLang PTO | `tl_mm_5f801acc_kernel` | 3.994 | 1.38x | 1.361 | 0.398 | 1.462 | 2.698 | 0.001 | — | 0.447 |

### 第 13 组 · scaled_dot_product_attention + transpose + flatten

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot` | 1.886 |  | — | — | — | 0.151 | 0.309 | 0.197 | 0.596 |
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 15.127 |  | — | — | — | 2.996 | 0.010 | 5.067 | 5.618 |
| Eager | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 9.262 |  | 1.048 | 0.565 | 0.497 | 1.488 | 0.464 | 1.474 | 9.964 |
| Eager | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 5.407 |  | — | — | — | 0.875 | 0.003 | 2.134 | 1.877 |
| Eager | 单算子汇总 | 31.682 | 1.00x | 1.048 | 0.565 | 0.497 | 5.509 | 0.786 | 8.871 | 18.055 |
| npugraph_ex | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot` | 1.818 |  | — | — | — | 0.286 | 0.348 | 0.228 | 0.289 |
| npugraph_ex | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 12.228 |  | — | — | — | 1.808 | 0.009 | 4.598 | 4.298 |
| npugraph_ex | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 8.807 |  | 1.015 | 0.546 | 0.481 | 1.540 | 0.437 | 1.484 | 8.621 |
| npugraph_ex | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 4.491 |  | — | — | — | 0.573 | 0.003 | 2.034 | 1.384 |
| npugraph_ex | npugraph_ex 汇总 | 27.345 | 1.16x | 1.015 | 0.546 | 0.481 | 4.207 | 0.797 | 8.344 | 14.591 |
| TileLang Ascend | `tl_logical_not_07b7d0af_kernel` | 2.092 |  | — | — | — | 0.182 | 0.509 | 0.111 | 0.198 |
| TileLang Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 8.830 |  | 0.998 | 0.535 | 0.473 | 1.984 | 0.664 | 1.496 | 8.963 |
| TileLang Ascend | TileLang Ascend 汇总 | 10.922 | 2.90x | 0.998 | 0.535 | 0.473 | 2.166 | 1.173 | 1.607 | 9.161 |
| TileLang PTO | `tl_logical_not_160190b7_kernel` | 2.098 |  | — | — | — | 0.185 | 0.514 | 0.115 | 0.189 |
| TileLang PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 9.110 |  | 0.996 | 0.532 | 0.472 | 2.017 | 0.674 | 1.491 | 9.210 |
| TileLang PTO | TileLang PTO 汇总 | 11.207 | 2.83x | 0.996 | 0.532 | 0.472 | 2.202 | 1.188 | 1.606 | 9.399 |

### 第 14 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.473 | 1.00x | 2.216 | 2.589 | 1.764 | 4.917 | 0.001 | — | 2.260 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.195 | 1.04x | 2.187 | 2.710 | 1.741 | 4.780 | 0.001 | — | 2.005 |
| TileLang Ascend | `tl_mm_55f482e6_kernel` | 6.237 | 1.20x | 2.601 | 0.398 | 2.816 | 4.684 | 0.001 | — | 0.635 |
| TileLang PTO | `tl_mm_4067444b_kernel` | 6.412 | 1.17x | 2.666 | 0.453 | 2.878 | 4.911 | 0.001 | — | 0.650 |

### 第 15 组 · add + float + square + mean + add + rsqrt + mul + to + mul + Linear + add

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.729 |  | — | — | — | 0.842 | 0.640 | 0.376 | 0.962 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.033 |  | — | — | — | 0.231 | 0.417 | 0.205 | 1.322 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.551 |  | — | — | — | 0.246 | 0.349 | 0.110 | 0.931 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.763 |  | — | — | — | 0.944 | 0.179 | 0.233 | 1.856 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.498 |  | — | — | — | 0.113 | 0.085 | 0.165 | 0.732 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.370 |  | — | — | — | 0.111 | 0.087 | 0.102 | 0.576 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.002 |  | — | — | — | 1.778 | 0.342 | 0.251 | 1.253 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.255 |  | — | — | — | 0.236 | 0.351 | 0.293 | 0.929 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.461 |  | — | — | — | 0.824 | 0.238 | 0.564 | 1.532 |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 9.242 |  | 3.261 | 2.500 | 2.594 | 6.651 | 0.001 | — | 2.755 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.712 |  | — | — | — | 0.836 | 0.644 | 0.380 | 0.950 |
| Eager | 单算子汇总 | 38.617 | 1.00x | 3.261 | 2.500 | 2.594 | 12.813 | 3.333 | 2.678 | 13.798 |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` | 2.297 |  | — | — | — | 0.871 | 0.581 | 0.425 | 0.470 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 2.563 |  | — | — | — | 0.241 | 0.438 | 0.239 | 0.641 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.308 |  | — | — | — | 0.265 | 0.432 | 0.129 | 0.455 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.313 |  | — | — | — | 0.713 | 0.195 | 0.240 | 1.532 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.252 |  | — | — | — | 0.137 | 0.112 | 0.170 | 0.435 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.184 |  | — | — | — | 0.136 | 0.114 | 0.091 | 0.282 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.461 |  | — | — | — | 1.497 | 0.339 | 0.256 | 1.016 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 3.004 |  | — | — | — | 0.247 | 0.360 | 0.362 | 0.481 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 2.864 |  | — | — | — | 0.555 | 0.161 | 0.595 | 1.253 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 9.130 |  | 3.245 | 2.532 | 2.582 | 6.537 | 0.001 | — | 2.310 |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` | 2.164 |  | — | — | — | 0.868 | 0.287 | 0.447 | 0.471 |
| npugraph_ex | npugraph_ex 汇总 | 34.539 | 1.12x | 3.245 | 2.532 | 2.582 | 12.068 | 3.020 | 2.955 | 9.345 |
| TileLang Ascend | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_b11b56cf_kernel` | 4.140 |  | — | — | — | 1.185 | 0.960 | 1.290 | 0.679 |
| TileLang Ascend | `tl_mm_cast_cast_cast_cast_add_cast_cast_cas_6e192ca6_kernel` | 9.004 |  | 4.027 | 0.103 | 4.383 | 7.616 | 0.302 | 0.236 | 5.293 |
| TileLang Ascend | TileLang Ascend 汇总 | 13.143 | 2.94x | 4.027 | 0.103 | 4.383 | 8.801 | 1.262 | 1.526 | 5.972 |
| TileLang PTO | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_bd116b2d_kernel` | 5.223 |  | — | — | — | 0.879 | 0.953 | 2.262 | 0.747 |
| TileLang PTO | `tl_mm_cast_cast_cast_cast_add_cast_cast_cas_427a7ebc_kernel` | 10.672 |  | 3.883 | 0.107 | 4.207 | 6.896 | 0.263 | 0.584 | 6.455 |
| TileLang PTO | TileLang PTO 汇总 | 15.895 | 2.43x | 3.883 | 0.107 | 4.207 | 7.776 | 1.215 | 2.846 | 7.202 |

### 第 16 组 · Linear + silu + Linear + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.926 |  | 2.408 | 2.978 | 1.625 | 4.272 | 0.001 | — | 2.044 |
| Eager | `aclnnSilu_SiluAiCore_Swish` | 3.411 |  | — | — | — | 0.503 | 0.346 | 0.541 | 0.918 |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.516 |  | 2.422 | 2.977 | 1.630 | 3.921 | 0.001 | — | 1.989 |
| Eager | `aclnnMul_MulAiCore_Mul` | 2.875 |  | — | — | — | 1.063 | 0.659 | 0.724 | 0.736 |
| Eager | 单算子汇总 | 21.728 | 1.00x | 4.830 | 5.955 | 3.255 | 9.760 | 1.007 | 1.265 | 5.688 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.482 |  | 2.418 | 3.021 | 1.635 | 3.940 | 0.001 | — | 1.607 |
| npugraph_ex | `aclnnSilu_SiluAiCore_Swish` | 2.950 |  | — | — | — | 0.495 | 0.365 | 0.551 | 0.337 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.239 |  | 2.461 | 3.055 | 1.653 | 3.834 | 0.001 | — | 1.790 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 2.523 |  | — | — | — | 1.117 | 0.377 | 0.742 | 0.443 |
| npugraph_ex | npugraph_ex 汇总 | 20.194 | 1.08x | 4.879 | 6.076 | 3.287 | 9.385 | 0.744 | 1.292 | 4.178 |
| TileLang Ascend | `tl_mm_1ce5ad41_kernel` | 7.210 |  | 2.884 | 0.649 | 2.286 | 4.551 | 0.001 | — | 0.486 |
| TileLang Ascend | `tl_mm_cast_cast_neg_exp_add_div_cast_cast_c_2e6c809e_kernel` | 10.631 |  | 3.607 | 0.239 | 3.621 | 7.846 | 0.469 | 1.864 | 0.838 |
| TileLang Ascend | TileLang Ascend 汇总 | 17.841 | 1.22x | 6.491 | 0.888 | 5.907 | 12.396 | 0.470 | 1.864 | 1.324 |
| TileLang PTO | `tl_mm_781bfb8b_kernel` | 7.083 |  | 3.041 | 0.804 | 2.445 | 4.979 | 0.001 | — | 0.289 |
| TileLang PTO | `tl_mm_cast_cast_neg_exp_add_div_cast_cast_c_9065795a_kernel` | 10.067 |  | 3.546 | 0.237 | 3.580 | 7.643 | 0.470 | 1.840 | 0.810 |
| TileLang PTO | TileLang PTO 汇总 | 17.150 | 1.27x | 6.587 | 1.041 | 6.025 | 12.622 | 0.472 | 1.840 | 1.100 |
