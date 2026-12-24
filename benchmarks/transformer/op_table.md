# 算子分析表格

总表和分组均取诊断采集的每次 forward 均值。算子个数按 kernel 执行次数统计。组号沿用[详细报告](op_analysis.md)，省略无设备任务的组。

加速比 = 同一测例或组内的 Eager kernel 总耗时 / 该后端 kernel 总耗时。耗时先汇总再取三位小数。

MTE2、MTE3、SCALAR 分别合计 Cube 和 Vector 的同名流水线耗时。— 表示不适用，N/A 表示数据缺失。

## transformer/clip-vit-b32

| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |
| --- | ---: | ---: | ---: |
| Eager | 18 | 120.677 | 1.00x |
| Triton | 15 | 104.617 | 1.15x |
| TileLang Ascend | 11 | 81.597 | 1.48x |
| TileLang PTO | 11 | 81.632 | 1.48x |

### 第 01 组 · layer_norm

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5.649 | 1.00x | — | — | — | 1.015 | 1.687 | 0.409 | 3.285 |
| Triton | `triton_per_fused_native_layer_norm_0` | 2.871 | 1.97x | — | — | — | 0.274 | 0.308 | 0.466 | 1.125 |
| TileLang Ascend | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_51b31d04_kernel` | 3.093 | 1.83x | — | — | — | 0.464 | 0.451 | 0.807 | 1.005 |
| TileLang PTO | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_f793dcf6_kernel` | 3.023 | 1.87x | — | — | — | 0.525 | 0.448 | 0.764 | 0.955 |

### 第 02 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.365 | 1.00x | 4.072 | 5.203 | 0.850 | 2.530 | 0.001 | — | 1.903 |
| Triton | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.280 | 1.01x | 4.065 | 5.082 | 0.848 | 2.293 | 0.001 | — | 1.939 |
| TileLang Ascend | `tl_addmm_2b353518_kernel` | 6.385 | 1.15x | 4.236 | 0.052 | 1.350 | 4.338 | 0.169 | 0.055 | 1.588 |
| TileLang PTO | `tl_addmm_ea7eb78a_kernel` | 6.309 | 1.17x | 4.195 | 0.052 | 1.335 | 4.391 | 0.169 | 0.041 | 1.389 |

### 第 05 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.183 | 1.00x | 4.091 | 5.014 | 0.853 | 2.122 | 0.001 | — | 1.910 |
| Triton | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.147 | 1.01x | 4.114 | 4.903 | 0.858 | 1.891 | 0.001 | — | 1.984 |
| TileLang Ascend | `tl_addmm_2b353518_kernel` | 6.289 | 1.14x | 4.370 | 0.054 | 1.192 | 3.351 | 0.219 | 0.055 | 1.632 |
| TileLang PTO | `tl_addmm_ea7eb78a_kernel` | 6.822 | 1.05x | 4.580 | 0.057 | 1.234 | 3.292 | 0.219 | 0.041 | 2.371 |

### 第 08 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.118 | 1.00x | 4.109 | 4.943 | 0.857 | 2.154 | 0.001 | — | 1.913 |
| Triton | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.201 | 0.99x | 4.128 | 4.924 | 0.861 | 1.888 | 0.001 | — | 2.018 |
| TileLang Ascend | `tl_addmm_2b353518_kernel` | 6.454 | 1.10x | 4.437 | 0.055 | 1.214 | 3.249 | 0.111 | 0.055 | 1.808 |
| TileLang PTO | `tl_addmm_ea7eb78a_kernel` | 6.369 | 1.12x | 4.399 | 0.055 | 1.210 | 3.397 | 0.112 | 0.041 | 1.643 |

### 第 11 组 · scaled_dot_product_attention + transpose + reshape

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 13.162 |  | — | — | — | 2.949 | 0.009 | 1.985 | 7.705 |
| Eager | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 11.532 |  | 1.426 | 0.151 | 0.219 | 0.831 | 0.473 | 0.329 | 16.877 |
| Eager | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 4.904 |  | — | — | — | 0.878 | 0.003 | 0.961 | 2.755 |
| Eager | 单算子汇总 | 29.598 | 1.00x | 1.426 | 0.151 | 0.219 | 4.658 | 0.485 | 3.275 | 27.336 |
| Triton | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 13.274 |  | — | — | — | 2.907 | 0.009 | 1.903 | 8.040 |
| Triton | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 11.395 |  | 1.347 | 0.143 | 0.207 | 0.806 | 0.477 | 0.312 | 17.381 |
| Triton | `triton_poi_fused_clone_transpose_1` | 2.163 |  | — | — | — | 0.244 | 0.191 | 0.194 | 1.061 |
| Triton | Triton 汇总 | 26.831 | 1.10x | 1.347 | 0.143 | 0.207 | 3.958 | 0.677 | 2.409 | 26.482 |
| TileLang Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 12.060 | 2.45x | 1.407 | 0.149 | 0.217 | 0.732 | 0.568 | 0.272 | 18.303 |
| TileLang PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 11.840 | 2.50x | 1.387 | 0.147 | 0.213 | 0.766 | 0.590 | 0.272 | 17.916 |

### 第 12 组 · Linear + add + layer_norm + Linear + add

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.310 |  | 4.049 | 5.163 | 0.845 | 2.469 | 0.001 | — | 1.885 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.712 |  | — | — | — | 0.812 | 0.605 | 0.092 | 1.015 |
| Eager | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5.828 |  | — | — | — | 1.011 | 1.761 | 0.564 | 3.074 |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 18.633 |  | 15.361 | 16.384 | 3.266 | 11.802 | 0.001 | — | 3.159 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.324 |  | — | — | — | 0.641 | 0.570 | 0.100 | 1.152 |
| Eager | 单算子汇总 | 36.806 | 1.00x | 19.410 | 21.547 | 4.110 | 16.735 | 2.938 | 0.756 | 10.285 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 7.329 |  | 4.134 | 5.090 | 0.859 | 2.211 | 0.001 | — | 1.967 |
| Triton | `triton_per_fused_addmm_native_layer_norm_2` | 3.029 |  | — | — | — | 0.508 | 0.313 | 0.500 | 1.222 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 18.535 |  | 15.415 | 16.302 | 3.274 | 9.631 | 0.001 | — | 3.178 |
| Triton | `triton_poi_fused_addmm_4` | 3.257 |  | — | — | — | 0.757 | 0.242 | 0.132 | 1.801 |
| Triton | Triton 汇总 | 32.150 | 1.14x | 19.549 | 21.391 | 4.133 | 13.107 | 0.557 | 0.633 | 8.168 |
| TileLang Ascend | `tl_mm_479823d7_kernel` | 5.931 |  | 4.175 | 0.158 | 1.201 | 3.650 | 0.001 | — | 0.703 |
| TileLang Ascend | `tl_add_add_sum_div_add_add_sub_square_sum_a_98a2b272_kernel` | 2.775 |  | — | — | — | 0.671 | 0.409 | 0.741 | 0.530 |
| TileLang Ascend | `tl_mm_8a6a0d44_kernel` | 17.206 |  | 15.405 | 0.267 | 4.558 | 15.551 | 0.001 | — | 1.135 |
| TileLang Ascend | `tl_add_add_add_add_f44e63c6_kernel` | 2.225 |  | — | — | — | 0.697 | 0.423 | 0.088 | 0.568 |
| TileLang Ascend | TileLang Ascend 汇总 | 28.138 | 1.31x | 19.579 | 0.424 | 5.758 | 20.569 | 0.834 | 0.829 | 2.936 |
| TileLang PTO | `tl_mm_db013bbf_kernel` | 5.889 |  | 4.162 | 0.155 | 1.191 | 3.637 | 0.001 | — | 0.652 |
| TileLang PTO | `tl_add_add_sum_div_add_add_sub_square_sum_a_8917ced8_kernel` | 2.797 |  | — | — | — | 0.673 | 0.426 | 0.738 | 0.531 |
| TileLang PTO | `tl_mm_4096b027_kernel` | 17.191 |  | 15.383 | 0.268 | 4.505 | 15.532 | 0.001 | — | 1.108 |
| TileLang PTO | `tl_add_add_add_add_0db21bab_kernel` | 2.186 |  | — | — | — | 0.666 | 0.422 | 0.085 | 0.565 |
| TileLang PTO | TileLang PTO 汇总 | 28.063 | 1.31x | 19.545 | 0.423 | 5.696 | 20.508 | 0.850 | 0.823 | 2.856 |

### 第 13 组 · Linear + mul + Sigmoid + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 17.856 |  | 13.502 | 11.483 | 1.602 | 3.705 | 0.001 | — | 2.510 |
| Eager | `aclnnMuls_MulAiCore_Mul` | 3.149 |  | — | — | — | 0.797 | 0.633 | 0.489 | 1.290 |
| Eager | `aclnnSigmoid_SigmoidAiCore_Sigmoid` | 3.619 |  | — | — | — | 0.990 | 0.204 | 0.258 | 1.762 |
| Eager | `aclnnMul_MulAiCore_Mul` | 2.332 |  | — | — | — | 0.715 | 0.374 | 0.197 | 1.173 |
| Eager | 单算子汇总 | 26.956 | 1.00x | 13.502 | 11.483 | 1.602 | 6.206 | 1.212 | 0.943 | 6.736 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 17.922 |  | 13.540 | 11.592 | 1.597 | 3.668 | 0.001 | — | 2.534 |
| Triton | `triton_poi_fused_addmm_mul_sigmoid_view_3` | 3.214 |  | — | — | — | 0.507 | 0.257 | 0.352 | 1.584 |
| Triton | Triton 汇总 | 21.136 | 1.28x | 13.540 | 11.592 | 1.597 | 4.176 | 0.258 | 0.352 | 4.118 |
| TileLang Ascend | `tl_mm_cc2d587e_kernel` | 15.943 |  | 13.624 | 0.506 | 1.697 | 7.008 | 0.001 | — | 0.877 |
| TileLang Ascend | `tl_add_add_mul_sigmoid_mul_7511f1f5_kernel` | 3.234 |  | — | — | — | 0.910 | 1.221 | 1.127 | 0.704 |
| TileLang Ascend | TileLang Ascend 汇总 | 19.178 | 1.41x | 13.624 | 0.506 | 1.697 | 7.918 | 1.222 | 1.127 | 1.581 |
| TileLang PTO | `tl_mm_e4d3766c_kernel` | 15.908 |  | 13.593 | 0.506 | 1.695 | 7.216 | 0.001 | — | 0.812 |
| TileLang PTO | `tl_add_add_mul_sigmoid_mul_d2b43faa_kernel` | 3.297 |  | — | — | — | 0.900 | 1.211 | 1.184 | 0.676 |
| TileLang PTO | TileLang PTO 汇总 | 19.205 | 1.40x | 13.593 | 0.506 | 1.695 | 8.116 | 1.212 | 1.184 | 1.488 |

## transformer/qwen3-0_6b-prefill

| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |
| --- | ---: | ---: | ---: |
| Eager | 43 | 360.098 | 1.00x |
| Triton | 21 | 289.592 | 1.24x |
| TileLang Ascend | 17 | 271.417 | 1.33x |
| TileLang PTO | 17 | 267.890 | 1.34x |

### 第 02 组 · square + mean + add + rsqrt + mul + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.730 |  | — | — | — | 0.241 | 0.347 | 0.081 | 1.394 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 5.036 |  | — | — | — | 0.868 | 0.196 | 0.223 | 2.513 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.389 |  | — | — | — | 0.128 | 0.105 | 0.132 | 0.694 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.544 |  | — | — | — | 0.124 | 0.102 | 0.088 | 0.792 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.334 |  | — | — | — | 1.759 | 0.337 | 0.247 | 1.900 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.745 |  | — | — | — | 1.012 | 0.283 | 0.415 | 1.997 |
| Eager | 单算子汇总 | 18.778 | 1.00x | — | — | — | 4.131 | 1.370 | 1.186 | 9.291 |
| Triton | `triton_per_fused_add_mean_mul_pow_rsqrt_0` | 2.881 | 6.52x | — | — | — | 0.442 | 0.209 | 0.337 | 1.121 |
| TileLang Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_a9e829fa_kernel` | 3.863 | 4.86x | — | — | — | 0.884 | 1.013 | 0.730 | 0.528 |
| TileLang PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_aee30219_kernel` | 4.665 | 4.02x | — | — | — | 0.651 | 0.990 | 1.586 | 0.570 |

### 第 04 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 29.449 | 1.00x | 25.470 | 16.521 | 2.345 | 7.846 | 0.001 | — | 2.609 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 29.738 | 0.99x | 25.585 | 16.663 | 2.356 | 8.375 | 0.001 | — | 2.686 |
| TileLang Ascend | `tl_mm_977d9a89_kernel` | 28.549 | 1.03x | 25.436 | 1.163 | 3.664 | 16.502 | 0.001 | — | 1.220 |
| TileLang PTO | `tl_mm_03450305_kernel` | 28.689 | 1.03x | 25.541 | 1.216 | 3.687 | 16.859 | 0.001 | — | 1.499 |

### 第 05 组 · view + square + mean + add + rsqrt + mul + mul + npu_rotary_mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.927 |  | — | — | — | 0.633 | 0.484 | 0.113 | 1.233 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.879 |  | — | — | — | 0.972 | 0.210 | 0.255 | 2.233 |
| Eager | `aclnnAdds_AddAiCore_Add` | 2.058 |  | — | — | — | 0.247 | 0.493 | 0.314 | 0.872 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.830 |  | — | — | — | 0.153 | 0.125 | 0.328 | 0.784 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.888 |  | — | — | — | 1.981 | 0.346 | 0.268 | 2.099 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.388 |  | — | — | — | 1.813 | 0.455 | 0.266 | 2.038 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.885 |  | — | — | — | 0.982 | 0.251 | 0.436 | 2.706 |
| Eager | 单算子汇总 | 24.856 | 1.00x | — | — | — | 6.781 | 2.364 | 1.979 | 11.964 |
| Triton | `triton_per_fused_add_mean_mul_npu_rotary_mul_p_1` | 3.588 |  | — | — | — | 0.488 | 0.322 | 0.669 | 1.199 |
| Triton | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 5.023 |  | — | — | — | 1.262 | 0.408 | 0.330 | 2.829 |
| Triton | Triton 汇总 | 8.610 | 2.89x | — | — | — | 1.750 | 0.730 | 0.999 | 4.028 |
| TileLang Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_667a503a_kernel` | 4.749 |  | — | — | — | 0.692 | 0.527 | 1.879 | 0.474 |
| TileLang Ascend | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 5.571 |  | — | — | — | 1.266 | 0.367 | 0.327 | 3.273 |
| TileLang Ascend | TileLang Ascend 汇总 | 10.320 | 2.41x | — | — | — | 1.959 | 0.894 | 2.205 | 3.747 |
| TileLang PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_531db6e8_kernel` | 3.830 |  | — | — | — | 0.634 | 0.461 | 1.201 | 0.455 |
| TileLang PTO | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 5.450 |  | — | — | — | 1.432 | 0.378 | 0.335 | 3.004 |
| TileLang PTO | TileLang PTO 汇总 | 9.280 | 2.68x | — | — | — | 2.066 | 0.839 | 1.537 | 3.459 |

### 第 08 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 16.841 | 1.00x | 13.110 | 8.440 | 1.746 | 4.885 | 0.001 | — | 2.449 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 17.157 | 0.98x | 13.095 | 8.541 | 1.744 | 5.421 | 0.001 | — | 2.452 |
| TileLang Ascend | `tl_mm_77b52018_kernel` | 14.935 | 1.13x | 13.017 | 0.501 | 1.877 | 7.042 | 0.001 | — | 0.839 |
| TileLang PTO | `tl_mm_f9a2fe57_kernel` | 14.859 | 1.13x | 12.953 | 0.501 | 1.868 | 6.434 | 0.001 | — | 0.831 |

### 第 09 组 · view + square + mean + add + rsqrt + mul + mul + npu_rotary_mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.979 |  | — | — | — | 0.555 | 0.198 | 0.080 | 1.649 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.305 |  | — | — | — | 0.986 | 0.168 | 0.239 | 2.058 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.767 |  | — | — | — | 0.252 | 0.355 | 0.245 | 0.905 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.911 |  | — | — | — | 0.300 | 0.281 | 0.301 | 0.747 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.336 |  | — | — | — | 2.055 | 0.341 | 0.254 | 1.897 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.030 |  | — | — | — | 1.695 | 0.447 | 0.251 | 1.809 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.092 |  | — | — | — | 0.924 | 0.330 | 0.192 | 2.804 |
| Eager | 单算子汇总 | 22.420 | 1.00x | — | — | — | 6.768 | 2.121 | 1.563 | 11.869 |
| Triton | `triton_per_fused_add_mean_mul_npu_rotary_mul_p_2` | 3.282 |  | — | — | — | 0.515 | 0.323 | 0.390 | 1.221 |
| Triton | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.326 |  | — | — | — | 0.902 | 0.325 | 0.193 | 3.051 |
| Triton | Triton 汇总 | 7.608 | 2.95x | — | — | — | 1.417 | 0.647 | 0.582 | 4.273 |
| TileLang Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_122407d0_kernel` | 4.175 |  | — | — | — | 0.366 | 0.423 | 1.122 | 0.512 |
| TileLang Ascend | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.547 |  | — | — | — | 1.305 | 0.177 | 0.194 | 3.018 |
| TileLang Ascend | TileLang Ascend 汇总 | 8.722 | 2.57x | — | — | — | 1.671 | 0.600 | 1.317 | 3.530 |
| TileLang PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_a78e1db8_kernel` | 3.256 |  | — | — | — | 0.283 | 0.390 | 1.026 | 0.487 |
| TileLang PTO | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.550 |  | — | — | — | 1.299 | 0.177 | 0.193 | 3.023 |
| TileLang PTO | TileLang PTO 汇总 | 7.806 | 2.87x | — | — | — | 1.582 | 0.567 | 1.218 | 3.510 |

### 第 12 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 16.922 | 1.00x | 13.060 | 8.417 | 1.740 | 5.312 | 0.001 | — | 2.434 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 17.178 | 0.99x | 13.098 | 8.516 | 1.745 | 5.421 | 0.001 | — | 2.463 |
| TileLang Ascend | `tl_mm_77b52018_kernel` | 14.894 | 1.14x | 12.970 | 0.493 | 1.870 | 7.132 | 0.001 | — | 0.839 |
| TileLang PTO | `tl_mm_f9a2fe57_kernel` | 14.891 | 1.14x | 12.975 | 0.495 | 1.865 | 6.836 | 0.001 | — | 0.838 |

### 第 13 组 · view + transpose + transpose + transpose + scaled_dot_product_attention + transpose + flatten

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot` | 1.826 |  | — | — | — | 0.149 | 0.253 | 0.200 | 0.633 |
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 15.197 |  | — | — | — | 2.748 | 0.009 | 4.058 | 7.461 |
| Eager | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 25.182 |  | 11.363 | 0.424 | 0.849 | 1.929 | 0.744 | 0.941 | 21.648 |
| Eager | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 5.793 |  | — | — | — | 0.785 | 0.003 | 1.972 | 2.638 |
| Eager | 单算子汇总 | 47.998 | 1.00x | 11.363 | 0.424 | 0.849 | 5.611 | 1.009 | 7.172 | 32.380 |
| Triton | `triton_poi_fused_logical_not_npu_fusion_attent_3` | 2.914 |  | — | — | — | 0.752 | 0.515 | 0.115 | 1.155 |
| Triton | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 15.798 |  | — | — | — | 2.787 | 0.009 | 4.676 | 7.745 |
| Triton | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 23.030 |  | 10.946 | 0.409 | 0.815 | 1.853 | 1.031 | 0.947 | 20.029 |
| Triton | `triton_poi_fused_clone_transpose_4` | 3.023 |  | — | — | — | 0.470 | 0.675 | 0.000 | 1.308 |
| Triton | Triton 汇总 | 44.765 | 1.07x | 10.946 | 0.409 | 0.815 | 5.862 | 2.231 | 5.738 | 30.238 |
| TileLang Ascend | `tl_logical_not_07b7d0af_kernel` | 2.644 |  | — | — | — | 0.179 | 0.446 | 0.061 | 0.478 |
| TileLang Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 27.730 |  | 11.123 | 0.415 | 0.815 | 2.129 | 0.942 | 0.954 | 29.585 |
| TileLang Ascend | TileLang Ascend 汇总 | 30.374 | 1.58x | 11.123 | 0.415 | 0.815 | 2.308 | 1.388 | 1.015 | 30.063 |
| TileLang PTO | `tl_logical_not_160190b7_kernel` | 2.519 |  | — | — | — | 0.338 | 0.354 | 0.207 | 0.468 |
| TileLang PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 26.658 |  | 11.568 | 0.432 | 0.846 | 2.337 | 0.984 | 0.944 | 23.166 |
| TileLang PTO | TileLang PTO 汇总 | 29.177 | 1.65x | 11.568 | 0.432 | 0.846 | 2.675 | 1.338 | 1.151 | 23.634 |

### 第 14 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 29.509 | 1.00x | 25.474 | 16.696 | 3.413 | 9.866 | 0.001 | — | 3.310 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 29.622 | 1.00x | 25.477 | 16.766 | 3.413 | 10.545 | 0.001 | — | 3.401 |
| TileLang Ascend | `tl_mm_20367e4f_kernel` | 27.617 | 1.07x | 25.584 | 0.564 | 3.562 | 13.788 | 0.001 | — | 1.075 |
| TileLang PTO | `tl_mm_515a7b0c_kernel` | 27.530 | 1.07x | 25.501 | 0.570 | 3.552 | 13.629 | 0.001 | — | 1.087 |

### 第 15 组 · add + square + mean + add + rsqrt + mul + mul + add

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.881 |  | — | — | — | 0.907 | 0.616 | 0.153 | 0.961 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.720 |  | — | — | — | 0.244 | 0.344 | 0.081 | 1.322 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 5.129 |  | — | — | — | 0.910 | 0.191 | 0.225 | 2.626 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.382 |  | — | — | — | 0.128 | 0.105 | 0.132 | 0.689 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.533 |  | — | — | — | 0.124 | 0.102 | 0.089 | 0.781 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.337 |  | — | — | — | 1.762 | 0.337 | 0.247 | 1.901 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.823 |  | — | — | — | 0.981 | 0.391 | 0.411 | 2.000 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.641 |  | — | — | — | 0.804 | 0.625 | 0.157 | 0.862 |
| Eager | 单算子汇总 | 24.447 | 1.00x | — | — | — | 5.859 | 2.711 | 1.494 | 11.142 |
| Triton | `triton_per_fused_add_mean_mul_pow_rsqrt_5` | 3.451 |  | — | — | — | 0.749 | 0.200 | 0.441 | 1.457 |
| Triton | `triton_poi_fused_7` | 3.282 |  | — | — | — | 0.755 | 0.312 | 0.130 | 1.437 |
| Triton | Triton 汇总 | 6.733 | 3.63x | — | — | — | 1.504 | 0.512 | 0.570 | 2.894 |
| TileLang Ascend | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_66060d4c_kernel` | 4.531 |  | — | — | — | 1.094 | 1.046 | 0.813 | 0.601 |
| TileLang Ascend | `tl_add_add_7b425360_kernel` | 3.912 |  | — | — | — | 0.763 | 0.726 | 0.515 | 0.494 |
| TileLang Ascend | TileLang Ascend 汇总 | 8.443 | 2.90x | — | — | — | 1.857 | 1.772 | 1.328 | 1.096 |
| TileLang PTO | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_0a66146d_kernel` | 4.664 |  | — | — | — | 0.923 | 1.020 | 1.305 | 0.627 |
| TileLang PTO | `tl_add_add_76f73f02_kernel` | 3.966 |  | — | — | — | 0.844 | 0.874 | 0.752 | 0.463 |
| TileLang PTO | TileLang PTO 汇总 | 8.630 | 2.83x | — | — | — | 1.767 | 1.894 | 2.057 | 1.090 |

### 第 18 组 · Linear + silu + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 39.951 |  | 35.495 | 23.105 | 2.660 | 9.067 | 0.001 | — | 2.651 |
| Eager | `aclnnSilu_SiluAiCore_Swish` | 3.755 |  | — | — | — | 0.689 | 0.412 | 0.461 | 1.175 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.811 |  | — | — | — | 1.741 | 0.780 | 0.373 | 0.906 |
| Eager | 单算子汇总 | 47.517 | 1.00x | 35.495 | 23.105 | 2.660 | 11.497 | 1.193 | 0.834 | 4.733 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 39.796 |  | 35.502 | 23.077 | 2.661 | 8.282 | 0.001 | — | 2.639 |
| Triton | `triton_poi_fused_matmul_silu_6` | 4.193 |  | — | — | — | 1.293 | 0.485 | 0.550 | 1.269 |
| Triton | Triton 汇总 | 43.988 | 1.08x | 35.502 | 23.077 | 2.661 | 9.575 | 0.486 | 0.550 | 3.908 |
| TileLang Ascend | `tl_mm_18f4130e_kernel` | 38.950 |  | 35.949 | 1.251 | 4.243 | 20.012 | 0.001 | — | 1.035 |
| TileLang Ascend | `tl_neg_exp_add_div_mul_6634622e_kernel` | 6.093 |  | — | — | — | 2.321 | 2.478 | 2.706 | 0.674 |
| TileLang Ascend | TileLang Ascend 汇总 | 45.043 | 1.05x | 35.949 | 1.251 | 4.243 | 22.332 | 2.478 | 2.706 | 1.709 |
| TileLang PTO | `tl_mm_4dd1757b_kernel` | 38.692 |  | 35.735 | 1.205 | 4.216 | 19.891 | 0.001 | — | 1.066 |
| TileLang PTO | `tl_neg_exp_add_div_mul_ad976726_kernel` | 5.459 |  | — | — | — | 2.205 | 2.433 | 2.599 | 0.514 |
| TileLang PTO | TileLang PTO 汇总 | 44.151 | 1.08x | 35.735 | 1.205 | 4.216 | 22.097 | 2.434 | 2.599 | 1.580 |

### 第 19 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 39.923 | 1.00x | 35.700 | 23.111 | 2.676 | 8.238 | 0.001 | — | 2.620 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 39.846 | 1.00x | 35.664 | 23.084 | 2.673 | 8.146 | 0.001 | — | 2.609 |
| TileLang Ascend | `tl_mm_18f4130e_kernel` | 38.719 | 1.03x | 35.840 | 1.298 | 4.228 | 15.536 | 0.001 | — | 1.099 |
| TileLang PTO | `tl_mm_4dd1757b_kernel` | 38.335 | 1.04x | 35.591 | 1.129 | 4.193 | 16.360 | 0.001 | — | 1.103 |

### 第 20 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 41.438 | 1.00x | 37.787 | 24.625 | 5.072 | 13.956 | 0.001 | — | 4.235 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 41.465 | 1.00x | 37.826 | 24.751 | 5.077 | 14.759 | 0.001 | — | 4.211 |
| TileLang Ascend | `tl_mm_d0dcf733_kernel` | 39.938 | 1.04x | 37.902 | 0.584 | 5.258 | 27.640 | 0.001 | — | 1.171 |
| TileLang PTO | `tl_mm_99057651_kernel` | 39.876 | 1.04x | 37.813 | 0.582 | 5.233 | 27.765 | 0.001 | — | 1.196 |

## transformer/qwen3-0_6b-prefill-bf16

| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |
| --- | ---: | ---: | ---: |
| Eager | 51 | 213.239 | 1.00x |
| Triton | N/A | N/A | N/A |
| TileLang Ascend | 17 | 99.561 | 2.14x |
| TileLang PTO | 17 | 102.555 | 2.08x |

Triton 诊断失败，未列入分组。

### 第 01 组 · float + square + mean + add + rsqrt + mul + to + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.229 |  | — | — | — | 0.210 | 0.324 | 0.212 | 1.193 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.815 |  | — | — | — | 0.223 | 0.354 | 0.074 | 1.048 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 5.246 |  | — | — | — | 0.975 | 0.189 | 0.222 | 2.655 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.498 |  | — | — | — | 0.129 | 0.105 | 0.140 | 0.742 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.577 |  | — | — | — | 0.128 | 0.104 | 0.084 | 0.801 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.323 |  | — | — | — | 1.764 | 0.338 | 0.247 | 1.912 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.369 |  | — | — | — | 0.237 | 0.261 | 0.351 | 1.347 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.858 |  | — | — | — | 0.853 | 0.231 | 0.560 | 2.122 |
| Eager | 单算子汇总 | 25.914 | 1.00x | — | — | — | 4.520 | 1.905 | 1.891 | 11.820 |
| TileLang Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_d77ae12d_kernel` | 3.900 | 6.64x | — | — | — | 0.846 | 0.941 | 1.102 | 0.875 |
| TileLang PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_0a3fed5c_kernel` | 4.638 | 5.59x | — | — | — | 0.681 | 0.952 | 1.724 | 0.950 |

### 第 02 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.051 | 1.00x | 1.971 | 4.607 | 1.221 | 4.014 | 0.001 | — | 2.168 |
| TileLang Ascend | `tl_mm_199fd140_kernel` | 6.109 | 1.15x | 2.197 | 0.633 | 1.884 | 4.322 | 0.001 | — | 0.781 |
| TileLang PTO | `tl_mm_b4b3caac_kernel` | 6.084 | 1.16x | 2.189 | 0.640 | 1.856 | 4.329 | 0.001 | — | 0.598 |

### 第 03 组 · view + float + square + mean + add + rsqrt + mul + to + mul + npu_rotary_mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.185 |  | — | — | — | 0.474 | 0.324 | 0.163 | 1.173 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.993 |  | — | — | — | 0.318 | 0.416 | 0.106 | 1.076 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.958 |  | — | — | — | 0.947 | 0.208 | 0.264 | 2.335 |
| Eager | `aclnnAdds_AddAiCore_Add` | 2.054 |  | — | — | — | 0.258 | 0.440 | 0.331 | 0.882 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.833 |  | — | — | — | 0.157 | 0.126 | 0.328 | 0.784 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.887 |  | — | — | — | 1.970 | 0.343 | 0.265 | 2.132 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.133 |  | — | — | — | 0.366 | 0.205 | 0.221 | 1.745 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.377 |  | — | — | — | 0.948 | 0.165 | 0.538 | 2.427 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.966 |  | — | — | — | 0.858 | 0.174 | 0.540 | 2.825 |
| Eager | 单算子汇总 | 31.385 | 1.00x | — | — | — | 6.295 | 2.401 | 2.755 | 15.378 |
| TileLang Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_4031ea61_kernel` | 3.890 |  | — | — | — | 0.521 | 0.452 | 1.510 | 0.485 |
| TileLang Ascend | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.843 |  | — | — | — | 1.300 | 0.303 | 0.475 | 2.698 |
| TileLang Ascend | TileLang Ascend 汇总 | 8.733 | 3.59x | — | — | — | 1.820 | 0.755 | 1.985 | 3.183 |
| TileLang PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_8361915e_kernel` | 3.537 |  | — | — | — | 0.433 | 0.427 | 1.345 | 0.410 |
| TileLang PTO | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 5.004 |  | — | — | — | 1.274 | 0.311 | 0.484 | 2.837 |
| TileLang PTO | TileLang PTO 汇总 | 8.542 | 3.67x | — | — | — | 1.707 | 0.738 | 1.829 | 3.247 |

### 第 04 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 5.494 | 1.00x | 1.151 | 3.123 | 0.917 | 2.503 | 0.001 | — | 2.115 |
| TileLang Ascend | `tl_mm_85f87b75_kernel` | 5.265 | 1.04x | 1.333 | 0.397 | 1.315 | 3.745 | 0.001 | — | 0.536 |
| TileLang PTO | `tl_mm_f5b87d94_kernel` | 5.132 | 1.07x | 1.335 | 0.413 | 1.406 | 3.577 | 0.001 | — | 0.546 |

### 第 05 组 · view + float + square + mean + add + rsqrt + mul + to + mul + npu_rotary_mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.166 |  | — | — | — | 0.481 | 0.295 | 0.145 | 1.533 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.643 |  | — | — | — | 0.237 | 0.278 | 0.082 | 1.095 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.509 |  | — | — | — | 0.903 | 0.171 | 0.240 | 2.115 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.819 |  | — | — | — | 0.256 | 0.298 | 0.298 | 0.846 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 2.038 |  | — | — | — | 0.300 | 0.255 | 0.300 | 0.749 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.539 |  | — | — | — | 1.967 | 0.337 | 0.250 | 1.905 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.401 |  | — | — | — | 0.254 | 0.354 | 0.274 | 1.817 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.559 |  | — | — | — | 0.749 | 0.155 | 0.502 | 2.054 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.427 |  | — | — | — | 0.881 | 0.319 | 0.266 | 3.142 |
| Eager | 单算子汇总 | 29.100 | 1.00x | — | — | — | 6.028 | 2.462 | 2.358 | 15.255 |
| TileLang Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_76821e74_kernel` | 3.335 |  | — | — | — | 0.297 | 0.392 | 1.107 | 0.506 |
| TileLang Ascend | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.427 |  | — | — | — | 1.257 | 0.141 | 0.264 | 2.947 |
| TileLang Ascend | TileLang Ascend 汇总 | 7.762 | 3.75x | — | — | — | 1.554 | 0.533 | 1.370 | 3.453 |
| TileLang PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_9f186cbc_kernel` | 2.952 |  | — | — | — | 0.223 | 0.377 | 1.002 | 0.420 |
| TileLang PTO | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.372 |  | — | — | — | 1.261 | 0.141 | 0.259 | 2.888 |
| TileLang PTO | TileLang PTO 汇总 | 7.325 | 3.97x | — | — | — | 1.484 | 0.517 | 1.260 | 3.308 |

### 第 06 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 5.477 | 1.00x | 1.151 | 3.100 | 0.917 | 2.480 | 0.001 | — | 2.120 |
| TileLang Ascend | `tl_mm_85f87b75_kernel` | 5.353 | 1.02x | 1.347 | 0.376 | 1.397 | 3.908 | 0.001 | — | 0.632 |
| TileLang PTO | `tl_mm_f5b87d94_kernel` | 5.055 | 1.08x | 1.301 | 0.363 | 1.391 | 3.642 | 0.001 | — | 0.610 |

### 第 11 组 · scaled_dot_product_attention + transpose + flatten

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot` | 1.868 |  | — | — | — | 0.165 | 0.268 | 0.199 | 0.647 |
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 15.242 |  | — | — | — | 2.745 | 0.009 | 4.333 | 7.200 |
| Eager | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 15.354 |  | 0.952 | 0.510 | 0.451 | 1.348 | 0.506 | 1.472 | 21.046 |
| Eager | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 5.777 |  | — | — | — | 0.877 | 0.003 | 2.012 | 2.550 |
| Eager | 单算子汇总 | 38.240 | 1.00x | 0.952 | 0.510 | 0.451 | 5.135 | 0.786 | 8.015 | 31.442 |
| TileLang Ascend | `tl_logical_not_07b7d0af_kernel` | 2.509 |  | — | — | — | 0.381 | 0.403 | 0.072 | 0.560 |
| TileLang Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 15.613 |  | 0.914 | 0.492 | 0.433 | 1.591 | 0.641 | 1.364 | 21.641 |
| TileLang Ascend | TileLang Ascend 汇总 | 18.122 | 2.11x | 0.914 | 0.492 | 0.433 | 1.972 | 1.044 | 1.436 | 22.201 |
| TileLang PTO | `tl_logical_not_160190b7_kernel` | 2.176 |  | — | — | — | 0.165 | 0.424 | 0.132 | 0.451 |
| TileLang PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 19.798 |  | 1.021 | 0.547 | 0.484 | 1.681 | 0.556 | 1.444 | 24.684 |
| TileLang PTO | TileLang PTO 汇总 | 21.975 | 1.74x | 1.021 | 0.547 | 0.484 | 1.847 | 0.979 | 1.576 | 25.134 |

### 第 12 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 8.266 | 1.00x | 2.249 | 2.784 | 1.790 | 5.352 | 0.001 | — | 2.614 |
| TileLang Ascend | `tl_mm_b0e1869d_kernel` | 7.386 | 1.12x | 2.682 | 0.427 | 2.768 | 5.723 | 0.001 | — | 0.941 |
| TileLang PTO | `tl_mm_ff0b3395_kernel` | 7.133 | 1.16x | 2.588 | 0.426 | 2.761 | 5.570 | 0.001 | — | 0.871 |

### 第 13 组 · add + float + square + mean + add + rsqrt + mul + to + mul + add

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.732 |  | — | — | — | 0.842 | 0.595 | 0.390 | 1.019 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 2.906 |  | — | — | — | 0.237 | 0.396 | 0.237 | 1.094 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.633 |  | — | — | — | 0.246 | 0.288 | 0.085 | 1.140 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.834 |  | — | — | — | 0.781 | 0.187 | 0.230 | 2.330 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.491 |  | — | — | — | 0.129 | 0.105 | 0.140 | 0.720 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.543 |  | — | — | — | 0.128 | 0.105 | 0.085 | 0.788 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.305 |  | — | — | — | 1.783 | 0.337 | 0.247 | 1.873 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.362 |  | — | — | — | 0.233 | 0.335 | 0.260 | 1.195 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.792 |  | — | — | — | 0.832 | 0.204 | 0.563 | 2.109 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.627 |  | — | — | — | 0.856 | 0.634 | 0.401 | 0.879 |
| Eager | 单算子汇总 | 30.224 | 1.00x | — | — | — | 6.068 | 3.185 | 2.638 | 13.147 |
| TileLang Ascend | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_b11b56cf_kernel` | 4.653 |  | — | — | — | 1.481 | 0.957 | 1.189 | 1.011 |
| TileLang Ascend | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_2ff50c8d_kernel` | 3.308 |  | — | — | — | 0.655 | 0.707 | 0.515 | 0.663 |
| TileLang Ascend | TileLang Ascend 汇总 | 7.961 | 3.80x | — | — | — | 2.136 | 1.664 | 1.704 | 1.673 |
| TileLang PTO | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_bd116b2d_kernel` | 5.103 |  | — | — | — | 0.947 | 0.936 | 2.030 | 1.204 |
| TileLang PTO | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_9e71afdf_kernel` | 3.256 |  | — | — | — | 0.590 | 0.742 | 0.470 | 0.609 |
| TileLang PTO | TileLang PTO 汇总 | 8.359 | 3.62x | — | — | — | 1.536 | 1.679 | 2.500 | 1.813 |

### 第 14 组 · Linear + silu + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 8.108 |  | 2.435 | 2.990 | 1.639 | 4.280 | 0.001 | — | 2.262 |
| Eager | `aclnnSilu_SiluAiCore_Swish` | 3.251 |  | — | — | — | 0.469 | 0.279 | 0.548 | 1.020 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.005 |  | — | — | — | 1.031 | 0.671 | 0.704 | 0.964 |
| Eager | 单算子汇总 | 14.365 | 1.00x | 2.435 | 2.990 | 1.639 | 5.780 | 0.951 | 1.251 | 4.246 |
| TileLang Ascend | `tl_mm_1ce5ad41_kernel` | 6.624 |  | 2.874 | 0.686 | 2.227 | 4.665 | 0.001 | — | 0.785 |
| TileLang Ascend | `tl_cast_cast_neg_exp_add_div_cast_cast_cast_6560235c_kernel` | 5.194 |  | — | — | — | 1.940 | 2.554 | 2.845 | 0.669 |
| TileLang Ascend | TileLang Ascend 汇总 | 11.818 | 1.22x | 2.874 | 0.686 | 2.227 | 6.605 | 2.555 | 2.845 | 1.454 |
| TileLang PTO | `tl_mm_781bfb8b_kernel` | 6.514 |  | 2.845 | 0.685 | 2.227 | 4.615 | 0.001 | — | 0.593 |
| TileLang PTO | `tl_cast_cast_neg_exp_add_div_cast_cast_cast_bb9560d5_kernel` | 4.954 |  | — | — | — | 1.904 | 2.548 | 2.753 | 0.616 |
| TileLang PTO | TileLang PTO 汇总 | 11.468 | 1.25x | 2.845 | 0.685 | 2.227 | 6.519 | 2.549 | 2.753 | 1.209 |

### 第 15 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.785 | 1.00x | 2.442 | 2.967 | 1.646 | 3.850 | 0.001 | — | 2.339 |
| TileLang Ascend | `tl_mm_1ce5ad41_kernel` | 6.061 | 1.28x | 2.910 | 0.619 | 2.380 | 4.143 | 0.001 | — | 0.793 |
| TileLang PTO | `tl_mm_781bfb8b_kernel` | 5.831 | 1.34x | 2.828 | 0.613 | 2.320 | 3.970 | 0.001 | — | 0.604 |

### 第 16 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 9.938 | 1.00x | 3.273 | 2.591 | 2.604 | 7.066 | 0.001 | — | 3.045 |
| TileLang Ascend | `tl_mm_d0f45704_kernel` | 11.090 | 0.90x | 3.742 | 0.398 | 3.803 | 9.675 | 0.001 | — | 1.019 |
| TileLang PTO | `tl_mm_58806232_kernel` | 11.014 | 0.90x | 3.744 | 0.402 | 3.861 | 9.592 | 0.001 | — | 0.965 |
