# 算子分析表格

[常规性能报告](report.md)

总表和分组均取诊断采集的每次 forward 均值。算子个数按 kernel 执行次数统计。组号沿用[详细报告](op_analysis.md)，省略无设备任务的组。

加速比 = 同一测例或组内的 Eager kernel 总耗时 / 该后端 kernel 总耗时。耗时先汇总再取三位小数。

MTE2、MTE3、SCALAR 分别合计 Cube 和 Vector 的同名流水线耗时。— 表示不适用，N/A 表示数据缺失。

## transformer/clip-vit-b32

| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |
| --- | ---: | ---: | ---: |
| Eager | 18 | 110.770 | 1.00x |
| Triton | 15 | 94.909 | 1.17x |
| TileLang Ascend | 11 | 76.881 | 1.44x |
| TileLang PTO | 11 | 77.159 | 1.44x |

### 第 01 组 · layer_norm

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5.268 | 1.00x | — | — | — | 1.013 | 1.717 | 0.423 | 2.635 |
| Triton | `triton_per_fused_native_layer_norm_0` | 2.617 | 2.01x | — | — | — | 0.284 | 0.317 | 0.471 | 0.800 |
| TileLang Ascend | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_51b31d04_kernel` | 2.761 | 1.91x | — | — | — | 0.599 | 0.415 | 0.765 | 0.535 |
| TileLang PTO | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_f793dcf6_kernel` | 2.718 | 1.94x | — | — | — | 0.584 | 0.412 | 0.742 | 0.533 |

### 第 02 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.098 | 1.00x | 4.067 | 5.202 | 0.849 | 2.534 | 0.001 | — | 1.626 |
| Triton | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.088 | 1.00x | 4.075 | 5.190 | 0.850 | 2.500 | 0.001 | — | 1.648 |
| TileLang Ascend | `tl_addmm_2b353518_kernel` | 6.595 | 1.08x | 4.343 | 0.053 | 1.324 | 4.238 | 0.168 | 0.055 | 1.934 |
| TileLang PTO | `tl_addmm_ea7eb78a_kernel` | 6.551 | 1.08x | 4.328 | 0.054 | 1.332 | 4.264 | 0.166 | 0.041 | 1.981 |

### 第 05 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.948 | 1.00x | 4.099 | 5.040 | 0.855 | 2.145 | 0.001 | — | 1.647 |
| Triton | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.941 | 1.00x | 4.092 | 5.038 | 0.854 | 2.147 | 0.001 | — | 1.655 |
| TileLang Ascend | `tl_addmm_2b353518_kernel` | 6.420 | 1.08x | 4.418 | 0.055 | 1.218 | 3.357 | 0.216 | 0.055 | 1.636 |
| TileLang PTO | `tl_addmm_ea7eb78a_kernel` | 6.464 | 1.07x | 4.443 | 0.056 | 1.226 | 3.431 | 0.216 | 0.041 | 1.713 |

### 第 08 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.913 | 1.00x | 4.085 | 5.041 | 0.852 | 2.174 | 0.001 | — | 1.606 |
| Triton | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.979 | 0.99x | 4.098 | 5.055 | 0.855 | 2.169 | 0.001 | — | 1.675 |
| TileLang Ascend | `tl_addmm_2b353518_kernel` | 6.901 | 1.00x | 4.569 | 0.057 | 1.223 | 3.222 | 0.222 | 0.055 | 2.410 |
| TileLang PTO | `tl_addmm_ea7eb78a_kernel` | 6.879 | 1.00x | 4.584 | 0.057 | 1.247 | 3.324 | 0.222 | 0.041 | 2.473 |

### 第 11 组 · scaled_dot_product_attention + transpose + reshape

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 11.496 |  | — | — | — | 3.041 | 0.010 | 2.103 | 5.316 |
| Eager | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 6.310 |  | 1.391 | 0.147 | 0.214 | 0.796 | 0.521 | 0.272 | 6.769 |
| Eager | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 4.545 |  | — | — | — | 1.120 | 0.003 | 0.987 | 1.920 |
| Eager | 单算子汇总 | 22.350 | 1.00x | 1.391 | 0.147 | 0.214 | 4.957 | 0.534 | 3.362 | 14.005 |
| Triton | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 11.304 |  | — | — | — | 2.982 | 0.010 | 2.013 | 5.320 |
| Triton | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 6.302 |  | 1.384 | 0.147 | 0.213 | 0.815 | 0.521 | 0.272 | 6.767 |
| Triton | `triton_poi_fused_clone_transpose_1` | 1.924 |  | — | — | — | 0.256 | 0.197 | 0.207 | 0.700 |
| Triton | Triton 汇总 | 19.530 | 1.14x | 1.384 | 0.147 | 0.213 | 4.054 | 0.728 | 2.492 | 12.787 |
| TileLang Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 6.217 | 3.59x | 1.353 | 0.143 | 0.208 | 0.737 | 0.511 | 0.272 | 6.904 |
| TileLang PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 6.376 | 3.51x | 1.377 | 0.146 | 0.212 | 0.748 | 0.509 | 0.272 | 7.113 |

### 第 12 组 · Linear + add + layer_norm + Linear + add

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.076 |  | 4.065 | 5.198 | 0.848 | 2.525 | 0.001 | — | 1.618 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.722 |  | — | — | — | 0.820 | 0.620 | 0.094 | 0.967 |
| Eager | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5.367 |  | — | — | — | 1.014 | 1.785 | 0.558 | 2.405 |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 18.393 |  | 15.365 | 16.402 | 3.266 | 11.794 | 0.001 | — | 2.907 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.305 |  | — | — | — | 0.679 | 0.545 | 0.105 | 1.100 |
| Eager | 单算子汇总 | 35.863 | 1.00x | 19.430 | 21.600 | 4.114 | 16.831 | 2.953 | 0.757 | 8.996 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 7.075 |  | 4.088 | 5.170 | 0.850 | 2.516 | 0.001 | — | 1.620 |
| Triton | `triton_per_fused_addmm_native_layer_norm_2` | 2.783 |  | — | — | — | 0.516 | 0.315 | 0.510 | 0.833 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 18.249 |  | 15.379 | 16.337 | 3.266 | 11.032 | 0.001 | — | 2.826 |
| Triton | `triton_poi_fused_addmm_4` | 2.965 |  | — | — | — | 0.709 | 0.265 | 0.247 | 1.228 |
| Triton | Triton 汇总 | 31.071 | 1.15x | 19.467 | 21.506 | 4.116 | 14.773 | 0.582 | 0.757 | 6.507 |
| TileLang Ascend | `tl_mm_479823d7_kernel` | 5.877 |  | 4.113 | 0.156 | 1.195 | 3.866 | 0.001 | — | 0.597 |
| TileLang Ascend | `tl_add_add_sum_div_add_add_sub_square_sum_a_98a2b272_kernel` | 3.165 |  | — | — | — | 0.607 | 0.449 | 0.793 | 0.973 |
| TileLang Ascend | `tl_mm_8a6a0d44_kernel` | 17.186 |  | 15.381 | 0.266 | 4.521 | 15.568 | 0.001 | — | 1.152 |
| TileLang Ascend | `tl_add_add_add_add_f44e63c6_kernel` | 2.630 |  | — | — | — | 0.638 | 0.476 | 0.097 | 1.108 |
| TileLang Ascend | TileLang Ascend 汇总 | 28.858 | 1.24x | 19.494 | 0.421 | 5.717 | 20.681 | 0.926 | 0.890 | 3.831 |
| TileLang PTO | `tl_mm_db013bbf_kernel` | 5.884 |  | 4.119 | 0.157 | 1.200 | 3.877 | 0.001 | — | 0.610 |
| TileLang PTO | `tl_add_add_sum_div_add_add_sub_square_sum_a_8917ced8_kernel` | 3.273 |  | — | — | — | 0.647 | 0.465 | 0.785 | 1.055 |
| TileLang PTO | `tl_mm_4096b027_kernel` | 17.168 |  | 15.379 | 0.268 | 4.535 | 15.552 | 0.001 | — | 1.163 |
| TileLang PTO | `tl_add_add_add_add_0db21bab_kernel` | 2.716 |  | — | — | — | 0.630 | 0.491 | 0.093 | 1.184 |
| TileLang PTO | TileLang PTO 汇总 | 29.040 | 1.23x | 19.499 | 0.425 | 5.736 | 20.707 | 0.959 | 0.878 | 4.013 |

### 第 13 组 · Linear + mul + Sigmoid + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 17.667 |  | 13.520 | 11.513 | 1.604 | 3.732 | 0.001 | — | 2.258 |
| Eager | `aclnnMuls_MulAiCore_Mul` | 3.000 |  | — | — | — | 0.789 | 0.631 | 0.489 | 1.130 |
| Eager | `aclnnSigmoid_SigmoidAiCore_Sigmoid` | 3.361 |  | — | — | — | 0.950 | 0.209 | 0.260 | 1.350 |
| Eager | `aclnnMul_MulAiCore_Mul` | 2.303 |  | — | — | — | 0.721 | 0.378 | 0.197 | 1.124 |
| Eager | 单算子汇总 | 26.330 | 1.00x | 13.520 | 11.513 | 1.604 | 6.193 | 1.219 | 0.946 | 5.863 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 17.673 |  | 13.512 | 11.572 | 1.593 | 3.713 | 0.001 | — | 2.221 |
| Triton | `triton_poi_fused_addmm_mul_sigmoid_view_3` | 3.010 |  | — | — | — | 0.509 | 0.283 | 0.680 | 0.930 |
| Triton | Triton 汇总 | 20.682 | 1.27x | 13.512 | 11.572 | 1.593 | 4.222 | 0.284 | 0.680 | 3.150 |
| TileLang Ascend | `tl_mm_cc2d587e_kernel` | 15.898 |  | 13.575 | 0.518 | 1.695 | 7.230 | 0.001 | — | 0.632 |
| TileLang Ascend | `tl_add_add_mul_sigmoid_mul_d9061867_kernel` | 3.229 |  | — | — | — | 0.889 | 1.216 | 1.130 | 0.713 |
| TileLang Ascend | TileLang Ascend 汇总 | 19.127 | 1.38x | 13.575 | 0.518 | 1.695 | 8.119 | 1.217 | 1.130 | 1.345 |
| TileLang PTO | `tl_mm_e4d3766c_kernel` | 15.909 |  | 13.595 | 0.522 | 1.695 | 7.396 | 0.001 | — | 0.617 |
| TileLang PTO | `tl_add_add_mul_sigmoid_mul_1aa62e39_kernel` | 3.222 |  | — | — | — | 0.888 | 1.183 | 1.161 | 0.662 |
| TileLang PTO | TileLang PTO 汇总 | 19.131 | 1.38x | 13.595 | 0.522 | 1.695 | 8.284 | 1.184 | 1.161 | 1.278 |

## transformer/qwen3-0_6b-prefill

| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |
| --- | ---: | ---: | ---: |
| Eager | 43 | 345.581 | 1.00x |
| Triton | 21 | 276.601 | 1.25x |
| TileLang Ascend | 15 | 247.360 | 1.40x |
| TileLang PTO | 15 | 250.998 | 1.38x |

### 第 02 组 · square + mean + add + rsqrt + mul + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.478 |  | — | — | — | 0.246 | 0.347 | 0.083 | 1.077 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 5.336 |  | — | — | — | 1.025 | 0.220 | 0.285 | 2.143 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.299 |  | — | — | — | 0.110 | 0.083 | 0.141 | 0.628 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.434 |  | — | — | — | 0.103 | 0.080 | 0.122 | 0.624 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.120 |  | — | — | — | 1.815 | 0.342 | 0.250 | 1.240 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.368 |  | — | — | — | 1.037 | 0.299 | 0.416 | 1.407 |
| Eager | 单算子汇总 | 18.035 | 1.00x | — | — | — | 4.336 | 1.371 | 1.298 | 7.119 |
| Triton | `triton_per_fused_add_mean_mul_pow_rsqrt_0` | 2.645 | 6.82x | — | — | — | 0.463 | 0.290 | 0.344 | 0.772 |
| TileLang Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_a9e829fa_kernel` | 3.582 | 5.03x | — | — | — | 0.639 | 1.020 | 0.822 | 0.581 |
| TileLang PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_aee30219_kernel` | 4.521 | 3.99x | — | — | — | 0.582 | 1.030 | 1.412 | 0.636 |

### 第 04 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 29.180 | 1.00x | 25.499 | 16.514 | 2.348 | 8.242 | 0.001 | — | 2.339 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 29.209 | 1.00x | 25.496 | 16.602 | 2.348 | 8.037 | 0.001 | — | 2.315 |
| TileLang Ascend | `tl_mm_977d9a89_kernel` | 28.774 | 1.01x | 25.749 | 1.171 | 3.684 | 16.889 | 0.001 | — | 1.008 |
| TileLang PTO | `tl_mm_03450305_kernel` | 28.410 | 1.03x | 25.479 | 1.122 | 3.633 | 16.588 | 0.001 | — | 1.219 |

### 第 05 组 · Q 分支 RMSNorm + RoPE

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 3.075 |  | — | — | — | 0.596 | 0.513 | 0.114 | 1.403 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.570 |  | — | — | — | 0.946 | 0.214 | 0.362 | 1.648 |
| Eager | `aclnnAdds_AddAiCore_Add` | 2.057 |  | — | — | — | 0.245 | 0.466 | 0.312 | 0.873 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.740 |  | — | — | — | 0.155 | 0.121 | 0.332 | 0.616 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.673 |  | — | — | — | 2.000 | 0.349 | 0.273 | 1.467 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.967 |  | — | — | — | 1.787 | 0.461 | 0.268 | 1.367 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.432 |  | — | — | — | 1.152 | 0.380 | 0.449 | 1.882 |
| Eager | 单算子汇总 | 23.513 | 1.00x | — | — | — | 6.881 | 2.504 | 2.109 | 9.256 |
| Triton | `triton_per_fused_add_mean_mul_npu_rotary_mul_p_1` | 3.726 |  | — | — | — | 0.718 | 0.409 | 0.839 | 1.023 |
| Triton | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.193 |  | — | — | — | 1.316 | 0.420 | 0.350 | 1.784 |
| Triton | Triton 汇总 | 7.919 | 2.97x | — | — | — | 2.034 | 0.829 | 1.188 | 2.807 |
| TileLang Ascend | `tl_rmsnorm_rope_5057d266_kernel` | 4.353 | 5.40x | — | — | — | 0.661 | 0.398 | 1.999 | 0.501 |
| TileLang PTO | `tl_rmsnorm_rope_385972e0_kernel` | 4.359 | 5.39x | — | — | — | 0.648 | 0.464 | 1.994 | 0.517 |

### 第 08 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 16.706 | 1.00x | 13.069 | 8.416 | 1.741 | 5.346 | 0.001 | — | 2.140 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 16.576 | 1.01x | 13.019 | 8.413 | 1.734 | 5.187 | 0.001 | — | 2.132 |
| TileLang Ascend | `tl_mm_77b52018_kernel` | 14.950 | 1.12x | 12.985 | 0.552 | 1.868 | 7.087 | 0.001 | — | 0.679 |
| TileLang PTO | `tl_mm_f9a2fe57_kernel` | 15.067 | 1.11x | 12.999 | 0.562 | 1.866 | 8.642 | 0.001 | — | 0.703 |

### 第 09 组 · K 分支 RMSNorm + RoPE

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.710 |  | — | — | — | 0.564 | 0.300 | 0.080 | 1.196 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 2.869 |  | — | — | — | 1.005 | 0.159 | 0.247 | 1.448 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.716 |  | — | — | — | 0.249 | 0.369 | 0.248 | 0.813 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.834 |  | — | — | — | 0.328 | 0.263 | 0.306 | 0.593 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.973 |  | — | — | — | 2.077 | 0.343 | 0.256 | 1.263 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.680 |  | — | — | — | 1.684 | 0.457 | 0.255 | 1.212 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.700 |  | — | — | — | 0.985 | 0.344 | 0.212 | 2.216 |
| Eager | 单算子汇总 | 20.481 | 1.00x | — | — | — | 6.892 | 2.236 | 1.602 | 8.740 |
| Triton | `triton_per_fused_add_mean_mul_npu_rotary_mul_p_2` | 3.076 |  | — | — | — | 0.461 | 0.228 | 0.458 | 0.959 |
| Triton | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.666 |  | — | — | — | 1.218 | 0.380 | 0.204 | 1.908 |
| Triton | Triton 汇总 | 6.742 | 3.04x | — | — | — | 1.680 | 0.608 | 0.663 | 2.867 |
| TileLang Ascend | `tl_rmsnorm_rope_09054631_kernel` | 3.563 | 5.75x | — | — | — | 0.324 | 0.341 | 1.302 | 0.618 |
| TileLang PTO | `tl_rmsnorm_rope_98c6a5f0_kernel` | 3.579 | 5.72x | — | — | — | 0.311 | 0.427 | 1.291 | 0.603 |

### 第 12 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 16.793 | 1.00x | 13.065 | 8.415 | 1.740 | 5.437 | 0.001 | — | 2.194 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 16.608 | 1.01x | 13.099 | 8.501 | 1.745 | 4.813 | 0.001 | — | 2.160 |
| TileLang Ascend | `tl_mm_77b52018_kernel` | 15.454 | 1.09x | 13.279 | 0.740 | 1.912 | 6.426 | 0.001 | — | 0.685 |
| TileLang PTO | `tl_mm_f9a2fe57_kernel` | 15.411 | 1.09x | 13.169 | 0.767 | 1.893 | 7.847 | 0.001 | — | 0.702 |

### 第 13 组 · view + transpose + transpose + transpose + scaled_dot_product_attention + transpose + flatten

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot` | 2.172 |  | — | — | — | 0.501 | 0.248 | 0.193 | 0.613 |
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 13.744 |  | — | — | — | 2.929 | 0.009 | 4.229 | 5.194 |
| Eager | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 18.035 |  | 10.868 | 0.406 | 0.811 | 2.027 | 0.826 | 0.942 | 8.562 |
| Eager | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 5.347 |  | — | — | — | 0.980 | 0.003 | 2.016 | 1.786 |
| Eager | 单算子汇总 | 39.298 | 1.00x | 10.868 | 0.406 | 0.811 | 6.437 | 1.086 | 7.381 | 16.155 |
| Triton | `triton_poi_fused_logical_not_npu_fusion_attent_3` | 2.841 |  | — | — | — | 0.417 | 0.434 | 0.108 | 1.051 |
| Triton | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 13.534 |  | — | — | — | 2.878 | 0.009 | 4.580 | 4.976 |
| Triton | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 18.071 |  | 10.924 | 0.408 | 0.817 | 2.063 | 1.001 | 0.938 | 8.464 |
| Triton | `triton_poi_fused_clone_transpose_4` | 2.762 |  | — | — | — | 0.499 | 0.667 | 0.000 | 0.958 |
| Triton | Triton 汇总 | 37.208 | 1.06x | 10.924 | 0.408 | 0.817 | 5.857 | 2.111 | 5.625 | 15.449 |
| TileLang Ascend | `tl_logical_not_07b7d0af_kernel` | 2.110 |  | — | — | — | 0.164 | 0.411 | 0.057 | 0.476 |
| TileLang Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 18.382 |  | 10.758 | 0.402 | 0.788 | 2.936 | 0.863 | 0.974 | 7.990 |
| TileLang Ascend | TileLang Ascend 汇总 | 20.492 | 1.92x | 10.758 | 0.402 | 0.788 | 3.099 | 1.274 | 1.031 | 8.466 |
| TileLang PTO | `tl_logical_not_160190b7_kernel` | 2.120 |  | — | — | — | 0.162 | 0.414 | 0.057 | 0.499 |
| TileLang PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 18.740 |  | 10.913 | 0.407 | 0.798 | 2.645 | 0.861 | 0.925 | 8.836 |
| TileLang PTO | TileLang PTO 汇总 | 20.860 | 1.88x | 10.913 | 0.407 | 0.798 | 2.807 | 1.274 | 0.983 | 9.335 |

### 第 14 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 29.245 | 1.00x | 25.467 | 16.667 | 3.412 | 10.105 | 0.001 | — | 3.045 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 29.205 | 1.00x | 25.456 | 16.621 | 3.411 | 9.807 | 0.001 | — | 3.039 |
| TileLang Ascend | `tl_mm_20367e4f_kernel` | 27.563 | 1.06x | 25.566 | 0.541 | 3.561 | 14.669 | 0.001 | — | 0.829 |
| TileLang PTO | `tl_mm_515a7b0c_kernel` | 28.105 | 1.04x | 25.804 | 0.803 | 3.598 | 16.310 | 0.001 | — | 0.951 |

### 第 15 组 · add + square + mean + add + rsqrt + mul + mul + add

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAdd_AddAiCore_Add` | 3.425 |  | — | — | — | 1.159 | 0.656 | 0.198 | 0.797 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.633 |  | — | — | — | 0.248 | 0.346 | 0.081 | 1.227 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.734 |  | — | — | — | 0.947 | 0.205 | 0.264 | 1.962 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.526 |  | — | — | — | 0.105 | 0.250 | 0.136 | 0.695 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.402 |  | — | — | — | 0.103 | 0.081 | 0.123 | 0.583 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.584 |  | — | — | — | 1.827 | 0.332 | 0.243 | 1.243 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.728 |  | — | — | — | 1.009 | 0.424 | 0.499 | 1.400 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.862 |  | — | — | — | 0.824 | 0.629 | 0.157 | 0.980 |
| Eager | 单算子汇总 | 24.894 | 1.00x | — | — | — | 6.224 | 2.923 | 1.700 | 8.887 |
| Triton | `triton_per_fused_add_mean_mul_pow_rsqrt_5` | 3.243 |  | — | — | — | 0.664 | 0.355 | 0.443 | 0.892 |
| Triton | `triton_poi_fused_7` | 3.181 |  | — | — | — | 0.752 | 0.344 | 0.274 | 1.174 |
| Triton | Triton 汇总 | 6.424 | 3.88x | — | — | — | 1.416 | 0.699 | 0.717 | 2.065 |
| TileLang Ascend | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_66060d4c_kernel` | 3.615 |  | — | — | — | 0.878 | 1.075 | 0.757 | 0.567 |
| TileLang Ascend | `tl_add_add_7b425360_kernel` | 3.006 |  | — | — | — | 0.976 | 0.565 | 0.403 | 0.476 |
| TileLang Ascend | TileLang Ascend 汇总 | 6.621 | 3.76x | — | — | — | 1.854 | 1.640 | 1.160 | 1.043 |
| TileLang PTO | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_0a66146d_kernel` | 4.318 |  | — | — | — | 0.840 | 0.941 | 1.355 | 0.583 |
| TileLang PTO | `tl_add_add_76f73f02_kernel` | 3.127 |  | — | — | — | 0.704 | 0.527 | 0.384 | 0.572 |
| TileLang PTO | TileLang PTO 汇总 | 7.445 | 3.34x | — | — | — | 1.544 | 1.469 | 1.739 | 1.155 |

### 第 18 组 · Linear + silu + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 39.212 |  | 35.418 | 22.729 | 2.655 | 8.917 | 0.001 | — | 2.326 |
| Eager | `aclnnSilu_SiluAiCore_Swish` | 3.375 |  | — | — | — | 0.663 | 0.305 | 0.438 | 0.757 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.370 |  | — | — | — | 1.780 | 0.876 | 0.379 | 0.873 |
| Eager | 单算子汇总 | 46.957 | 1.00x | 35.418 | 22.729 | 2.655 | 11.359 | 1.182 | 0.817 | 3.956 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 39.627 |  | 35.560 | 23.097 | 2.665 | 8.823 | 0.001 | — | 2.350 |
| Triton | `triton_poi_fused_matmul_silu_6` | 3.894 |  | — | — | — | 1.102 | 0.423 | 0.542 | 0.993 |
| Triton | Triton 汇总 | 43.522 | 1.08x | 35.560 | 23.097 | 2.665 | 9.925 | 0.424 | 0.542 | 3.343 |
| TileLang Ascend | `tl_mm_18f4130e_kernel` | 38.484 |  | 35.564 | 1.133 | 4.199 | 19.693 | 0.001 | — | 0.857 |
| TileLang Ascend | `tl_neg_exp_add_div_mul_6634622e_kernel` | 4.837 |  | — | — | — | 2.160 | 2.147 | 2.414 | 0.628 |
| TileLang Ascend | TileLang Ascend 汇总 | 43.321 | 1.08x | 35.564 | 1.133 | 4.199 | 21.853 | 2.148 | 2.414 | 1.486 |
| TileLang PTO | `tl_mm_4dd1757b_kernel` | 39.315 |  | 35.929 | 1.568 | 4.242 | 18.692 | 0.001 | — | 0.989 |
| TileLang PTO | `tl_neg_exp_add_div_mul_ad976726_kernel` | 4.929 |  | — | — | — | 2.156 | 1.959 | 2.388 | 0.738 |
| TileLang PTO | TileLang PTO 汇总 | 44.243 | 1.06x | 35.929 | 1.568 | 4.242 | 20.849 | 1.960 | 2.388 | 1.727 |

### 第 19 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 39.246 | 1.00x | 35.529 | 22.786 | 2.663 | 8.147 | 0.001 | — | 2.339 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 39.414 | 1.00x | 35.623 | 22.927 | 2.670 | 8.307 | 0.001 | — | 2.319 |
| TileLang Ascend | `tl_mm_18f4130e_kernel` | 38.706 | 1.01x | 35.812 | 1.219 | 4.221 | 15.930 | 0.001 | — | 0.966 |
| TileLang PTO | `tl_mm_4dd1757b_kernel` | 39.041 | 1.01x | 36.028 | 1.441 | 4.246 | 15.106 | 0.001 | — | 0.977 |

### 第 20 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 41.232 | 1.00x | 37.817 | 24.621 | 5.076 | 14.417 | 0.001 | — | 3.975 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 41.130 | 1.00x | 37.805 | 24.740 | 5.074 | 14.518 | 0.001 | — | 3.884 |
| TileLang Ascend | `tl_mm_d0dcf733_kernel` | 39.981 | 1.03x | 37.858 | 0.578 | 5.269 | 27.635 | 0.001 | — | 0.941 |
| TileLang PTO | `tl_mm_99057651_kernel` | 39.957 | 1.03x | 37.835 | 0.583 | 5.237 | 28.243 | 0.001 | — | 1.093 |

## transformer/qwen3-0_6b-prefill-bf16

| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |
| --- | ---: | ---: | ---: |
| Eager | 51 | 197.269 | 1.00x |
| Triton | N/A | N/A | N/A |
| TileLang Ascend | 15 | 83.894 | 2.35x |
| TileLang PTO | 15 | 83.483 | 2.36x |

Triton 诊断失败，未列入分组。

### 第 01 组 · float + square + mean + add + rsqrt + mul + to + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 2.947 |  | — | — | — | 0.220 | 0.296 | 0.269 | 0.877 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.799 |  | — | — | — | 0.227 | 0.359 | 0.075 | 0.989 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.720 |  | — | — | — | 0.937 | 0.192 | 0.229 | 1.961 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.482 |  | — | — | — | 0.139 | 0.116 | 0.147 | 0.726 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.473 |  | — | — | — | 0.136 | 0.117 | 0.087 | 0.603 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.018 |  | — | — | — | 1.787 | 0.344 | 0.252 | 1.261 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.331 |  | — | — | — | 0.239 | 0.348 | 0.305 | 1.286 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.493 |  | — | — | — | 0.811 | 0.235 | 0.581 | 1.559 |
| Eager | 单算子汇总 | 24.263 | 1.00x | — | — | — | 4.496 | 2.006 | 1.946 | 9.262 |
| TileLang Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_d77ae12d_kernel` | 3.825 | 6.34x | — | — | — | 0.675 | 0.965 | 1.147 | 0.913 |
| TileLang PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_0a3fed5c_kernel` | 4.605 | 5.27x | — | — | — | 0.692 | 0.983 | 1.632 | 0.988 |

### 第 02 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 6.964 | 1.00x | 2.006 | 4.785 | 1.242 | 4.161 | 0.001 | — | 1.902 |
| TileLang Ascend | `tl_mm_199fd140_kernel` | 6.069 | 1.15x | 2.183 | 0.632 | 1.889 | 4.177 | 0.001 | — | 0.563 |
| TileLang PTO | `tl_mm_b4b3caac_kernel` | 5.968 | 1.17x | 2.194 | 0.629 | 1.837 | 4.204 | 0.001 | — | 0.506 |

### 第 04 组 · Q 分支 RMSNorm + RoPE

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 2.938 |  | — | — | — | 0.491 | 0.370 | 0.182 | 0.813 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.852 |  | — | — | — | 0.323 | 0.319 | 0.107 | 0.985 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.483 |  | — | — | — | 0.909 | 0.237 | 0.276 | 1.581 |
| Eager | `aclnnAdds_AddAiCore_Add` | 2.094 |  | — | — | — | 0.281 | 0.441 | 0.337 | 0.911 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.743 |  | — | — | — | 0.147 | 0.134 | 0.330 | 0.621 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.644 |  | — | — | — | 2.017 | 0.351 | 0.271 | 1.510 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.127 |  | — | — | — | 0.360 | 0.388 | 0.209 | 1.614 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.028 |  | — | — | — | 0.932 | 0.248 | 0.552 | 1.776 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.946 |  | — | — | — | 0.918 | 0.182 | 0.562 | 1.547 |
| Eager | 单算子汇总 | 28.855 | 1.00x | — | — | — | 6.378 | 2.670 | 2.827 | 11.360 |
| TileLang Ascend | `tl_rmsnorm_rope_c3bb3299_kernel` | 4.780 | 6.04x | — | — | — | 0.475 | 0.426 | 2.571 | 0.560 |
| TileLang PTO | `tl_rmsnorm_rope_e26325f7_kernel` | 4.783 | 6.03x | — | — | — | 0.475 | 0.425 | 2.585 | 0.548 |

### 第 05 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 5.748 | 1.00x | 1.146 | 3.669 | 0.913 | 3.054 | 0.001 | — | 1.820 |
| TileLang Ascend | `tl_mm_85f87b75_kernel` | 4.970 | 1.16x | 1.281 | 0.402 | 1.370 | 3.520 | 0.001 | — | 0.607 |
| TileLang PTO | `tl_mm_f5b87d94_kernel` | 4.367 | 1.32x | 1.332 | 0.403 | 1.422 | 2.864 | 0.001 | — | 0.541 |

### 第 07 组 · K 分支 RMSNorm + RoPE

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 2.841 |  | — | — | — | 0.520 | 0.211 | 0.172 | 1.198 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.589 |  | — | — | — | 0.235 | 0.280 | 0.082 | 1.010 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.018 |  | — | — | — | 0.975 | 0.172 | 0.249 | 1.405 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.835 |  | — | — | — | 0.248 | 0.311 | 0.297 | 0.853 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.931 |  | — | — | — | 0.303 | 0.271 | 0.304 | 0.561 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.299 |  | — | — | — | 2.036 | 0.352 | 0.259 | 1.294 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.389 |  | — | — | — | 0.257 | 0.364 | 0.269 | 1.811 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.270 |  | — | — | — | 0.759 | 0.236 | 0.517 | 1.471 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.401 |  | — | — | — | 0.977 | 0.342 | 0.285 | 1.847 |
| Eager | 单算子汇总 | 26.573 | 1.00x | — | — | — | 6.309 | 2.539 | 2.433 | 11.451 |
| TileLang Ascend | `tl_rmsnorm_rope_abcb6d81_kernel` | 3.827 | 6.94x | — | — | — | 0.244 | 0.430 | 1.601 | 0.557 |
| TileLang PTO | `tl_rmsnorm_rope_6d69f75a_kernel` | 3.895 | 6.82x | — | — | — | 0.234 | 0.436 | 1.620 | 0.531 |

### 第 08 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 5.737 | 1.00x | 1.141 | 3.676 | 0.909 | 3.057 | 0.001 | — | 1.804 |
| TileLang Ascend | `tl_mm_85f87b75_kernel` | 5.059 | 1.13x | 1.300 | 0.271 | 1.337 | 3.716 | 0.001 | — | 0.600 |
| TileLang PTO | `tl_mm_f5b87d94_kernel` | 4.400 | 1.30x | 1.306 | 0.284 | 1.388 | 3.041 | 0.001 | — | 0.609 |

### 第 13 组 · scaled_dot_product_attention + transpose + flatten

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot` | 1.840 |  | — | — | — | 0.157 | 0.257 | 0.201 | 0.584 |
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 14.162 |  | — | — | — | 2.830 | 0.009 | 4.635 | 5.230 |
| Eager | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 9.446 |  | 1.053 | 0.570 | 0.499 | 1.492 | 0.435 | 1.480 | 10.253 |
| Eager | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 5.392 |  | — | — | — | 1.058 | 0.003 | 2.070 | 1.739 |
| Eager | 单算子汇总 | 30.839 | 1.00x | 1.053 | 0.570 | 0.499 | 5.536 | 0.704 | 8.386 | 17.806 |
| TileLang Ascend | `tl_logical_not_07b7d0af_kernel` | 2.228 |  | — | — | — | 0.170 | 0.429 | 0.067 | 0.526 |
| TileLang Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 9.310 |  | 0.992 | 0.531 | 0.470 | 2.016 | 0.779 | 1.300 | 9.896 |
| TileLang Ascend | TileLang Ascend 汇总 | 11.538 | 2.67x | 0.992 | 0.531 | 0.470 | 2.186 | 1.208 | 1.367 | 10.422 |
| TileLang PTO | `tl_logical_not_160190b7_kernel` | 2.170 |  | — | — | — | 0.173 | 0.422 | 0.065 | 0.476 |
| TileLang PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 9.456 |  | 1.013 | 0.542 | 0.481 | 2.083 | 0.793 | 1.426 | 9.688 |
| TileLang PTO | TileLang PTO 汇总 | 11.625 | 2.65x | 1.013 | 0.542 | 0.481 | 2.256 | 1.215 | 1.491 | 10.164 |

### 第 14 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.946 | 1.00x | 2.280 | 2.757 | 1.815 | 5.282 | 0.001 | — | 2.371 |
| TileLang Ascend | `tl_mm_b0e1869d_kernel` | 7.083 | 1.12x | 2.529 | 0.379 | 2.724 | 5.635 | 0.001 | — | 0.809 |
| TileLang PTO | `tl_mm_ff0b3395_kernel` | 7.135 | 1.11x | 2.559 | 0.383 | 2.753 | 5.684 | 0.001 | — | 0.785 |

### 第 15 组 · add + float + square + mean + add + rsqrt + mul + to + mul + add

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.725 |  | — | — | — | 0.852 | 0.634 | 0.385 | 0.940 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 2.843 |  | — | — | — | 0.234 | 0.315 | 0.217 | 1.133 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.481 |  | — | — | — | 0.244 | 0.334 | 0.091 | 0.895 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.679 |  | — | — | — | 0.869 | 0.200 | 0.236 | 1.845 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.513 |  | — | — | — | 0.138 | 0.247 | 0.147 | 0.609 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.449 |  | — | — | — | 0.136 | 0.117 | 0.088 | 0.602 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.027 |  | — | — | — | 1.816 | 0.345 | 0.252 | 1.241 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.128 |  | — | — | — | 0.240 | 0.348 | 0.297 | 0.845 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.423 |  | — | — | — | 0.822 | 0.232 | 0.576 | 1.475 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.726 |  | — | — | — | 0.844 | 0.627 | 0.384 | 0.955 |
| Eager | 单算子汇总 | 28.994 | 1.00x | — | — | — | 6.196 | 3.400 | 2.674 | 10.539 |
| TileLang Ascend | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_b11b56cf_kernel` | 4.014 |  | — | — | — | 0.951 | 0.979 | 1.141 | 0.946 |
| TileLang Ascend | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_2ff50c8d_kernel` | 2.979 |  | — | — | — | 0.672 | 0.505 | 0.469 | 0.629 |
| TileLang Ascend | TileLang Ascend 汇总 | 6.992 | 4.15x | — | — | — | 1.623 | 1.484 | 1.609 | 1.574 |
| TileLang PTO | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_bd116b2d_kernel` | 5.060 |  | — | — | — | 0.992 | 0.985 | 2.070 | 1.049 |
| TileLang PTO | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_9e71afdf_kernel` | 3.035 |  | — | — | — | 0.605 | 0.510 | 0.468 | 0.583 |
| TileLang PTO | TileLang PTO 汇总 | 8.096 | 3.58x | — | — | — | 1.598 | 1.495 | 2.538 | 1.632 |

### 第 16 组 · Linear + silu + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.914 |  | 2.428 | 3.038 | 1.634 | 4.294 | 0.001 | — | 2.009 |
| Eager | `aclnnSilu_SiluAiCore_Swish` | 3.282 |  | — | — | — | 0.453 | 0.332 | 0.541 | 0.732 |
| Eager | `aclnnMul_MulAiCore_Mul` | 2.995 |  | — | — | — | 1.029 | 0.674 | 0.711 | 0.902 |
| Eager | 单算子汇总 | 14.192 | 1.00x | 2.428 | 3.038 | 1.634 | 5.776 | 1.007 | 1.252 | 3.643 |
| TileLang Ascend | `tl_mm_1ce5ad41_kernel` | 6.627 |  | 2.844 | 0.693 | 2.252 | 4.563 | 0.001 | — | 0.589 |
| TileLang Ascend | `tl_cast_cast_neg_exp_add_div_cast_cast_cast_6560235c_kernel` | 4.982 |  | — | — | — | 1.960 | 2.193 | 2.834 | 0.664 |
| TileLang Ascend | TileLang Ascend 汇总 | 11.609 | 1.22x | 2.844 | 0.693 | 2.252 | 6.523 | 2.194 | 2.834 | 1.252 |
| TileLang PTO | `tl_mm_781bfb8b_kernel` | 6.593 |  | 2.855 | 0.697 | 2.226 | 4.646 | 0.001 | — | 0.529 |
| TileLang PTO | `tl_cast_cast_neg_exp_add_div_cast_cast_cast_bb9560d5_kernel` | 4.965 |  | — | — | — | 1.935 | 2.355 | 2.783 | 0.635 |
| TileLang PTO | TileLang PTO 汇总 | 11.559 | 1.23x | 2.855 | 0.697 | 2.226 | 6.581 | 2.356 | 2.783 | 1.164 |

### 第 17 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.451 | 1.00x | 2.430 | 2.957 | 1.638 | 3.869 | 0.001 | — | 1.996 |
| TileLang Ascend | `tl_mm_1ce5ad41_kernel` | 6.409 | 1.16x | 2.983 | 0.799 | 2.499 | 4.254 | 0.001 | — | 0.683 |
| TileLang PTO | `tl_mm_781bfb8b_kernel` | 5.924 | 1.26x | 2.847 | 0.664 | 2.346 | 3.993 | 0.001 | — | 0.613 |

### 第 18 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 9.707 | 1.00x | 3.276 | 2.640 | 2.606 | 7.109 | 0.001 | — | 2.773 |
| TileLang Ascend | `tl_mm_d0f45704_kernel` | 11.733 | 0.83x | 3.899 | 0.515 | 4.015 | 10.142 | 0.001 | — | 0.954 |
| TileLang PTO | `tl_mm_58806232_kernel` | 11.125 | 0.87x | 3.758 | 0.388 | 3.894 | 9.637 | 0.001 | — | 0.781 |
