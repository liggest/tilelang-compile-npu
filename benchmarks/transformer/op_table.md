# 算子分析表格

[常规性能报告](report.md)

总表和分组均取诊断采集的每次 forward 均值。算子个数按 kernel 执行次数统计。组号沿用[详细报告](op_analysis.md)，省略无设备任务的组。

加速比 = 同一测例或组内的 Eager kernel 总耗时 / 该后端 kernel 总耗时。耗时先汇总再取三位小数。

MTE2、MTE3、SCALAR 分别合计 Cube 和 Vector 的同名流水线耗时。— 表示不适用，N/A 表示数据缺失。

## transformer/clip-vit-b32

| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |
| --- | ---: | ---: | ---: |
| Eager | 18 | 110.823 | 1.00x |
| Triton | 15 | 95.010 | 1.17x |
| TileLang Ascend | 9 | 72.637 | 1.53x |
| TileLang PTO | 9 | 72.919 | 1.52x |

### 第 01 组 · layer_norm

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5.330 | 1.00x | — | — | — | 1.027 | 1.663 | 0.429 | 2.749 |
| Triton | `triton_per_fused_native_layer_norm_0` | 2.641 | 2.02x | — | — | — | 0.286 | 0.317 | 0.482 | 0.804 |
| TileLang Ascend | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_51b31d04_kernel` | 2.936 | 1.82x | — | — | — | 0.542 | 0.416 | 0.775 | 0.796 |
| TileLang PTO | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_f793dcf6_kernel` | 2.838 | 1.88x | — | — | — | 0.560 | 0.420 | 0.699 | 0.781 |

### 第 02 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.099 | 1.00x | 4.073 | 5.210 | 0.850 | 2.535 | 0.001 | — | 1.638 |
| Triton | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.093 | 1.00x | 4.072 | 5.208 | 0.850 | 2.557 | 0.001 | — | 1.623 |
| TileLang Ascend | `tl_addmm_2b353518_kernel` | 6.516 | 1.09x | 4.310 | 0.053 | 1.336 | 4.271 | 0.168 | 0.055 | 1.721 |
| TileLang PTO | `tl_addmm_ea7eb78a_kernel` | 6.482 | 1.10x | 4.286 | 0.053 | 1.337 | 4.307 | 0.166 | 0.041 | 1.768 |

### 第 05 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.927 | 1.00x | 4.093 | 5.020 | 0.854 | 2.123 | 0.001 | — | 1.647 |
| Triton | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.976 | 0.99x | 4.106 | 5.039 | 0.857 | 2.144 | 0.001 | — | 1.674 |
| TileLang Ascend | `tl_addmm_2b353518_kernel` | 6.618 | 1.05x | 4.490 | 0.055 | 1.227 | 3.331 | 0.223 | 0.055 | 1.948 |
| TileLang PTO | `tl_addmm_ea7eb78a_kernel` | 6.620 | 1.05x | 4.507 | 0.057 | 1.229 | 3.369 | 0.226 | 0.041 | 1.990 |

### 第 08 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.919 | 1.00x | 4.085 | 5.015 | 0.852 | 2.126 | 0.001 | — | 1.646 |
| Triton | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.989 | 0.99x | 4.109 | 5.053 | 0.857 | 2.150 | 0.001 | — | 1.672 |
| TileLang Ascend | `tl_addmm_2b353518_kernel` | 6.697 | 1.03x | 4.504 | 0.056 | 1.225 | 3.327 | 0.225 | 0.055 | 2.035 |
| TileLang PTO | `tl_addmm_ea7eb78a_kernel` | 6.599 | 1.05x | 4.475 | 0.056 | 1.214 | 3.319 | 0.224 | 0.041 | 2.030 |

### 第 11 组 · scaled_dot_product_attention + transpose + reshape

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 11.787 |  | — | — | — | 2.947 | 0.010 | 2.102 | 5.696 |
| Eager | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 6.216 |  | 1.375 | 0.145 | 0.211 | 0.788 | 0.532 | 0.272 | 6.704 |
| Eager | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 4.382 |  | — | — | — | 1.097 | 0.003 | 0.959 | 1.833 |
| Eager | 单算子汇总 | 22.385 | 1.00x | 1.375 | 0.145 | 0.211 | 4.832 | 0.545 | 3.334 | 14.233 |
| Triton | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 11.338 |  | — | — | — | 3.037 | 0.010 | 2.095 | 5.327 |
| Triton | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 6.384 |  | 1.392 | 0.147 | 0.214 | 0.812 | 0.522 | 0.272 | 6.950 |
| Triton | `triton_poi_fused_clone_transpose_1` | 1.856 |  | — | — | — | 0.248 | 0.199 | 0.078 | 0.699 |
| Triton | Triton 汇总 | 19.578 | 1.14x | 1.392 | 0.147 | 0.214 | 4.097 | 0.731 | 2.445 | 12.976 |
| TileLang Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 6.438 | 3.48x | 1.399 | 0.148 | 0.215 | 0.727 | 0.516 | 0.272 | 6.955 |
| TileLang PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 6.390 | 3.50x | 1.390 | 0.147 | 0.214 | 0.735 | 0.506 | 0.272 | 6.872 |

### 第 12 组 · Linear + add + layer_norm + Linear + add

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.076 |  | 4.066 | 5.193 | 0.848 | 2.541 | 0.001 | — | 1.622 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.725 |  | — | — | — | 0.823 | 0.615 | 0.093 | 0.966 |
| Eager | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5.484 |  | — | — | — | 1.046 | 1.902 | 0.543 | 2.389 |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 18.372 |  | 15.367 | 16.403 | 3.267 | 11.909 | 0.001 | — | 2.886 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.336 |  | — | — | — | 0.685 | 0.542 | 0.107 | 1.119 |
| Eager | 单算子汇总 | 35.992 | 1.00x | 19.433 | 21.596 | 4.115 | 17.004 | 3.061 | 0.743 | 8.982 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 7.100 |  | 4.089 | 5.170 | 0.850 | 2.487 | 0.001 | — | 1.621 |
| Triton | `triton_per_fused_addmm_native_layer_norm_2` | 2.842 |  | — | — | — | 0.529 | 0.318 | 0.510 | 0.845 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 18.217 |  | 15.386 | 16.355 | 3.268 | 11.045 | 0.001 | — | 2.796 |
| Triton | `triton_poi_fused_addmm_4` | 2.901 |  | — | — | — | 0.713 | 0.261 | 0.203 | 1.271 |
| Triton | Triton 汇总 | 31.061 | 1.16x | 19.475 | 21.525 | 4.117 | 14.773 | 0.581 | 0.713 | 6.533 |
| TileLang Ascend | `tl_mm_479823d7_kernel` | 5.861 |  | 4.107 | 0.156 | 1.186 | 3.859 | 0.001 | — | 0.596 |
| TileLang Ascend | `tl_add_add_sum_div_add_add_sub_square_sum_a_98a2b272_kernel` | 2.988 |  | — | — | — | 0.666 | 0.430 | 0.778 | 0.735 |
| TileLang Ascend | `tl_mm_add_add_add_add_db5af180_kernel` | 17.712 |  | 15.757 | 0.049 | 4.287 | 14.299 | 0.228 | 0.073 | 2.263 |
| TileLang Ascend | TileLang Ascend 汇总 | 26.562 | 1.36x | 19.865 | 0.205 | 5.473 | 18.824 | 0.660 | 0.851 | 3.594 |
| TileLang PTO | `tl_mm_db013bbf_kernel` | 5.850 |  | 4.105 | 0.156 | 1.190 | 3.864 | 0.001 | — | 0.608 |
| TileLang PTO | `tl_add_add_sum_div_add_add_sub_square_sum_a_8917ced8_kernel` | 3.009 |  | — | — | — | 0.697 | 0.436 | 0.728 | 0.787 |
| TileLang PTO | `tl_mm_add_add_add_add_a4b28b92_kernel` | 17.853 |  | 15.860 | 0.050 | 4.288 | 14.072 | 0.225 | 0.059 | 2.629 |
| TileLang PTO | TileLang PTO 汇总 | 26.712 | 1.35x | 19.964 | 0.206 | 5.478 | 18.633 | 0.663 | 0.787 | 4.024 |

### 第 13 组 · Linear + mul + Sigmoid + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 17.667 |  | 13.495 | 11.517 | 1.601 | 3.708 | 0.001 | — | 2.279 |
| Eager | `aclnnMuls_MulAiCore_Mul` | 2.981 |  | — | — | — | 0.806 | 0.638 | 0.474 | 1.109 |
| Eager | `aclnnSigmoid_SigmoidAiCore_Sigmoid` | 3.240 |  | — | — | — | 0.954 | 0.207 | 0.259 | 1.245 |
| Eager | `aclnnMul_MulAiCore_Mul` | 2.283 |  | — | — | — | 0.710 | 0.370 | 0.196 | 1.131 |
| Eager | 单算子汇总 | 26.171 | 1.00x | 13.495 | 11.517 | 1.601 | 6.178 | 1.216 | 0.929 | 5.764 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 17.607 |  | 13.503 | 11.565 | 1.592 | 3.679 | 0.001 | — | 2.212 |
| Triton | `triton_poi_fused_addmm_mul_sigmoid_view_3` | 3.065 |  | — | — | — | 0.685 | 0.275 | 0.355 | 1.021 |
| Triton | Triton 汇总 | 20.672 | 1.27x | 13.503 | 11.565 | 1.592 | 4.364 | 0.276 | 0.355 | 3.233 |
| TileLang Ascend | `tl_mm_add_add_mul_sigmoid_mul_3a75ce6d_kernel` | 16.869 | 1.55x | 13.951 | 0.103 | 1.739 | 7.101 | 0.324 | 0.810 | 1.708 |
| TileLang PTO | `tl_mm_add_add_mul_sigmoid_mul_a7839f45_kernel` | 17.278 | 1.51x | 14.163 | 0.105 | 1.768 | 6.993 | 0.325 | 0.840 | 2.264 |

## transformer/qwen3-0_6b-prefill

| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |
| --- | ---: | ---: | ---: |
| Eager | 43 | 343.688 | 1.00x |
| Triton | 21 | 276.391 | 1.24x |
| TileLang Ascend | 13 | 240.549 | 1.43x |
| TileLang PTO | 13 | 246.065 | 1.40x |

### 第 02 组 · square + mean + add + rsqrt + mul + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.500 |  | — | — | — | 0.248 | 0.348 | 0.082 | 1.095 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.686 |  | — | — | — | 0.925 | 0.197 | 0.226 | 1.921 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.304 |  | — | — | — | 0.116 | 0.090 | 0.135 | 0.616 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.411 |  | — | — | — | 0.110 | 0.088 | 0.117 | 0.588 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.037 |  | — | — | — | 1.784 | 0.343 | 0.251 | 1.255 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.359 |  | — | — | — | 1.010 | 0.290 | 0.424 | 1.421 |
| Eager | 单算子汇总 | 17.298 | 1.00x | — | — | — | 4.194 | 1.356 | 1.236 | 6.896 |
| Triton | `triton_per_fused_add_mean_mul_pow_rsqrt_0` | 2.632 | 6.57x | — | — | — | 0.365 | 0.297 | 0.350 | 0.795 |
| TileLang Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_a9e829fa_kernel` | 3.937 | 4.39x | — | — | — | 0.668 | 1.050 | 0.907 | 0.571 |
| TileLang PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_aee30219_kernel` | 5.036 | 3.43x | — | — | — | 0.638 | 0.914 | 1.465 | 0.573 |

### 第 04 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 29.129 | 1.00x | 25.476 | 16.496 | 2.346 | 8.133 | 0.001 | — | 2.345 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 29.238 | 1.00x | 25.554 | 16.607 | 2.353 | 7.975 | 0.001 | — | 2.326 |
| TileLang Ascend | `tl_mm_977d9a89_kernel` | 28.395 | 1.03x | 25.487 | 1.048 | 3.640 | 16.360 | 0.001 | — | 0.944 |
| TileLang PTO | `tl_mm_03450305_kernel` | 28.346 | 1.03x | 25.454 | 1.042 | 3.636 | 16.615 | 0.001 | — | 1.249 |

### 第 05 组 · view + square + mean + add + rsqrt + mul + mul + npu_rotary_mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 3.023 |  | — | — | — | 0.591 | 0.469 | 0.112 | 1.405 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.518 |  | — | — | — | 0.947 | 0.226 | 0.262 | 1.716 |
| Eager | `aclnnAdds_AddAiCore_Add` | 2.047 |  | — | — | — | 0.246 | 0.490 | 0.321 | 0.865 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 2.115 |  | — | — | — | 0.162 | 0.131 | 0.410 | 0.639 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.538 |  | — | — | — | 1.988 | 0.348 | 0.270 | 1.430 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.941 |  | — | — | — | 1.746 | 0.469 | 0.272 | 1.362 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 5.070 |  | — | — | — | 1.059 | 0.449 | 0.486 | 1.867 |
| Eager | 单算子汇总 | 24.250 | 1.00x | — | — | — | 6.739 | 2.583 | 2.133 | 9.284 |
| Triton | `triton_per_fused_add_mean_mul_npu_rotary_mul_p_1` | 3.528 |  | — | — | — | 0.654 | 0.443 | 0.669 | 0.840 |
| Triton | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.132 |  | — | — | — | 1.151 | 0.394 | 0.354 | 1.821 |
| Triton | Triton 汇总 | 7.660 | 3.17x | — | — | — | 1.805 | 0.838 | 1.023 | 2.661 |
| TileLang Ascend | `tl_rmsnorm_rope_5057d266_kernel` | 4.374 | 5.54x | — | — | — | 0.654 | 0.469 | 1.961 | 0.508 |
| TileLang PTO | `tl_rmsnorm_rope_385972e0_kernel` | 4.946 | 4.90x | — | — | — | 0.658 | 0.455 | 2.077 | 0.601 |

### 第 08 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 16.725 | 1.00x | 13.134 | 8.467 | 1.750 | 5.154 | 0.001 | — | 2.147 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 16.611 | 1.01x | 13.121 | 8.462 | 1.748 | 4.814 | 0.001 | — | 2.185 |
| TileLang Ascend | `tl_mm_77b52018_kernel` | 14.972 | 1.12x | 13.067 | 0.555 | 1.877 | 6.281 | 0.001 | — | 0.580 |
| TileLang PTO | `tl_mm_f9a2fe57_kernel` | 15.088 | 1.11x | 13.102 | 0.557 | 1.888 | 5.480 | 0.001 | — | 0.726 |

### 第 09 组 · view + square + mean + add + rsqrt + mul + mul + npu_rotary_mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.756 |  | — | — | — | 0.558 | 0.310 | 0.080 | 1.247 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 2.912 |  | — | — | — | 1.009 | 0.166 | 0.250 | 1.474 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.711 |  | — | — | — | 0.258 | 0.364 | 0.259 | 0.824 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.795 |  | — | — | — | 0.316 | 0.269 | 0.306 | 0.557 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.976 |  | — | — | — | 2.064 | 0.346 | 0.258 | 1.283 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.657 |  | — | — | — | 1.643 | 0.456 | 0.258 | 1.230 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.658 |  | — | — | — | 1.016 | 0.367 | 0.208 | 2.127 |
| Eager | 单算子汇总 | 20.466 | 1.00x | — | — | — | 6.864 | 2.279 | 1.619 | 8.741 |
| Triton | `triton_per_fused_add_mean_mul_npu_rotary_mul_p_2` | 3.123 |  | — | — | — | 0.528 | 0.336 | 0.403 | 0.893 |
| Triton | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.556 |  | — | — | — | 0.983 | 0.382 | 0.212 | 2.035 |
| Triton | Triton 汇总 | 6.679 | 3.06x | — | — | — | 1.511 | 0.718 | 0.615 | 2.928 |
| TileLang Ascend | `tl_rmsnorm_rope_09054631_kernel` | 3.526 | 5.80x | — | — | — | 0.323 | 0.450 | 1.276 | 0.550 |
| TileLang PTO | `tl_rmsnorm_rope_98c6a5f0_kernel` | 4.095 | 5.00x | — | — | — | 0.334 | 0.442 | 1.375 | 0.681 |

### 第 12 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 16.865 | 1.00x | 13.192 | 8.497 | 1.757 | 5.155 | 0.001 | — | 2.212 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 16.740 | 1.01x | 13.172 | 8.574 | 1.755 | 4.872 | 0.001 | — | 2.195 |
| TileLang Ascend | `tl_mm_77b52018_kernel` | 15.314 | 1.10x | 13.299 | 0.601 | 1.917 | 6.574 | 0.001 | — | 0.749 |
| TileLang PTO | `tl_mm_f9a2fe57_kernel` | 14.980 | 1.13x | 13.119 | 0.474 | 1.882 | 7.255 | 0.001 | — | 0.682 |

### 第 13 组 · view + transpose + transpose + transpose + scaled_dot_product_attention + transpose + flatten

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot` | 2.182 |  | — | — | — | 0.170 | 0.268 | 0.213 | 0.648 |
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 13.845 |  | — | — | — | 2.729 | 0.009 | 4.156 | 5.000 |
| Eager | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 17.868 |  | 10.789 | 0.403 | 0.805 | 2.016 | 0.760 | 0.958 | 8.363 |
| Eager | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 5.252 |  | — | — | — | 0.818 | 0.003 | 1.989 | 1.888 |
| Eager | 单算子汇总 | 39.147 | 1.00x | 10.789 | 0.403 | 0.805 | 5.733 | 1.040 | 7.317 | 15.900 |
| Triton | `triton_poi_fused_logical_not_npu_fusion_attent_3` | 2.357 |  | — | — | — | 0.248 | 0.512 | 0.125 | 0.908 |
| Triton | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 13.661 |  | — | — | — | 2.954 | 0.009 | 4.509 | 5.075 |
| Triton | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 18.143 |  | 10.975 | 0.409 | 0.819 | 2.047 | 0.883 | 0.933 | 8.603 |
| Triton | `triton_poi_fused_clone_transpose_4` | 2.780 |  | — | — | — | 0.510 | 0.682 | 0.000 | 0.982 |
| Triton | Triton 汇总 | 36.941 | 1.06x | 10.975 | 0.409 | 0.819 | 5.759 | 2.085 | 5.567 | 15.568 |
| TileLang Ascend | `tl_logical_not_07b7d0af_kernel` | 2.088 |  | — | — | — | 0.170 | 0.429 | 0.059 | 0.469 |
| TileLang Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 18.706 |  | 10.898 | 0.407 | 0.798 | 2.738 | 0.860 | 0.930 | 8.808 |
| TileLang Ascend | TileLang Ascend 汇总 | 20.794 | 1.88x | 10.898 | 0.407 | 0.798 | 2.908 | 1.289 | 0.989 | 9.277 |
| TileLang PTO | `tl_logical_not_160190b7_kernel` | 2.565 |  | — | — | — | 0.175 | 0.437 | 0.060 | 0.562 |
| TileLang PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 18.543 |  | 10.779 | 0.402 | 0.789 | 2.786 | 0.870 | 0.982 | 8.252 |
| TileLang PTO | TileLang PTO 汇总 | 21.108 | 1.85x | 10.779 | 0.402 | 0.789 | 2.961 | 1.307 | 1.043 | 8.814 |

### 第 14 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 29.146 | 1.00x | 25.433 | 16.651 | 3.408 | 10.049 | 0.001 | — | 3.022 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 29.237 | 1.00x | 25.486 | 16.687 | 3.415 | 9.942 | 0.001 | — | 3.066 |
| TileLang Ascend | `tl_mm_20367e4f_kernel` | 27.558 | 1.06x | 25.524 | 0.543 | 3.558 | 13.830 | 0.001 | — | 0.947 |
| TileLang PTO | `tl_mm_515a7b0c_kernel` | 27.530 | 1.06x | 25.556 | 0.540 | 3.556 | 13.875 | 0.001 | — | 0.827 |

### 第 15 组 · add + square + mean + add + rsqrt + mul + mul + Linear + add

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.798 |  | — | — | — | 0.937 | 0.655 | 0.156 | 0.757 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.723 |  | — | — | — | 0.252 | 0.353 | 0.082 | 1.295 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.575 |  | — | — | — | 1.036 | 0.207 | 0.237 | 1.815 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.485 |  | — | — | — | 0.112 | 0.223 | 0.131 | 0.676 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.446 |  | — | — | — | 0.109 | 0.088 | 0.117 | 0.621 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.017 |  | — | — | — | 1.779 | 0.342 | 0.251 | 1.246 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.463 |  | — | — | — | 0.997 | 0.412 | 0.425 | 1.412 |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 41.209 |  | 37.846 | 24.632 | 5.080 | 14.296 | 0.001 | — | 3.959 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.717 |  | — | — | — | 0.822 | 0.631 | 0.156 | 0.842 |
| Eager | 单算子汇总 | 64.434 | 1.00x | 37.846 | 24.632 | 5.080 | 20.341 | 2.912 | 1.555 | 12.623 |
| Triton | `triton_per_fused_add_mean_mul_pow_rsqrt_5` | 3.204 |  | — | — | — | 0.639 | 0.355 | 0.443 | 0.879 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 41.142 |  | 37.849 | 24.728 | 5.080 | 14.103 | 0.001 | — | 3.890 |
| Triton | `triton_poi_fused_7` | 3.427 |  | — | — | — | 1.095 | 0.577 | 0.166 | 1.232 |
| Triton | Triton 汇总 | 47.773 | 1.35x | 37.849 | 24.728 | 5.080 | 15.837 | 0.932 | 0.609 | 6.001 |
| TileLang Ascend | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_66060d4c_kernel` | 3.895 |  | — | — | — | 0.881 | 1.085 | 0.818 | 0.664 |
| TileLang Ascend | `tl_mm_add_add_b0ab0422_kernel` | 40.123 |  | 38.302 | 0.092 | 5.277 | 21.695 | 0.390 | 0.133 | 10.455 |
| TileLang Ascend | TileLang Ascend 汇总 | 44.018 | 1.46x | 38.302 | 0.092 | 5.277 | 22.576 | 1.475 | 0.951 | 11.119 |
| TileLang PTO | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_0a66146d_kernel` | 5.085 |  | — | — | — | 0.847 | 0.982 | 1.386 | 0.712 |
| TileLang PTO | `tl_mm_add_add_0cdfcd33_kernel` | 40.591 |  | 38.441 | 0.093 | 5.291 | 20.948 | 0.376 | 0.500 | 10.812 |
| TileLang PTO | TileLang PTO 汇总 | 45.675 | 1.41x | 38.441 | 0.093 | 5.291 | 21.795 | 1.358 | 1.886 | 11.525 |

### 第 18 组 · Linear + silu + Linear + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 39.223 |  | 35.411 | 22.726 | 2.654 | 8.989 | 0.001 | — | 2.346 |
| Eager | `aclnnSilu_SiluAiCore_Swish` | 3.904 |  | — | — | — | 0.696 | 0.320 | 0.462 | 0.693 |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 39.233 |  | 35.553 | 22.803 | 2.665 | 7.958 | 0.001 | — | 2.313 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.868 |  | — | — | — | 1.749 | 0.926 | 0.373 | 0.824 |
| Eager | 单算子汇总 | 86.228 | 1.00x | 70.964 | 45.528 | 5.319 | 19.392 | 1.248 | 0.835 | 6.175 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 39.505 |  | 35.418 | 23.047 | 2.655 | 8.784 | 0.001 | — | 2.347 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 39.283 |  | 35.540 | 22.800 | 2.664 | 8.381 | 0.001 | — | 2.348 |
| Triton | `triton_poi_fused_matmul_silu_6` | 4.092 |  | — | — | — | 1.274 | 0.496 | 0.570 | 0.852 |
| Triton | Triton 汇总 | 82.881 | 1.04x | 70.958 | 45.847 | 5.319 | 18.439 | 0.498 | 0.570 | 5.547 |
| TileLang Ascend | `tl_mm_18f4130e_kernel` | 38.682 |  | 35.854 | 0.997 | 4.227 | 20.469 | 0.001 | — | 0.942 |
| TileLang Ascend | `tl_mm_neg_exp_add_div_mul_c4f1ecd5_kernel` | 38.980 |  | 36.049 | 0.223 | 4.255 | 15.189 | 0.674 | 1.701 | 11.078 |
| TileLang Ascend | TileLang Ascend 汇总 | 77.662 | 1.11x | 71.903 | 1.220 | 8.481 | 35.658 | 0.675 | 1.701 | 12.020 |
| TileLang PTO | `tl_mm_4dd1757b_kernel` | 38.198 |  | 35.606 | 0.828 | 4.204 | 17.617 | 0.001 | — | 0.844 |
| TileLang PTO | `tl_mm_neg_exp_add_div_mul_e9c6aa67_kernel` | 41.062 |  | 35.745 | 0.228 | 4.216 | 14.454 | 0.487 | 1.727 | 25.252 |
| TileLang PTO | TileLang PTO 汇总 | 79.260 | 1.09x | 71.351 | 1.056 | 8.420 | 32.071 | 0.488 | 1.727 | 26.096 |

## transformer/qwen3-0_6b-prefill-bf16

| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |
| --- | ---: | ---: | ---: |
| Eager | 51 | 193.897 | 1.00x |
| Triton | N/A | N/A | N/A |
| TileLang Ascend | 13 | 74.397 | 2.61x |
| TileLang PTO | 13 | 77.498 | 2.50x |

Triton 诊断失败，未列入分组。

### 第 01 组 · float + square + mean + add + rsqrt + mul + to + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.123 |  | — | — | — | 0.214 | 0.289 | 0.276 | 0.960 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.713 |  | — | — | — | 0.227 | 0.361 | 0.076 | 0.847 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.466 |  | — | — | — | 0.857 | 0.188 | 0.226 | 1.873 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.388 |  | — | — | — | 0.119 | 0.086 | 0.142 | 0.636 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.462 |  | — | — | — | 0.111 | 0.085 | 0.106 | 0.604 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.957 |  | — | — | — | 1.780 | 0.338 | 0.249 | 1.221 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.244 |  | — | — | — | 0.244 | 0.352 | 0.388 | 0.986 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.401 |  | — | — | — | 0.815 | 0.233 | 0.574 | 1.495 |
| Eager | 单算子汇总 | 23.755 | 1.00x | — | — | — | 4.368 | 1.934 | 2.037 | 8.621 |
| TileLang Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_d77ae12d_kernel` | 4.013 | 5.92x | — | — | — | 0.806 | 0.979 | 1.230 | 0.917 |
| TileLang PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_0a3fed5c_kernel` | 4.675 | 5.08x | — | — | — | 0.690 | 0.980 | 1.519 | 1.017 |

### 第 02 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 6.687 | 1.00x | 1.977 | 4.539 | 1.225 | 3.932 | 0.001 | — | 1.884 |
| TileLang Ascend | `tl_mm_199fd140_kernel` | 6.618 | 1.01x | 2.346 | 0.823 | 1.992 | 4.481 | 0.001 | — | 0.611 |
| TileLang PTO | `tl_mm_b4b3caac_kernel` | 6.072 | 1.10x | 2.198 | 0.589 | 1.840 | 4.381 | 0.001 | — | 0.585 |

### 第 04 组 · float + square + mean + add + rsqrt + mul + to + mul + npu_rotary_mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 2.990 |  | — | — | — | 0.461 | 0.387 | 0.168 | 0.891 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.755 |  | — | — | — | 0.327 | 0.322 | 0.107 | 0.836 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.328 |  | — | — | — | 0.963 | 0.169 | 0.283 | 1.534 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.958 |  | — | — | — | 0.254 | 0.341 | 0.342 | 0.815 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.752 |  | — | — | — | 0.157 | 0.119 | 0.328 | 0.617 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.472 |  | — | — | — | 1.953 | 0.348 | 0.269 | 1.431 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 2.928 |  | — | — | — | 0.379 | 0.396 | 0.266 | 1.246 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.934 |  | — | — | — | 0.888 | 0.250 | 0.554 | 1.740 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.098 |  | — | — | — | 0.939 | 0.262 | 0.563 | 1.553 |
| Eager | 单算子汇总 | 28.215 | 1.00x | — | — | — | 6.321 | 2.595 | 2.881 | 10.665 |
| TileLang Ascend | `tl_rmsnorm_rope_c3bb3299_kernel` | 4.809 | 5.87x | — | — | — | 0.541 | 0.414 | 2.566 | 0.530 |
| TileLang PTO | `tl_rmsnorm_rope_e26325f7_kernel` | 4.802 | 5.88x | — | — | — | 0.461 | 0.420 | 2.597 | 0.520 |

### 第 05 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 5.518 | 1.00x | 1.151 | 3.436 | 0.917 | 2.815 | 0.001 | — | 1.840 |
| TileLang Ascend | `tl_mm_d2ff12cf_kernel` | 4.191 | 1.32x | 1.376 | 0.400 | 1.545 | 2.720 | 0.001 | — | 0.531 |
| TileLang PTO | `tl_mm_5f801acc_kernel` | 4.289 | 1.29x | 1.418 | 0.415 | 1.583 | 2.741 | 0.001 | — | 0.553 |

### 第 07 组 · float + square + mean + add + rsqrt + mul + to + mul + npu_rotary_mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 2.936 |  | — | — | — | 0.501 | 0.202 | 0.195 | 1.234 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.471 |  | — | — | — | 0.238 | 0.280 | 0.085 | 0.841 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.059 |  | — | — | — | 0.970 | 0.227 | 0.246 | 1.381 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.825 |  | — | — | — | 0.240 | 0.449 | 0.301 | 0.752 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.944 |  | — | — | — | 0.315 | 0.261 | 0.303 | 0.547 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.245 |  | — | — | — | 1.984 | 0.346 | 0.257 | 1.293 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.138 |  | — | — | — | 0.262 | 0.369 | 0.318 | 1.418 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.235 |  | — | — | — | 0.755 | 0.235 | 0.514 | 1.455 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.357 |  | — | — | — | 0.969 | 0.344 | 0.287 | 1.813 |
| Eager | 单算子汇总 | 26.209 | 1.00x | — | — | — | 6.233 | 2.712 | 2.505 | 10.734 |
| TileLang Ascend | `tl_rmsnorm_rope_abcb6d81_kernel` | 3.860 | 6.79x | — | — | — | 0.283 | 0.440 | 1.607 | 0.526 |
| TileLang PTO | `tl_rmsnorm_rope_6d69f75a_kernel` | 3.837 | 6.83x | — | — | — | 0.232 | 0.434 | 1.612 | 0.559 |

### 第 08 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 5.483 | 1.00x | 1.146 | 3.449 | 0.913 | 2.830 | 0.001 | — | 1.794 |
| TileLang Ascend | `tl_mm_d2ff12cf_kernel` | 4.187 | 1.31x | 1.414 | 0.290 | 1.588 | 2.838 | 0.001 | — | 0.624 |
| TileLang PTO | `tl_mm_5f801acc_kernel` | 4.129 | 1.33x | 1.394 | 0.290 | 1.557 | 2.798 | 0.001 | — | 0.640 |

### 第 13 组 · scaled_dot_product_attention + transpose + flatten

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot` | 1.875 |  | — | — | — | 0.151 | 0.305 | 0.196 | 0.584 |
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 13.922 |  | — | — | — | 2.829 | 0.009 | 4.488 | 5.190 |
| Eager | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 9.013 |  | 1.009 | 0.546 | 0.479 | 1.496 | 0.435 | 1.480 | 9.916 |
| Eager | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 5.334 |  | — | — | — | 0.908 | 0.003 | 2.050 | 1.866 |
| Eager | 单算子汇总 | 30.144 | 1.00x | 1.009 | 0.546 | 0.479 | 5.384 | 0.752 | 8.214 | 17.557 |
| TileLang Ascend | `tl_logical_not_07b7d0af_kernel` | 2.483 |  | — | — | — | 0.384 | 0.458 | 0.068 | 0.513 |
| TileLang Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 9.265 |  | 0.998 | 0.533 | 0.473 | 2.087 | 0.703 | 1.378 | 9.672 |
| TileLang Ascend | TileLang Ascend 汇总 | 11.748 | 2.57x | 0.998 | 0.533 | 0.473 | 2.471 | 1.161 | 1.446 | 10.184 |
| TileLang PTO | `tl_logical_not_160190b7_kernel` | 2.197 |  | — | — | — | 0.165 | 0.410 | 0.123 | 0.511 |
| TileLang PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 9.730 |  | 1.030 | 0.551 | 0.489 | 2.070 | 0.769 | 1.424 | 10.033 |
| TileLang PTO | TileLang PTO 汇总 | 11.927 | 2.53x | 1.030 | 0.551 | 0.489 | 2.235 | 1.179 | 1.547 | 10.544 |

### 第 14 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.511 | 1.00x | 2.236 | 2.635 | 1.779 | 4.944 | 0.001 | — | 2.288 |
| TileLang Ascend | `tl_mm_55f482e6_kernel` | 6.081 | 1.24x | 2.672 | 0.389 | 2.950 | 4.531 | 0.001 | — | 0.858 |
| TileLang PTO | `tl_mm_4067444b_kernel` | 6.186 | 1.21x | 2.676 | 0.384 | 2.982 | 4.677 | 0.001 | — | 0.898 |

### 第 15 组 · add + float + square + mean + add + rsqrt + mul + to + mul + Linear + add

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.721 |  | — | — | — | 0.829 | 0.626 | 0.379 | 0.979 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.057 |  | — | — | — | 0.232 | 0.401 | 0.197 | 1.318 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.474 |  | — | — | — | 0.246 | 0.329 | 0.085 | 0.909 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.785 |  | — | — | — | 0.945 | 0.180 | 0.229 | 1.845 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.499 |  | — | — | — | 0.124 | 0.101 | 0.140 | 0.734 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.443 |  | — | — | — | 0.121 | 0.101 | 0.096 | 0.587 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.988 |  | — | — | — | 1.791 | 0.341 | 0.250 | 1.237 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.288 |  | — | — | — | 0.237 | 0.346 | 0.309 | 0.923 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.518 |  | — | — | — | 0.829 | 0.237 | 0.581 | 1.571 |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 9.255 |  | 3.294 | 2.480 | 2.621 | 6.639 | 0.001 | — | 2.818 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.723 |  | — | — | — | 0.834 | 0.631 | 0.390 | 0.971 |
| Eager | 单算子汇总 | 38.751 | 1.00x | 3.294 | 2.480 | 2.621 | 12.828 | 3.295 | 2.657 | 13.889 |
| TileLang Ascend | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_b11b56cf_kernel` | 4.155 |  | — | — | — | 1.026 | 0.985 | 1.211 | 0.934 |
| TileLang Ascend | `tl_mm_cast_cast_cast_cast_add_cast_cast_cas_6e192ca6_kernel` | 8.933 |  | 4.082 | 0.105 | 4.479 | 7.534 | 0.295 | 0.236 | 5.544 |
| TileLang Ascend | TileLang Ascend 汇总 | 13.088 | 2.96x | 4.082 | 0.105 | 4.479 | 8.560 | 1.280 | 1.447 | 6.478 |
| TileLang PTO | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_bd116b2d_kernel` | 5.318 |  | — | — | — | 0.957 | 0.994 | 2.163 | 1.068 |
| TileLang PTO | `tl_mm_cast_cast_cast_cast_add_cast_cast_cas_427a7ebc_kernel` | 10.400 |  | 3.985 | 0.107 | 4.449 | 6.681 | 0.240 | 0.502 | 6.929 |
| TileLang PTO | TileLang PTO 汇总 | 15.718 | 2.47x | 3.985 | 0.107 | 4.449 | 7.638 | 1.234 | 2.665 | 7.996 |

### 第 16 组 · Linear + silu + Linear + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.927 |  | 2.466 | 3.023 | 1.659 | 4.247 | 0.001 | — | 2.102 |
| Eager | `aclnnSilu_SiluAiCore_Swish` | 3.396 |  | — | — | — | 0.468 | 0.338 | 0.552 | 0.897 |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.469 |  | 2.440 | 2.975 | 1.645 | 3.911 | 0.001 | — | 2.002 |
| Eager | `aclnnMul_MulAiCore_Mul` | 2.832 |  | — | — | — | 1.055 | 0.631 | 0.726 | 0.739 |
| Eager | 单算子汇总 | 21.623 | 1.00x | 4.906 | 5.998 | 3.303 | 9.682 | 0.971 | 1.278 | 5.740 |
| TileLang Ascend | `tl_mm_1ce5ad41_kernel` | 6.635 |  | 2.859 | 0.700 | 2.227 | 4.577 | 0.001 | — | 0.576 |
| TileLang Ascend | `tl_mm_cast_cast_neg_exp_add_div_cast_cast_c_2e6c809e_kernel` | 9.168 |  | 3.481 | 0.230 | 3.499 | 6.800 | 0.401 | 1.864 | 1.407 |
| TileLang Ascend | TileLang Ascend 汇总 | 15.803 | 1.37x | 6.340 | 0.930 | 5.726 | 11.377 | 0.402 | 1.864 | 1.984 |
| TileLang PTO | `tl_mm_781bfb8b_kernel` | 6.578 |  | 2.845 | 0.703 | 2.226 | 4.606 | 0.001 | — | 0.518 |
| TileLang PTO | `tl_mm_cast_cast_neg_exp_add_div_cast_cast_c_9065795a_kernel` | 9.287 |  | 3.529 | 0.235 | 3.589 | 6.768 | 0.410 | 1.843 | 1.543 |
| TileLang PTO | TileLang PTO 汇总 | 15.865 | 1.36x | 6.373 | 0.938 | 5.815 | 11.374 | 0.411 | 1.843 | 2.062 |
