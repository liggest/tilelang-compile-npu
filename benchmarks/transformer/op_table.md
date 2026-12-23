# 算子分析表格

总表和分组均取诊断采集的每次 forward 均值。算子个数按 kernel 执行次数统计。组号沿用[详细报告](op_analysis.md)，省略无设备任务的组。

加速比 = 同一测例或组内的 Eager kernel 总耗时 / 该后端 kernel 总耗时。耗时先汇总再取三位小数。

MTE2、MTE3、SCALAR 分别合计 Cube 和 Vector 的同名流水线耗时。— 表示不适用，N/A 表示数据缺失。

## transformer/clip-vit-b32

| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |
| --- | ---: | ---: | ---: |
| Eager | 18 | 121.348 | 1.00x |
| Triton | 15 | 105.286 | 1.15x |
| TileLang Ascend | 11 | 90.084 | 1.35x |
| TileLang PTO | 11 | 89.720 | 1.35x |

### 第 01 组 · layer_norm

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5.721 | 1.00x | — | — | — | 0.972 | 1.741 | 0.437 | 3.230 |
| Triton | `triton_per_fused_native_layer_norm_0` | 3.005 | 1.90x | — | — | — | 0.301 | 0.320 | 0.468 | 1.118 |
| TileLang Ascend | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_51b31d04_kernel` | 2.974 | 1.92x | — | — | — | 0.543 | 0.442 | 0.785 | 0.752 |
| TileLang PTO | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_f793dcf6_kernel` | 2.894 | 1.98x | — | — | — | 0.556 | 0.435 | 0.750 | 0.721 |

### 第 02 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.424 | 1.00x | 4.074 | 5.233 | 0.850 | 2.536 | 0.001 | — | 1.948 |
| Triton | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.472 | 0.99x | 4.101 | 5.251 | 0.856 | 2.504 | 0.001 | — | 1.966 |
| TileLang Ascend | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.484 | 0.99x | 4.063 | 5.287 | 0.848 | 2.723 | 0.001 | — | 1.962 |
| TileLang PTO | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.511 | 0.99x | 4.062 | 5.269 | 0.848 | 2.704 | 0.001 | — | 2.003 |

### 第 05 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.252 | 1.00x | 4.098 | 5.042 | 0.855 | 2.094 | 0.001 | — | 1.959 |
| Triton | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.344 | 0.99x | 4.107 | 5.085 | 0.857 | 2.140 | 0.001 | — | 2.004 |
| TileLang Ascend | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.266 | 1.00x | 4.111 | 5.068 | 0.858 | 2.119 | 0.001 | — | 1.956 |
| TileLang PTO | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.242 | 1.00x | 4.099 | 5.041 | 0.855 | 2.084 | 0.001 | — | 1.963 |

### 第 08 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.308 | 1.00x | 4.112 | 5.065 | 0.858 | 2.088 | 0.001 | — | 1.994 |
| Triton | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.308 | 1.00x | 4.107 | 5.077 | 0.857 | 2.121 | 0.001 | — | 1.977 |
| TileLang Ascend | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.314 | 1.00x | 4.135 | 5.086 | 0.863 | 2.089 | 0.001 | — | 1.993 |
| TileLang PTO | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.227 | 1.01x | 4.090 | 5.049 | 0.853 | 2.098 | 0.001 | — | 1.938 |

### 第 11 组 · scaled_dot_product_attention + transpose + reshape

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 13.338 |  | — | — | — | 2.736 | 0.009 | 1.991 | 8.035 |
| Eager | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 11.423 |  | 1.384 | 0.147 | 0.213 | 0.817 | 0.493 | 0.326 | 16.901 |
| Eager | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 5.091 |  | — | — | — | 0.944 | 0.003 | 0.953 | 2.878 |
| Eager | 单算子汇总 | 29.852 | 1.00x | 1.384 | 0.147 | 0.213 | 4.497 | 0.505 | 3.270 | 27.814 |
| Triton | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 13.111 |  | — | — | — | 2.751 | 0.009 | 2.025 | 7.864 |
| Triton | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 11.518 |  | 1.380 | 0.146 | 0.212 | 0.823 | 0.501 | 0.312 | 17.232 |
| Triton | `triton_poi_fused_clone_transpose_1` | 2.185 |  | — | — | — | 0.238 | 0.189 | 0.197 | 1.039 |
| Triton | Triton 汇总 | 26.814 | 1.11x | 1.380 | 0.146 | 0.212 | 3.813 | 0.699 | 2.534 | 26.135 |
| TileLang Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 11.637 | 2.57x | 1.419 | 0.150 | 0.218 | 0.736 | 0.479 | 0.272 | 17.203 |
| TileLang PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 11.459 | 2.61x | 1.389 | 0.147 | 0.214 | 0.717 | 0.476 | 0.272 | 16.919 |

### 第 12 组 · Linear + add + layer_norm + Linear + add

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.457 |  | 4.080 | 5.234 | 0.851 | 2.497 | 0.001 | — | 1.976 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.726 |  | — | — | — | 0.837 | 0.629 | 0.092 | 0.976 |
| Eager | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5.791 |  | — | — | — | 0.981 | 1.804 | 0.570 | 2.984 |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 18.681 |  | 15.373 | 16.369 | 3.268 | 11.618 | 0.001 | — | 3.246 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.360 |  | — | — | — | 0.682 | 0.560 | 0.106 | 1.148 |
| Eager | 单算子汇总 | 37.015 | 1.00x | 19.453 | 21.604 | 4.119 | 16.615 | 2.995 | 0.768 | 10.329 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 7.443 |  | 4.091 | 5.199 | 0.850 | 2.491 | 0.001 | — | 1.951 |
| Triton | `triton_per_fused_addmm_native_layer_norm_2` | 3.047 |  | — | — | — | 0.523 | 0.318 | 0.498 | 1.153 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 18.546 |  | 15.402 | 16.357 | 3.271 | 10.923 | 0.001 | — | 3.133 |
| Triton | `triton_poi_fused_addmm_4` | 3.197 |  | — | — | — | 0.683 | 0.260 | 0.204 | 1.561 |
| Triton | Triton 汇总 | 32.233 | 1.15x | 19.493 | 21.556 | 4.121 | 14.620 | 0.580 | 0.702 | 7.799 |
| TileLang Ascend | `aclnnMm_MatMulV3Common_MatMulV3` | 7.462 |  | 4.161 | 5.112 | 0.865 | 2.438 | 0.001 | — | 2.000 |
| TileLang Ascend | `tl_add_add_sum_div_add_add_sub_square_sum_a_98a2b272_kernel` | 3.036 |  | — | — | — | 0.647 | 0.445 | 0.766 | 0.821 |
| TileLang Ascend | `aclnnMm_MatMulV3Common_MatMulV3` | 18.690 |  | 15.365 | 16.438 | 3.263 | 12.850 | 0.001 | — | 3.179 |
| TileLang Ascend | `tl_add_add_add_add_f44e63c6_kernel` | 2.556 |  | — | — | — | 0.685 | 0.466 | 0.096 | 0.923 |
| TileLang Ascend | TileLang Ascend 汇总 | 31.745 | 1.17x | 19.526 | 21.550 | 4.128 | 16.619 | 0.913 | 0.862 | 6.923 |
| TileLang PTO | `aclnnMm_MatMulV3Common_MatMulV3` | 7.393 |  | 4.127 | 5.092 | 0.858 | 2.494 | 0.001 | — | 1.946 |
| TileLang PTO | `tl_add_add_sum_div_add_add_sub_square_sum_a_8917ced8_kernel` | 3.047 |  | — | — | — | 0.668 | 0.452 | 0.744 | 0.824 |
| TileLang PTO | `aclnnMm_MatMulV3Common_MatMulV3` | 18.680 |  | 15.357 | 16.424 | 3.262 | 12.704 | 0.001 | — | 3.181 |
| TileLang PTO | `tl_add_add_add_add_0db21bab_kernel` | 2.519 |  | — | — | — | 0.672 | 0.469 | 0.087 | 0.899 |
| TileLang PTO | TileLang PTO 汇总 | 31.639 | 1.17x | 19.484 | 21.516 | 4.120 | 16.539 | 0.923 | 0.831 | 6.850 |

### 第 13 组 · Linear + mul + Sigmoid + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 17.977 |  | 13.530 | 11.530 | 1.607 | 3.758 | 0.001 | — | 2.557 |
| Eager | `aclnnMuls_MulAiCore_Mul` | 2.964 |  | — | — | — | 0.805 | 0.646 | 0.463 | 1.102 |
| Eager | `aclnnSigmoid_SigmoidAiCore_Sigmoid` | 3.544 |  | — | — | — | 0.957 | 0.203 | 0.254 | 1.710 |
| Eager | `aclnnMul_MulAiCore_Mul` | 2.290 |  | — | — | — | 0.701 | 0.368 | 0.195 | 1.141 |
| Eager | 单算子汇总 | 26.776 | 1.00x | 13.530 | 11.530 | 1.607 | 6.221 | 1.217 | 0.911 | 6.509 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 17.994 |  | 13.521 | 11.612 | 1.595 | 3.933 | 0.001 | — | 2.508 |
| Triton | `triton_poi_fused_addmm_mul_sigmoid_view_3` | 3.116 |  | — | — | — | 0.442 | 0.245 | 0.458 | 1.440 |
| Triton | Triton 汇总 | 21.110 | 1.27x | 13.521 | 11.612 | 1.595 | 4.374 | 0.246 | 0.458 | 3.948 |
| TileLang Ascend | `aclnnMm_MatMulV3Common_MatMulV3` | 18.255 |  | 13.521 | 11.567 | 1.598 | 4.065 | 0.001 | — | 2.517 |
| TileLang Ascend | `tl_add_add_mul_sigmoid_mul_7511f1f5_kernel` | 3.409 |  | — | — | — | 0.919 | 1.245 | 1.136 | 0.874 |
| TileLang Ascend | TileLang Ascend 汇总 | 21.664 | 1.24x | 13.521 | 11.567 | 1.598 | 4.985 | 1.246 | 1.136 | 3.391 |
| TileLang PTO | `aclnnMm_MatMulV3Common_MatMulV3` | 18.262 |  | 13.490 | 11.543 | 1.590 | 4.018 | 0.001 | — | 2.513 |
| TileLang PTO | `tl_add_add_mul_sigmoid_mul_d2b43faa_kernel` | 3.486 |  | — | — | — | 0.944 | 1.245 | 1.179 | 0.881 |
| TileLang PTO | TileLang PTO 汇总 | 21.748 | 1.23x | 13.490 | 11.543 | 1.590 | 4.962 | 1.246 | 1.179 | 3.394 |

## transformer/qwen3-0_6b-prefill

| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |
| --- | ---: | ---: | ---: |
| Eager | 43 | 364.524 | 1.00x |
| Triton | 21 | 298.470 | 1.22x |
| TileLang Ascend | 17 | 271.643 | 1.34x |
| TileLang PTO | 17 | 270.285 | 1.35x |

### 第 02 组 · square + mean + add + rsqrt + mul + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.963 |  | — | — | — | 0.409 | 0.383 | 0.089 | 1.162 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 5.352 |  | — | — | — | 0.931 | 0.182 | 0.216 | 2.579 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.285 |  | — | — | — | 0.128 | 0.104 | 0.142 | 0.645 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.503 |  | — | — | — | 0.123 | 0.100 | 0.101 | 0.782 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.388 |  | — | — | — | 1.806 | 0.341 | 0.249 | 1.898 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.861 |  | — | — | — | 0.947 | 0.316 | 0.424 | 2.027 |
| Eager | 单算子汇总 | 19.352 | 1.00x | — | — | — | 4.344 | 1.426 | 1.220 | 9.093 |
| Triton | `triton_per_fused_add_mean_mul_pow_rsqrt_0` | 3.498 | 5.53x | — | — | — | 0.586 | 0.337 | 0.420 | 1.136 |
| TileLang Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_a9e829fa_kernel` | 3.711 | 5.21x | — | — | — | 1.180 | 0.908 | 0.527 | 0.515 |
| TileLang PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_aee30219_kernel` | 4.654 | 4.16x | — | — | — | 0.670 | 0.938 | 1.388 | 0.565 |

### 第 04 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 29.473 | 1.00x | 25.482 | 16.539 | 2.347 | 8.234 | 0.001 | — | 2.628 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 29.653 | 0.99x | 25.557 | 16.672 | 2.353 | 8.242 | 0.001 | — | 2.667 |
| TileLang Ascend | `tl_mm_977d9a89_kernel` | 28.767 | 1.02x | 25.590 | 1.236 | 3.780 | 17.356 | 0.001 | — | 1.199 |
| TileLang PTO | `tl_mm_03450305_kernel` | 28.824 | 1.02x | 25.635 | 1.245 | 3.760 | 17.269 | 0.001 | — | 1.492 |

### 第 05 组 · view + square + mean + add + rsqrt + mul + mul + npu_rotary_mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 3.116 |  | — | — | — | 0.606 | 0.490 | 0.110 | 1.442 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.899 |  | — | — | — | 0.919 | 0.199 | 0.261 | 2.282 |
| Eager | `aclnnAdds_AddAiCore_Add` | 2.113 |  | — | — | — | 0.253 | 0.521 | 0.316 | 0.896 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.808 |  | — | — | — | 0.146 | 0.123 | 0.330 | 0.805 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.939 |  | — | — | — | 1.986 | 0.345 | 0.267 | 2.144 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.417 |  | — | — | — | 1.813 | 0.465 | 0.267 | 2.052 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 5.485 |  | — | — | — | 1.065 | 0.412 | 0.442 | 3.070 |
| Eager | 单算子汇总 | 25.776 | 1.00x | — | — | — | 6.787 | 2.555 | 1.993 | 12.692 |
| Triton | `triton_per_fused_add_mean_mul_npu_rotary_mul_p_1` | 4.205 |  | — | — | — | 0.502 | 0.305 | 0.665 | 1.215 |
| Triton | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 5.695 |  | — | — | — | 1.248 | 0.414 | 0.363 | 3.048 |
| Triton | Triton 汇总 | 9.900 | 2.60x | — | — | — | 1.750 | 0.719 | 1.028 | 4.262 |
| TileLang Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_667a503a_kernel` | 3.755 |  | — | — | — | 0.689 | 0.485 | 1.181 | 0.466 |
| TileLang Ascend | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 5.808 |  | — | — | — | 1.424 | 0.429 | 0.342 | 3.306 |
| TileLang Ascend | TileLang Ascend 汇总 | 9.563 | 2.70x | — | — | — | 2.113 | 0.915 | 1.523 | 3.772 |
| TileLang PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_531db6e8_kernel` | 3.420 |  | — | — | — | 0.592 | 0.472 | 1.028 | 0.430 |
| TileLang PTO | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 5.659 |  | — | — | — | 1.428 | 0.408 | 0.334 | 3.091 |
| TileLang PTO | TileLang PTO 汇总 | 9.078 | 2.84x | — | — | — | 2.020 | 0.880 | 1.361 | 3.521 |

### 第 08 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 16.952 | 1.00x | 13.081 | 8.442 | 1.742 | 5.205 | 0.001 | — | 2.458 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 16.940 | 1.00x | 13.016 | 8.527 | 1.734 | 5.269 | 0.001 | — | 2.427 |
| TileLang Ascend | `tl_mm_77b52018_kernel` | 15.720 | 1.08x | 13.369 | 0.804 | 1.921 | 9.256 | 0.001 | — | 0.849 |
| TileLang PTO | `tl_mm_f9a2fe57_kernel` | 15.626 | 1.08x | 13.348 | 0.744 | 1.923 | 9.136 | 0.001 | — | 0.862 |

### 第 09 组 · view + square + mean + add + rsqrt + mul + mul + npu_rotary_mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.816 |  | — | — | — | 0.562 | 0.303 | 0.078 | 1.338 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.325 |  | — | — | — | 0.993 | 0.163 | 0.244 | 2.080 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.711 |  | — | — | — | 0.253 | 0.347 | 0.250 | 0.857 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.897 |  | — | — | — | 0.314 | 0.268 | 0.307 | 0.748 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.323 |  | — | — | — | 2.064 | 0.345 | 0.252 | 1.868 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.046 |  | — | — | — | 1.701 | 0.453 | 0.249 | 1.807 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.463 |  | — | — | — | 0.938 | 0.351 | 0.195 | 3.145 |
| Eager | 单算子汇总 | 22.582 | 1.00x | — | — | — | 6.824 | 2.231 | 1.575 | 11.842 |
| Triton | `triton_per_fused_add_mean_mul_npu_rotary_mul_p_2` | 4.274 |  | — | — | — | 0.606 | 0.333 | 0.411 | 1.358 |
| Triton | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.309 |  | — | — | — | 0.892 | 0.344 | 0.196 | 3.010 |
| Triton | Triton 汇总 | 8.583 | 2.63x | — | — | — | 1.498 | 0.677 | 0.607 | 4.369 |
| TileLang Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_122407d0_kernel` | 4.037 |  | — | — | — | 0.509 | 0.416 | 1.054 | 0.666 |
| TileLang Ascend | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.667 |  | — | — | — | 1.303 | 0.325 | 0.190 | 2.978 |
| TileLang Ascend | TileLang Ascend 汇总 | 8.704 | 2.59x | — | — | — | 1.812 | 0.741 | 1.244 | 3.645 |
| TileLang PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_a78e1db8_kernel` | 2.860 |  | — | — | — | 0.256 | 0.415 | 0.800 | 0.475 |
| TileLang PTO | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.585 |  | — | — | — | 1.313 | 0.321 | 0.190 | 2.885 |
| TileLang PTO | TileLang PTO 汇总 | 7.445 | 3.03x | — | — | — | 1.569 | 0.736 | 0.990 | 3.359 |

### 第 12 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 17.072 | 1.00x | 13.114 | 8.461 | 1.747 | 5.320 | 0.001 | — | 2.493 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 16.924 | 1.01x | 13.080 | 8.500 | 1.742 | 5.046 | 0.001 | — | 2.470 |
| TileLang Ascend | `tl_mm_77b52018_kernel` | 14.929 | 1.14x | 12.975 | 0.513 | 1.870 | 8.303 | 0.001 | — | 0.823 |
| TileLang PTO | `tl_mm_f9a2fe57_kernel` | 15.021 | 1.14x | 12.989 | 0.525 | 1.868 | 8.960 | 0.001 | — | 0.840 |

### 第 13 组 · view + transpose + transpose + transpose + scaled_dot_product_attention + transpose + flatten

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot` | 2.197 |  | — | — | — | 0.299 | 0.296 | 0.227 | 0.744 |
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 16.609 |  | — | — | — | 2.821 | 0.009 | 4.697 | 8.154 |
| Eager | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 25.925 |  | 12.010 | 0.448 | 0.895 | 1.989 | 0.816 | 0.943 | 22.034 |
| Eager | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 5.889 |  | — | — | — | 0.869 | 0.003 | 1.965 | 2.649 |
| Eager | 单算子汇总 | 50.619 | 1.00x | 12.010 | 0.448 | 0.895 | 5.978 | 1.125 | 7.832 | 33.581 |
| Triton | `triton_poi_fused_logical_not_npu_fusion_attent_3` | 3.130 |  | — | — | — | 0.292 | 0.524 | 0.199 | 1.255 |
| Triton | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 16.636 |  | — | — | — | 2.831 | 0.009 | 4.655 | 8.240 |
| Triton | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 25.831 |  | 11.642 | 0.434 | 0.869 | 1.918 | 0.958 | 0.933 | 23.409 |
| Triton | `triton_poi_fused_clone_transpose_4` | 3.224 |  | — | — | — | 0.450 | 0.473 | 0.000 | 1.206 |
| Triton | Triton 汇总 | 48.822 | 1.04x | 11.642 | 0.434 | 0.869 | 5.492 | 1.965 | 5.786 | 34.109 |
| TileLang Ascend | `tl_logical_not_07b7d0af_kernel` | 2.971 |  | — | — | — | 0.519 | 0.465 | 0.057 | 0.528 |
| TileLang Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 27.088 |  | 11.535 | 0.430 | 0.851 | 2.097 | 0.963 | 0.943 | 25.787 |
| TileLang Ascend | TileLang Ascend 汇总 | 30.059 | 1.68x | 11.535 | 0.430 | 0.851 | 2.616 | 1.427 | 1.000 | 26.315 |
| TileLang PTO | `tl_logical_not_160190b7_kernel` | 2.407 |  | — | — | — | 0.376 | 0.479 | 0.089 | 0.481 |
| TileLang PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 26.986 |  | 11.912 | 0.445 | 0.876 | 2.138 | 0.954 | 0.963 | 25.535 |
| TileLang PTO | TileLang PTO 汇总 | 29.394 | 1.72x | 11.912 | 0.445 | 0.876 | 2.514 | 1.433 | 1.052 | 26.016 |

### 第 14 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 29.532 | 1.00x | 25.419 | 16.717 | 3.405 | 10.603 | 0.001 | — | 3.380 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 29.567 | 1.00x | 25.437 | 16.665 | 3.408 | 10.689 | 0.001 | — | 3.363 |
| TileLang Ascend | `tl_mm_20367e4f_kernel` | 27.679 | 1.07x | 25.542 | 0.563 | 3.576 | 18.425 | 0.001 | — | 0.989 |
| TileLang PTO | `tl_mm_515a7b0c_kernel` | 28.014 | 1.05x | 25.822 | 0.663 | 3.614 | 18.410 | 0.001 | — | 1.012 |

### 第 15 组 · add + square + mean + add + rsqrt + mul + mul + add

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.854 |  | — | — | — | 0.960 | 0.688 | 0.158 | 0.864 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.890 |  | — | — | — | 0.248 | 0.365 | 0.081 | 1.461 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.931 |  | — | — | — | 0.904 | 0.197 | 0.228 | 2.472 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.494 |  | — | — | — | 0.123 | 0.241 | 0.136 | 0.694 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.528 |  | — | — | — | 0.122 | 0.099 | 0.101 | 0.808 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.386 |  | — | — | — | 1.801 | 0.341 | 0.248 | 1.892 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.885 |  | — | — | — | 1.000 | 0.425 | 0.432 | 1.998 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.780 |  | — | — | — | 0.878 | 0.638 | 0.159 | 0.879 |
| Eager | 单算子汇总 | 24.747 | 1.00x | — | — | — | 6.036 | 2.994 | 1.543 | 11.068 |
| Triton | `triton_per_fused_add_mean_mul_pow_rsqrt_5` | 4.133 |  | — | — | — | 0.718 | 0.369 | 0.452 | 1.394 |
| Triton | `triton_poi_fused_7` | 4.192 |  | — | — | — | 0.713 | 0.351 | 0.309 | 1.361 |
| Triton | Triton 汇总 | 8.326 | 2.97x | — | — | — | 1.431 | 0.720 | 0.761 | 2.754 |
| TileLang Ascend | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_66060d4c_kernel` | 3.801 |  | — | — | — | 1.353 | 1.017 | 0.512 | 0.567 |
| TileLang Ascend | `tl_add_add_7b425360_kernel` | 4.101 |  | — | — | — | 1.125 | 0.534 | 0.535 | 0.593 |
| TileLang Ascend | TileLang Ascend 汇总 | 7.902 | 3.13x | — | — | — | 2.478 | 1.551 | 1.046 | 1.161 |
| TileLang PTO | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_0a66146d_kernel` | 4.434 |  | — | — | — | 0.987 | 1.063 | 1.237 | 0.676 |
| TileLang PTO | `tl_add_add_76f73f02_kernel` | 3.674 |  | — | — | — | 0.882 | 0.530 | 0.690 | 0.439 |
| TileLang PTO | TileLang PTO 汇总 | 8.108 | 3.05x | — | — | — | 1.869 | 1.593 | 1.927 | 1.116 |

### 第 18 组 · Linear + silu + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 40.095 |  | 35.686 | 23.150 | 2.675 | 9.407 | 0.001 | — | 2.660 |
| Eager | `aclnnSilu_SiluAiCore_Swish` | 3.474 |  | — | — | — | 0.699 | 0.428 | 0.435 | 0.870 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.868 |  | — | — | — | 1.759 | 0.931 | 0.375 | 0.846 |
| Eager | 单算子汇总 | 47.437 | 1.00x | 35.686 | 23.150 | 2.675 | 11.865 | 1.361 | 0.810 | 4.377 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 39.968 |  | 35.469 | 23.088 | 2.659 | 9.372 | 0.001 | — | 2.657 |
| Triton | `triton_poi_fused_matmul_silu_6` | 4.770 |  | — | — | — | 1.050 | 0.402 | 0.529 | 1.258 |
| Triton | Triton 汇总 | 44.738 | 1.06x | 35.469 | 23.088 | 2.659 | 10.422 | 0.403 | 0.529 | 3.914 |
| TileLang Ascend | `tl_mm_18f4130e_kernel` | 39.251 |  | 35.879 | 1.526 | 4.216 | 18.613 | 0.001 | — | 0.965 |
| TileLang Ascend | `tl_neg_exp_add_div_mul_6634622e_kernel` | 5.918 |  | — | — | — | 2.240 | 2.279 | 2.613 | 0.598 |
| TileLang Ascend | TileLang Ascend 汇总 | 45.169 | 1.05x | 35.879 | 1.526 | 4.216 | 20.853 | 2.280 | 2.613 | 1.563 |
| TileLang PTO | `tl_mm_4dd1757b_kernel` | 39.544 |  | 35.947 | 1.751 | 4.229 | 19.104 | 0.001 | — | 0.989 |
| TileLang PTO | `tl_neg_exp_add_div_mul_ad976726_kernel` | 5.472 |  | — | — | — | 2.280 | 2.322 | 2.548 | 0.543 |
| TileLang PTO | TileLang PTO 汇总 | 45.016 | 1.05x | 35.947 | 1.751 | 4.229 | 21.384 | 2.323 | 2.548 | 1.532 |

### 第 19 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 39.523 | 1.00x | 35.439 | 22.767 | 2.656 | 8.591 | 0.001 | — | 2.643 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 39.957 | 0.99x | 35.765 | 23.078 | 2.681 | 8.700 | 0.001 | — | 2.648 |
| TileLang Ascend | `tl_mm_18f4130e_kernel` | 38.992 | 1.01x | 35.824 | 1.517 | 4.218 | 17.135 | 0.001 | — | 1.072 |
| TileLang PTO | `tl_mm_4dd1757b_kernel` | 39.092 | 1.01x | 35.913 | 1.532 | 4.225 | 16.820 | 0.001 | — | 1.125 |

### 第 20 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 41.458 | 1.00x | 37.768 | 24.700 | 5.069 | 15.738 | 0.001 | — | 4.226 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 41.563 | 1.00x | 37.820 | 24.791 | 5.076 | 16.332 | 0.001 | — | 4.197 |
| TileLang Ascend | `tl_mm_d0dcf733_kernel` | 40.448 | 1.02x | 38.181 | 0.625 | 5.337 | 28.940 | 0.001 | — | 1.058 |
| TileLang PTO | `tl_mm_99057651_kernel` | 40.013 | 1.04x | 37.921 | 0.613 | 5.268 | 29.085 | 0.001 | — | 1.062 |

## transformer/qwen3-0_6b-prefill-bf16

| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |
| --- | ---: | ---: | ---: |
| Eager | 51 | 212.345 | 1.00x |
| Triton | N/A | N/A | N/A |
| TileLang Ascend | 17 | 106.899 | 1.99x |
| TileLang PTO | 17 | 104.655 | 2.03x |

Triton 诊断失败，未列入分组。

### 第 01 组 · float + square + mean + add + rsqrt + mul + to + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.153 |  | — | — | — | 0.215 | 0.301 | 0.276 | 0.990 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.854 |  | — | — | — | 0.224 | 0.368 | 0.074 | 1.062 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 5.109 |  | — | — | — | 0.904 | 0.192 | 0.224 | 2.549 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.453 |  | — | — | — | 0.133 | 0.109 | 0.147 | 0.717 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.546 |  | — | — | — | 0.131 | 0.108 | 0.093 | 0.796 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.343 |  | — | — | — | 1.787 | 0.341 | 0.248 | 1.889 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.431 |  | — | — | — | 0.233 | 0.348 | 0.318 | 1.327 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.789 |  | — | — | — | 0.822 | 0.235 | 0.551 | 2.079 |
| Eager | 单算子汇总 | 25.677 | 1.00x | — | — | — | 4.449 | 2.003 | 1.931 | 11.408 |
| TileLang Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_d77ae12d_kernel` | 5.060 | 5.07x | — | — | — | 0.740 | 1.054 | 1.642 | 0.966 |
| TileLang PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_0a3fed5c_kernel` | 5.461 | 4.70x | — | — | — | 0.682 | 1.034 | 1.878 | 1.032 |

### 第 02 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.060 | 1.00x | 1.975 | 4.525 | 1.223 | 3.906 | 0.001 | — | 2.265 |
| TileLang Ascend | `tl_mm_199fd140_kernel` | 6.491 | 1.09x | 2.187 | 0.675 | 1.854 | 4.325 | 0.001 | — | 0.746 |
| TileLang PTO | `tl_mm_b4b3caac_kernel` | 6.125 | 1.15x | 2.214 | 0.680 | 1.876 | 4.272 | 0.001 | — | 0.534 |

### 第 03 组 · view + float + square + mean + add + rsqrt + mul + to + mul + npu_rotary_mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.032 |  | — | — | — | 0.501 | 0.381 | 0.171 | 0.911 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.895 |  | — | — | — | 0.317 | 0.323 | 0.107 | 1.067 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.778 |  | — | — | — | 0.906 | 0.226 | 0.276 | 2.176 |
| Eager | `aclnnAdds_AddAiCore_Add` | 2.093 |  | — | — | — | 0.250 | 0.476 | 0.322 | 0.905 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.833 |  | — | — | — | 0.150 | 0.119 | 0.333 | 0.829 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.915 |  | — | — | — | 1.975 | 0.344 | 0.267 | 2.146 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.273 |  | — | — | — | 0.356 | 0.398 | 0.205 | 1.738 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.316 |  | — | — | — | 0.908 | 0.246 | 0.530 | 2.329 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.685 |  | — | — | — | 0.858 | 0.173 | 0.534 | 2.554 |
| Eager | 单算子汇总 | 30.820 | 1.00x | — | — | — | 6.221 | 2.686 | 2.745 | 14.654 |
| TileLang Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_4031ea61_kernel` | 4.827 |  | — | — | — | 0.519 | 0.494 | 2.127 | 0.553 |
| TileLang Ascend | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.925 |  | — | — | — | 1.292 | 0.322 | 0.481 | 2.710 |
| TileLang Ascend | TileLang Ascend 汇总 | 9.752 | 3.16x | — | — | — | 1.811 | 0.816 | 2.608 | 3.263 |
| TileLang PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_8361915e_kernel` | 3.574 |  | — | — | — | 0.459 | 0.447 | 1.319 | 0.447 |
| TileLang PTO | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.864 |  | — | — | — | 1.294 | 0.325 | 0.471 | 2.678 |
| TileLang PTO | TileLang PTO 汇总 | 8.438 | 3.65x | — | — | — | 1.753 | 0.773 | 1.790 | 3.125 |

### 第 04 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 5.946 | 1.00x | 1.154 | 3.512 | 0.920 | 2.900 | 0.001 | — | 2.196 |
| TileLang Ascend | `tl_mm_85f87b75_kernel` | 5.145 | 1.16x | 1.339 | 0.413 | 1.297 | 3.338 | 0.001 | — | 0.524 |
| TileLang PTO | `tl_mm_f5b87d94_kernel` | 5.002 | 1.19x | 1.388 | 0.443 | 1.460 | 3.366 | 0.002 | — | 0.593 |

### 第 05 组 · view + float + square + mean + add + rsqrt + mul + to + mul + npu_rotary_mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 2.997 |  | — | — | — | 0.488 | 0.201 | 0.202 | 1.314 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.662 |  | — | — | — | 0.237 | 0.285 | 0.080 | 1.113 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.417 |  | — | — | — | 0.938 | 0.165 | 0.242 | 2.017 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.841 |  | — | — | — | 0.242 | 0.306 | 0.298 | 0.854 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 2.050 |  | — | — | — | 0.309 | 0.270 | 0.299 | 0.782 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.563 |  | — | — | — | 1.988 | 0.338 | 0.252 | 1.900 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.421 |  | — | — | — | 0.255 | 0.372 | 0.281 | 1.817 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.597 |  | — | — | — | 0.755 | 0.237 | 0.504 | 2.000 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.168 |  | — | — | — | 0.956 | 0.323 | 0.262 | 2.805 |
| Eager | 单算子汇总 | 28.717 | 1.00x | — | — | — | 6.170 | 2.496 | 2.420 | 14.603 |
| TileLang Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_76821e74_kernel` | 3.382 |  | — | — | — | 0.232 | 0.416 | 1.166 | 0.544 |
| TileLang Ascend | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.431 |  | — | — | — | 1.276 | 0.140 | 0.264 | 2.931 |
| TileLang Ascend | TileLang Ascend 汇总 | 7.813 | 3.68x | — | — | — | 1.508 | 0.556 | 1.430 | 3.475 |
| TileLang PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_9f186cbc_kernel` | 2.999 |  | — | — | — | 0.213 | 0.401 | 0.966 | 0.517 |
| TileLang PTO | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.459 |  | — | — | — | 1.277 | 0.141 | 0.263 | 2.951 |
| TileLang PTO | TileLang PTO 汇总 | 7.458 | 3.85x | — | — | — | 1.490 | 0.542 | 1.229 | 3.469 |

### 第 06 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 5.873 | 1.00x | 1.141 | 3.471 | 0.909 | 2.862 | 0.001 | — | 2.160 |
| TileLang Ascend | `tl_mm_85f87b75_kernel` | 4.906 | 1.20x | 1.337 | 0.407 | 1.410 | 3.426 | 0.001 | — | 0.634 |
| TileLang PTO | `tl_mm_f5b87d94_kernel` | 5.220 | 1.13x | 1.317 | 0.399 | 1.405 | 3.752 | 0.001 | — | 0.646 |

### 第 11 组 · scaled_dot_product_attention + transpose + flatten

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot` | 1.840 |  | — | — | — | 0.158 | 0.257 | 0.200 | 0.639 |
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 15.633 |  | — | — | — | 2.614 | 0.009 | 4.413 | 7.617 |
| Eager | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 15.129 |  | 0.932 | 0.499 | 0.442 | 1.325 | 0.425 | 1.467 | 20.984 |
| Eager | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 5.888 |  | — | — | — | 0.881 | 0.003 | 2.021 | 2.652 |
| Eager | 单算子汇总 | 38.491 | 1.00x | 0.932 | 0.499 | 0.442 | 4.977 | 0.693 | 8.101 | 31.893 |
| TileLang Ascend | `tl_logical_not_07b7d0af_kernel` | 2.599 |  | — | — | — | 0.259 | 0.443 | 0.110 | 0.619 |
| TileLang Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 18.802 |  | 1.109 | 0.596 | 0.526 | 1.809 | 0.787 | 1.386 | 23.441 |
| TileLang Ascend | TileLang Ascend 汇总 | 21.401 | 1.80x | 1.109 | 0.596 | 0.526 | 2.068 | 1.230 | 1.496 | 24.060 |
| TileLang PTO | `tl_logical_not_160190b7_kernel` | 2.213 |  | — | — | — | 0.171 | 0.465 | 0.108 | 0.495 |
| TileLang PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 20.048 |  | 1.098 | 0.588 | 0.521 | 1.735 | 0.777 | 1.404 | 24.244 |
| TileLang PTO | TileLang PTO 汇总 | 22.261 | 1.73x | 1.098 | 0.588 | 0.521 | 1.905 | 1.243 | 1.511 | 24.740 |

### 第 12 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.876 | 1.00x | 2.241 | 2.625 | 1.784 | 4.958 | 0.001 | — | 2.649 |
| TileLang Ascend | `tl_mm_b0e1869d_kernel` | 7.748 | 1.02x | 2.541 | 0.392 | 2.404 | 5.972 | 0.001 | — | 0.875 |
| TileLang PTO | `tl_mm_ff0b3395_kernel` | 7.207 | 1.09x | 2.609 | 0.435 | 2.706 | 5.649 | 0.001 | — | 0.880 |

### 第 13 组 · add + float + square + mean + add + rsqrt + mul + to + mul + add

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.745 |  | — | — | — | 0.836 | 0.641 | 0.386 | 1.022 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 2.996 |  | — | — | — | 0.227 | 0.315 | 0.240 | 1.236 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.547 |  | — | — | — | 0.241 | 0.335 | 0.086 | 1.015 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 5.026 |  | — | — | — | 0.835 | 0.202 | 0.232 | 2.439 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.533 |  | — | — | — | 0.131 | 0.282 | 0.146 | 0.643 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.527 |  | — | — | — | 0.131 | 0.108 | 0.094 | 0.799 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.319 |  | — | — | — | 1.782 | 0.341 | 0.248 | 1.873 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.258 |  | — | — | — | 0.236 | 0.353 | 0.299 | 0.941 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.786 |  | — | — | — | 0.824 | 0.235 | 0.549 | 2.063 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.686 |  | — | — | — | 0.824 | 0.633 | 0.374 | 0.989 |
| Eager | 单算子汇总 | 30.422 | 1.00x | — | — | — | 6.068 | 3.445 | 2.655 | 13.021 |
| TileLang Ascend | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_b11b56cf_kernel` | 4.434 |  | — | — | — | 0.933 | 0.975 | 1.315 | 0.983 |
| TileLang Ascend | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_2ff50c8d_kernel` | 3.649 |  | — | — | — | 0.651 | 0.475 | 0.602 | 0.928 |
| TileLang Ascend | TileLang Ascend 汇总 | 8.084 | 3.76x | — | — | — | 1.584 | 1.449 | 1.917 | 1.911 |
| TileLang PTO | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_bd116b2d_kernel` | 5.127 |  | — | — | — | 0.923 | 0.961 | 1.989 | 1.200 |
| TileLang PTO | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_9e71afdf_kernel` | 3.220 |  | — | — | — | 0.599 | 0.515 | 0.471 | 0.657 |
| TileLang PTO | TileLang PTO 汇总 | 8.347 | 3.64x | — | — | — | 1.522 | 1.476 | 2.460 | 1.857 |

### 第 14 组 · Linear + silu + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 8.140 |  | 2.421 | 3.058 | 1.637 | 4.133 | 0.001 | — | 2.293 |
| Eager | `aclnnSilu_SiluAiCore_Swish` | 3.309 |  | — | — | — | 0.477 | 0.351 | 0.542 | 0.886 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.038 |  | — | — | — | 1.036 | 0.693 | 0.710 | 0.960 |
| Eager | 单算子汇总 | 14.488 | 1.00x | 2.421 | 3.058 | 1.637 | 5.645 | 1.045 | 1.252 | 4.138 |
| TileLang Ascend | `tl_mm_1ce5ad41_kernel` | 6.768 |  | 2.825 | 0.723 | 2.294 | 4.415 | 0.001 | — | 0.614 |
| TileLang Ascend | `tl_cast_cast_neg_exp_add_div_cast_cast_cast_6560235c_kernel` | 5.738 |  | — | — | — | 2.076 | 2.383 | 3.015 | 0.677 |
| TileLang Ascend | TileLang Ascend 汇总 | 12.507 | 1.16x | 2.825 | 0.723 | 2.294 | 6.491 | 2.384 | 3.015 | 1.291 |
| TileLang PTO | `tl_mm_781bfb8b_kernel` | 6.651 |  | 2.884 | 0.732 | 2.271 | 4.697 | 0.001 | — | 0.604 |
| TileLang PTO | `tl_cast_cast_neg_exp_add_div_cast_cast_cast_bb9560d5_kernel` | 5.150 |  | — | — | — | 1.979 | 2.343 | 2.781 | 0.646 |
| TileLang PTO | TileLang PTO 汇总 | 11.801 | 1.23x | 2.884 | 0.732 | 2.271 | 6.675 | 2.344 | 2.781 | 1.251 |

### 第 15 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.678 | 1.00x | 2.427 | 2.981 | 1.638 | 3.795 | 0.001 | — | 2.266 |
| TileLang Ascend | `tl_mm_1ce5ad41_kernel` | 6.163 | 1.25x | 2.827 | 0.716 | 2.372 | 4.123 | 0.001 | — | 0.804 |
| TileLang PTO | `tl_mm_781bfb8b_kernel` | 5.912 | 1.30x | 2.841 | 0.727 | 2.374 | 3.922 | 0.001 | — | 0.612 |

### 第 16 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 9.297 | 1.00x | 3.273 | 2.460 | 2.604 | 6.428 | 0.001 | — | 3.060 |
| TileLang Ascend | `tl_mm_d0f45704_kernel` | 11.829 | 0.79x | 3.708 | 0.387 | 3.637 | 9.950 | 0.001 | — | 0.960 |
| TileLang PTO | `tl_mm_58806232_kernel` | 11.424 | 0.81x | 3.790 | 0.441 | 3.911 | 9.895 | 0.001 | — | 0.950 |
