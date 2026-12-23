# 算子分析表格 · transformer · ACLGraph

[ACLGraph 性能报告](report_npugraph.md)

总表和分组均取诊断采集的每次 forward 均值。算子个数按 kernel 执行次数统计。组号沿用[详细报告](op_analysis_npugraph.md)，省略无设备任务的组。

加速比 = 同一测例或组内的 Eager kernel 总耗时 / 该后端 kernel 总耗时。耗时先汇总再取三位小数。

MTE2、MTE3 分别合计 Cube 和 Vector 的同名流水线耗时。— 表示不适用，N/A 表示数据缺失。

## transformer/clip-vit-b32

| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |
| --- | ---: | ---: | ---: |
| Eager | 18 | 111.284 | 1.00x |
| npugraph_ex | 18 | 105.160 | 1.06x |
| Triton | N/A | N/A | N/A |
| TileLang Ascend | 12 | 86.866 | 1.28x |
| TileLang PTO | 12 | 87.819 | 1.27x |

Triton 诊断失败，未列入分组。 TileLang Ascend 的图输入拷贝 5.464 μs 仅计入总表。 TileLang PTO 的图输入拷贝 5.114 μs 仅计入总表。

### 第 01 组 · layer_norm

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5.258 | 1.00x | — | — | 0.992 | 1.675 | 0.424 |
| npugraph_ex | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5.747 | 0.92x | — | — | 1.514 | 1.648 | 0.515 |
| TileLang Ascend | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_51b31d04_kernel` | 2.702 | 1.95x | — | — | 0.241 | 0.445 | 0.894 |
| TileLang PTO | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_f793dcf6_kernel` | 2.683 | 1.96x | — | — | 0.237 | 0.451 | 0.872 |

### 第 02 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.176 | 1.00x | 4.087 | 5.273 | 2.549 | 0.001 | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.979 | 1.03x | 4.044 | 4.896 | 2.140 | 0.001 | — |
| TileLang Ascend | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.132 | 1.01x | 4.006 | 5.057 | 2.698 | 0.001 | — |
| TileLang PTO | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.126 | 1.01x | 4.029 | 5.038 | 2.610 | 0.001 | — |

### 第 05 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.038 | 1.00x | 4.112 | 5.106 | 2.163 | 0.001 | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.570 | 1.07x | 4.076 | 4.949 | 1.971 | 0.001 | — |
| TileLang Ascend | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.546 | 1.08x | 4.064 | 4.930 | 1.978 | 0.001 | — |
| TileLang PTO | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.585 | 1.07x | 4.079 | 4.963 | 1.990 | 0.001 | — |

### 第 08 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.037 | 1.00x | 4.106 | 5.114 | 2.173 | 0.001 | — |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.566 | 1.07x | 4.081 | 4.942 | 1.937 | 0.001 | — |
| TileLang Ascend | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.599 | 1.07x | 4.086 | 4.955 | 1.955 | 0.001 | — |
| TileLang PTO | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.583 | 1.07x | 4.077 | 4.963 | 2.004 | 0.001 | — |

### 第 11 组 · scaled_dot_product_attention + transpose + reshape

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 11.488 |  | — | — | 3.016 | 0.010 | 2.144 |
| Eager | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 6.398 |  | 1.405 | 0.149 | 0.816 | 0.523 | 0.272 |
| Eager | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 4.363 |  | — | — | 0.975 | 0.003 | 1.031 |
| Eager | 单算子汇总 | 22.249 | 1.00x | 1.405 | 0.149 | 4.806 | 0.537 | 3.446 |
| npugraph_ex | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 10.077 |  | — | — | 1.806 | 0.009 | 2.098 |
| npugraph_ex | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 6.025 |  | 1.356 | 0.144 | 0.762 | 0.649 | 0.272 |
| npugraph_ex | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 3.613 |  | — | — | 0.619 | 0.003 | 0.984 |
| npugraph_ex | npugraph_ex 汇总 | 19.715 | 1.13x | 1.356 | 0.144 | 3.187 | 0.661 | 3.355 |
| TileLang Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 5.877 | 3.79x | 1.339 | 0.142 | 0.622 | 0.646 | 0.273 |
| TileLang PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 5.886 | 3.78x | 1.346 | 0.143 | 0.630 | 0.643 | 0.274 |

### 第 12 组 · Linear + add + layer_norm + Linear + add

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.211 |  | 4.096 | 5.289 | 2.573 | 0.001 | — |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.756 |  | — | — | 0.831 | 0.627 | 0.092 |
| Eager | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5.482 |  | — | — | 1.017 | 1.889 | 0.541 |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 18.360 |  | 15.373 | 16.375 | 11.836 | 0.001 | — |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.357 |  | — | — | 0.683 | 0.555 | 0.107 |
| Eager | 单算子汇总 | 36.167 | 1.00x | 19.469 | 21.664 | 16.939 | 3.073 | 0.740 |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.750 |  | 4.043 | 5.120 | 2.421 | 0.001 | — |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` | 2.517 |  | — | — | 0.880 | 0.646 | 0.091 |
| npugraph_ex | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5.499 |  | — | — | 1.041 | 1.613 | 0.824 |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 18.242 |  | 15.372 | 16.076 | 10.442 | 0.001 | — |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` | 1.751 |  | — | — | 0.714 | 0.279 | 0.101 |
| npugraph_ex | npugraph_ex 汇总 | 34.759 | 1.04x | 19.415 | 21.195 | 15.497 | 2.540 | 1.016 |
| TileLang Ascend | `aclnnMm_MatMulV3Common_MatMulV3` | 6.774 |  | 4.127 | 5.021 | 2.279 | 0.001 | — |
| TileLang Ascend | `tl_add_add_sum_div_add_add_sub_square_sum_a_98a2b272_kernel` | 2.882 |  | — | — | 0.480 | 0.460 | 0.817 |
| TileLang Ascend | `aclnnMm_MatMulV3Common_MatMulV3` | 18.346 |  | 15.299 | 16.180 | 12.536 | 0.001 | — |
| TileLang Ascend | `tl_add_add_add_add_f44e63c6_kernel` | 2.876 |  | — | — | 0.552 | 0.501 | 0.122 |
| TileLang Ascend | TileLang Ascend 汇总 | 30.878 | 1.17x | 19.426 | 21.201 | 15.848 | 0.962 | 0.940 |
| TileLang PTO | `aclnnMm_MatMulV3Common_MatMulV3` | 6.799 |  | 4.131 | 5.045 | 2.279 | 0.001 | — |
| TileLang PTO | `tl_add_add_sum_div_add_add_sub_square_sum_a_8917ced8_kernel` | 4.152 |  | — | — | 0.541 | 0.515 | 1.704 |
| TileLang PTO | `aclnnMm_MatMulV3Common_MatMulV3` | 18.342 |  | 15.307 | 16.174 | 12.425 | 0.001 | — |
| TileLang PTO | `tl_add_add_add_add_0db21bab_kernel` | 2.418 |  | — | — | 0.502 | 0.465 | 0.124 |
| TileLang PTO | TileLang PTO 汇总 | 31.711 | 1.14x | 19.438 | 21.219 | 15.748 | 0.982 | 1.828 |

### 第 13 组 · Linear + mul + Sigmoid + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 17.751 |  | 13.518 | 11.537 | 3.878 | 0.001 | — |
| Eager | `aclnnMuls_MulAiCore_Mul` | 2.994 |  | — | — | 0.812 | 0.648 | 0.480 |
| Eager | `aclnnSigmoid_SigmoidAiCore_Sigmoid` | 3.310 |  | — | — | 0.963 | 0.208 | 0.262 |
| Eager | `aclnnMul_MulAiCore_Mul` | 2.303 |  | — | — | 0.709 | 0.376 | 0.199 |
| Eager | 单算子汇总 | 26.358 | 1.00x | 13.518 | 11.537 | 6.362 | 1.233 | 0.941 |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 17.340 |  | 13.480 | 11.537 | 3.505 | 0.001 | — |
| npugraph_ex | `aclnnMuls_MulAiCore_Mul` | 2.407 |  | — | — | 0.931 | 0.360 | 0.500 |
| npugraph_ex | `aclnnInplaceSigmoid_SigmoidAiCore_Sigmoid` | 3.150 |  | — | — | 0.650 | 0.205 | 0.301 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 1.927 |  | — | — | 0.694 | 0.628 | 0.192 |
| npugraph_ex | npugraph_ex 汇总 | 24.824 | 1.06x | 13.480 | 11.537 | 5.780 | 1.194 | 0.993 |
| TileLang Ascend | `aclnnMm_MatMulV3Common_MatMulV3` | 17.774 |  | 13.478 | 11.511 | 3.882 | 0.001 | — |
| TileLang Ascend | `tl_add_add_mul_sigmoid_mul_7511f1f5_kernel` | 3.894 |  | — | — | 0.966 | 1.280 | 1.641 |
| TileLang Ascend | TileLang Ascend 汇总 | 21.668 | 1.22x | 13.478 | 11.511 | 4.849 | 1.281 | 1.641 |
| TileLang PTO | `aclnnMm_MatMulV3Common_MatMulV3` | 17.846 |  | 13.490 | 11.547 | 4.022 | 0.001 | — |
| TileLang PTO | `tl_add_add_mul_sigmoid_mul_d2b43faa_kernel` | 4.285 |  | — | — | 0.960 | 1.182 | 1.492 |
| TileLang PTO | TileLang PTO 汇总 | 22.131 | 1.19x | 13.490 | 11.547 | 4.982 | 1.183 | 1.492 |

## transformer/qwen3-0_6b-prefill

| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |
| --- | ---: | ---: | ---: |
| Eager | 43 | 344.748 | 1.00x |
| npugraph_ex | 45 | 341.977 | 1.01x |
| Triton | N/A | N/A | N/A |
| TileLang Ascend | 19 | 273.933 | 1.26x |
| TileLang PTO | 19 | 270.943 | 1.27x |

npugraph_ex 的图输入拷贝 11.242 μs 仅计入总表。 Triton 诊断失败，未列入分组。 TileLang Ascend 的图输入拷贝 11.634 μs 仅计入总表。 TileLang PTO 的图输入拷贝 12.075 μs 仅计入总表。

### 第 02 组 · square + mean + add + rsqrt + mul + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.564 |  | — | — | 0.276 | 0.368 | 0.084 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.620 |  | — | — | 0.953 | 0.214 | 0.226 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.312 |  | — | — | 0.126 | 0.099 | 0.136 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.429 |  | — | — | 0.119 | 0.097 | 0.088 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.028 |  | — | — | 1.791 | 0.339 | 0.249 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.397 |  | — | — | 0.974 | 0.292 | 0.426 |
| Eager | 单算子汇总 | 17.350 | 1.00x | — | — | 4.240 | 1.409 | 1.210 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.549 |  | — | — | 0.263 | 0.188 | 0.159 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.358 |  | — | — | 0.725 | 0.189 | 0.251 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.206 |  | — | — | 0.130 | 0.105 | 0.155 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.188 |  | — | — | 0.127 | 0.105 | 0.103 |
| npugraph_ex | `aclnnMul_MulAiCore_Mul` | 3.743 |  | — | — | 1.592 | 0.356 | 0.262 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 2.799 |  | — | — | 0.702 | 0.272 | 0.437 |
| npugraph_ex | npugraph_ex 汇总 | 15.842 | 1.10x | — | — | 3.539 | 1.216 | 1.367 |
| TileLang Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_a9e829fa_kernel` | 3.837 | 4.52x | — | — | 0.821 | 0.920 | 1.000 |
| TileLang PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_aee30219_kernel` | 4.407 | 3.94x | — | — | 0.865 | 0.880 | 1.373 |

### 第 04 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 29.415 | 1.00x | 25.603 | 16.685 | 8.296 | 0.001 | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 29.536 | 1.00x | 25.540 | 16.641 | 7.913 | 0.001 | — |
| TileLang Ascend | `tl_mm_977d9a89_kernel` | 28.915 | 1.02x | 25.555 | 1.219 | 16.073 | 0.001 | — |
| TileLang PTO | `tl_mm_03450305_kernel` | 28.793 | 1.02x | 25.587 | 1.223 | 16.290 | 0.001 | — |

### 第 05 组 · view + square + mean + add + rsqrt + mul + mul + npu_rotary_mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 3.113 |  | — | — | 0.613 | 0.507 | 0.115 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.591 |  | — | — | 0.947 | 0.277 | 0.258 |
| Eager | `aclnnAdds_AddAiCore_Add` | 2.062 |  | — | — | 0.247 | 0.486 | 0.320 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.724 |  | — | — | 0.153 | 0.116 | 0.328 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.540 |  | — | — | 1.971 | 0.344 | 0.267 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.971 |  | — | — | 1.764 | 0.473 | 0.272 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.507 |  | — | — | 1.123 | 0.418 | 0.445 |
| Eager | 单算子汇总 | 23.508 | 1.00x | — | — | 6.820 | 2.621 | 2.005 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.903 |  | — | — | 0.533 | 0.448 | 0.128 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 2.981 |  | — | — | 0.741 | 0.220 | 0.340 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.520 |  | — | — | 0.279 | 0.222 | 0.275 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.474 |  | — | — | 0.155 | 0.126 | 0.332 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 4.072 |  | — | — | 1.724 | 0.476 | 0.274 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.299 |  | — | — | 1.456 | 0.349 | 0.276 |
| npugraph_ex | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.804 |  | — | — | 0.976 | 0.403 | 0.460 |
| npugraph_ex | npugraph_ex 汇总 | 20.053 | 1.17x | — | — | 5.864 | 2.244 | 2.084 |
| TileLang Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_667a503a_kernel` | 4.760 |  | — | — | 0.689 | 0.549 | 1.443 |
| TileLang Ascend | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.487 |  | — | — | 1.387 | 0.386 | 0.471 |
| TileLang Ascend | TileLang Ascend 汇总 | 9.247 | 2.54x | — | — | 2.076 | 0.935 | 1.914 |
| TileLang PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_531db6e8_kernel` | 3.678 |  | — | — | 0.615 | 0.500 | 1.167 |
| TileLang PTO | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.295 |  | — | — | 1.342 | 0.400 | 0.440 |
| TileLang PTO | TileLang PTO 汇总 | 7.974 | 2.95x | — | — | 1.957 | 0.900 | 1.607 |

### 第 08 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 16.625 | 1.00x | 13.019 | 8.409 | 5.413 | 0.001 | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 16.269 | 1.02x | 12.943 | 8.432 | 5.075 | 0.001 | — |
| TileLang Ascend | `tl_mm_77b52018_kernel` | 15.588 | 1.07x | 13.148 | 0.643 | 7.873 | 0.001 | — |
| TileLang PTO | `tl_mm_f9a2fe57_kernel` | 15.282 | 1.09x | 13.017 | 0.634 | 8.779 | 0.001 | — |

### 第 09 组 · view + square + mean + add + rsqrt + mul + mul + npu_rotary_mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.815 |  | — | — | 0.589 | 0.316 | 0.081 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 2.941 |  | — | — | 1.049 | 0.194 | 0.247 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.699 |  | — | — | 0.246 | 0.378 | 0.250 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.873 |  | — | — | 0.338 | 0.306 | 0.303 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.990 |  | — | — | 2.083 | 0.339 | 0.258 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.650 |  | — | — | 1.646 | 0.469 | 0.256 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.736 |  | — | — | 1.042 | 0.372 | 0.211 |
| Eager | 单算子汇总 | 20.704 | 1.00x | — | — | 6.994 | 2.375 | 1.606 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.346 |  | — | — | 0.609 | 0.319 | 0.082 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 2.467 |  | — | — | 0.726 | 0.215 | 0.259 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.459 |  | — | — | 0.285 | 0.227 | 0.255 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.610 |  | — | — | 0.349 | 0.314 | 0.313 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 4.033 |  | — | — | 1.947 | 0.499 | 0.279 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.251 |  | — | — | 1.463 | 0.350 | 0.267 |
| npugraph_ex | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.083 |  | — | — | 0.989 | 0.369 | 0.207 |
| npugraph_ex | npugraph_ex 汇总 | 18.249 | 1.13x | — | — | 6.368 | 2.292 | 1.663 |
| TileLang Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_122407d0_kernel` | 4.202 |  | — | — | 0.280 | 0.442 | 1.272 |
| TileLang Ascend | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.586 |  | — | — | 1.407 | 0.333 | 0.198 |
| TileLang Ascend | TileLang Ascend 汇总 | 7.788 | 2.66x | — | — | 1.687 | 0.775 | 1.471 |
| TileLang PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_a78e1db8_kernel` | 3.289 |  | — | — | 0.257 | 0.427 | 0.940 |
| TileLang PTO | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.043 |  | — | — | 1.241 | 0.326 | 0.193 |
| TileLang PTO | TileLang PTO 汇总 | 6.333 | 3.27x | — | — | 1.497 | 0.754 | 1.133 |

### 第 12 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 16.766 | 1.00x | 13.054 | 8.425 | 5.451 | 0.001 | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 16.429 | 1.02x | 13.038 | 8.406 | 5.149 | 0.001 | — |
| TileLang Ascend | `tl_mm_77b52018_kernel` | 14.904 | 1.12x | 12.990 | 0.509 | 8.353 | 0.001 | — |
| TileLang PTO | `tl_mm_f9a2fe57_kernel` | 14.778 | 1.13x | 12.958 | 0.516 | 8.613 | 0.001 | — |

### 第 17 组 · scaled_dot_product_attention + transpose + flatten

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot` | 1.889 |  | — | — | 0.154 | 0.283 | 0.200 |
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 14.810 |  | — | — | 2.874 | 0.010 | 4.762 |
| Eager | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 18.013 |  | 10.858 | 0.405 | 2.027 | 0.818 | 0.942 |
| Eager | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 5.236 |  | — | — | 0.858 | 0.003 | 2.102 |
| Eager | 单算子汇总 | 39.949 | 1.00x | 10.858 | 0.405 | 5.914 | 1.114 | 8.006 |
| npugraph_ex | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot` | 2.169 |  | — | — | 0.289 | 0.261 | 0.240 |
| npugraph_ex | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 13.553 |  | — | — | 2.133 | 0.010 | 4.788 |
| npugraph_ex | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 17.659 |  | 10.663 | 0.398 | 2.014 | 0.884 | 1.006 |
| npugraph_ex | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 4.335 |  | — | — | 0.546 | 0.003 | 1.909 |
| npugraph_ex | npugraph_ex 汇总 | 37.717 | 1.06x | 10.663 | 0.398 | 4.982 | 1.158 | 7.943 |
| TileLang Ascend | `tl_logical_not_07b7d0af_kernel` | 2.045 |  | — | — | 0.184 | 0.469 | 0.113 |
| TileLang Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 18.656 |  | 10.894 | 0.406 | 2.501 | 0.985 | 0.975 |
| TileLang Ascend | TileLang Ascend 汇总 | 20.701 | 1.93x | 10.894 | 0.406 | 2.686 | 1.454 | 1.088 |
| TileLang PTO | `tl_logical_not_160190b7_kernel` | 2.158 |  | — | — | 0.174 | 0.431 | 0.143 |
| TileLang PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 18.324 |  | 10.835 | 0.404 | 2.403 | 1.009 | 0.994 |
| TileLang PTO | TileLang PTO 汇总 | 20.481 | 1.95x | 10.835 | 0.404 | 2.577 | 1.441 | 1.137 |

### 第 18 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 29.245 | 1.00x | 25.419 | 16.725 | 10.653 | 0.001 | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 29.287 | 1.00x | 25.445 | 16.787 | 10.365 | 0.001 | — |
| TileLang Ascend | `tl_mm_20367e4f_kernel` | 27.624 | 1.06x | 25.544 | 0.553 | 17.692 | 0.001 | — |
| TileLang PTO | `tl_mm_515a7b0c_kernel` | 27.713 | 1.06x | 25.523 | 0.583 | 18.595 | 0.001 | — |

### 第 19 组 · add + square + mean + add + rsqrt + mul + mul + add

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.871 |  | — | — | 0.993 | 0.678 | 0.157 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.593 |  | — | — | 0.246 | 0.364 | 0.081 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.644 |  | — | — | 0.921 | 0.201 | 0.235 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.494 |  | — | — | 0.122 | 0.223 | 0.130 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.391 |  | — | — | 0.120 | 0.098 | 0.087 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.043 |  | — | — | 1.791 | 0.342 | 0.252 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.470 |  | — | — | 1.029 | 0.416 | 0.426 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.677 |  | — | — | 0.810 | 0.639 | 0.154 |
| Eager | 单算子汇总 | 23.184 | 1.00x | — | — | 6.031 | 2.962 | 1.523 |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` | 2.528 |  | — | — | 0.957 | 0.653 | 0.156 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.118 |  | — | — | 0.277 | 0.226 | 0.092 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.143 |  | — | — | 0.770 | 0.188 | 0.231 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.102 |  | — | — | 0.123 | 0.095 | 0.150 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.188 |  | — | — | 0.114 | 0.092 | 0.116 |
| npugraph_ex | `aclnnMul_MulAiCore_Mul` | 3.608 |  | — | — | 1.588 | 0.355 | 0.258 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 2.819 |  | — | — | 0.745 | 0.286 | 0.424 |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` | 2.328 |  | — | — | 0.880 | 0.377 | 0.166 |
| npugraph_ex | npugraph_ex 汇总 | 19.834 | 1.17x | — | — | 5.454 | 2.272 | 1.592 |
| TileLang Ascend | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_66060d4c_kernel` | 4.916 |  | — | — | 0.921 | 1.146 | 1.471 |
| TileLang Ascend | `tl_add_add_7b425360_kernel` | 4.303 |  | — | — | 1.139 | 0.868 | 0.539 |
| TileLang Ascend | TileLang Ascend 汇总 | 9.219 | 2.51x | — | — | 2.060 | 2.013 | 2.011 |
| TileLang PTO | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_0a66146d_kernel` | 4.735 |  | — | — | 0.978 | 1.075 | 1.435 |
| TileLang PTO | `tl_add_add_76f73f02_kernel` | 4.522 |  | — | — | 0.917 | 0.846 | 0.592 |
| TileLang PTO | TileLang PTO 汇总 | 9.257 | 2.50x | — | — | 1.895 | 1.922 | 2.027 |

### 第 22 组 · Linear + silu + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 39.983 |  | 35.776 | 23.254 | 9.506 | 0.001 | — |
| Eager | `aclnnSilu_SiluAiCore_Swish` | 3.543 |  | — | — | 0.684 | 0.435 | 0.441 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.905 |  | — | — | 1.748 | 0.934 | 0.378 |
| Eager | 单算子汇总 | 47.431 | 1.00x | 35.776 | 23.254 | 11.938 | 1.370 | 0.819 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 39.775 |  | 35.551 | 23.122 | 8.771 | 0.001 | — |
| npugraph_ex | `aclnnSilu_SiluAiCore_Swish` | 3.360 |  | — | — | 0.684 | 0.448 | 0.439 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.830 |  | — | — | 1.864 | 0.593 | 0.391 |
| npugraph_ex | npugraph_ex 汇总 | 46.965 | 1.01x | 35.551 | 23.122 | 11.319 | 1.042 | 0.829 |
| TileLang Ascend | `tl_mm_18f4130e_kernel` | 39.588 |  | 35.958 | 1.621 | 18.065 | 0.001 | — |
| TileLang Ascend | `tl_neg_exp_add_div_mul_6634622e_kernel` | 5.560 |  | — | — | 2.239 | 2.335 | 2.657 |
| TileLang Ascend | TileLang Ascend 汇总 | 45.148 | 1.05x | 35.958 | 1.621 | 20.304 | 2.336 | 2.657 |
| TileLang PTO | `tl_mm_4dd1757b_kernel` | 39.343 |  | 35.856 | 1.463 | 19.324 | 0.001 | — |
| TileLang PTO | `tl_neg_exp_add_div_mul_ad976726_kernel` | 5.087 |  | — | — | 2.197 | 2.193 | 2.452 |
| TileLang PTO | TileLang PTO 汇总 | 44.430 | 1.07x | 35.856 | 1.463 | 21.521 | 2.194 | 2.452 |

### 第 23 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 39.358 | 1.00x | 35.531 | 22.871 | 8.721 | 0.001 | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 39.219 | 1.00x | 35.523 | 23.009 | 8.433 | 0.001 | — |
| TileLang Ascend | `tl_mm_18f4130e_kernel` | 38.719 | 1.02x | 35.792 | 1.371 | 16.533 | 0.001 | — |
| TileLang PTO | `tl_mm_4dd1757b_kernel` | 39.184 | 1.00x | 35.927 | 1.612 | 16.348 | 0.001 | — |

### 第 24 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 41.214 | 1.00x | 37.753 | 24.699 | 16.041 | 0.001 | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 41.335 | 1.00x | 37.787 | 24.802 | 16.031 | 0.001 | — |
| TileLang Ascend | `tl_mm_d0dcf733_kernel` | 40.611 | 1.01x | 37.971 | 0.616 | 29.504 | 0.001 | — |
| TileLang PTO | `tl_mm_99057651_kernel` | 40.235 | 1.02x | 37.941 | 0.633 | 30.204 | 0.001 | — |

## transformer/qwen3-0_6b-prefill-bf16

| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |
| --- | ---: | ---: | ---: |
| Eager | 51 | 196.759 | 1.00x |
| npugraph_ex | 53 | 184.288 | 1.07x |
| Triton | N/A | N/A | N/A |
| TileLang Ascend | 19 | 99.390 | 1.98x |
| TileLang PTO | 19 | 98.660 | 1.99x |

npugraph_ex 的图输入拷贝 10.207 μs 仅计入总表。 Triton 诊断失败，未列入分组。 TileLang Ascend 的图输入拷贝 10.306 μs 仅计入总表。 TileLang PTO 的图输入拷贝 10.355 μs 仅计入总表。

### 第 01 组 · float + square + mean + add + rsqrt + mul + to + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.077 |  | — | — | 0.217 | 0.304 | 0.278 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.791 |  | — | — | 0.227 | 0.369 | 0.074 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.525 |  | — | — | 0.922 | 0.192 | 0.229 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.476 |  | — | — | 0.118 | 0.095 | 0.139 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.448 |  | — | — | 0.115 | 0.096 | 0.089 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.023 |  | — | — | 1.797 | 0.341 | 0.251 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.406 |  | — | — | 0.241 | 0.358 | 0.312 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.448 |  | — | — | 0.833 | 0.236 | 0.570 |
| Eager | 单算子汇总 | 24.194 | 1.00x | — | — | 4.470 | 1.991 | 1.943 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 3.095 |  | — | — | 0.245 | 0.348 | 0.382 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.622 |  | — | — | 0.229 | 0.391 | 0.140 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.486 |  | — | — | 0.787 | 0.197 | 0.257 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.168 |  | — | — | 0.114 | 0.083 | 0.157 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.177 |  | — | — | 0.110 | 0.083 | 0.118 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.499 |  | — | — | 1.522 | 0.339 | 0.259 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 3.063 |  | — | — | 0.248 | 0.273 | 0.392 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 2.821 |  | — | — | 0.592 | 0.158 | 0.587 |
| npugraph_ex | npugraph_ex 汇总 | 21.931 | 1.10x | — | — | 3.847 | 1.871 | 2.292 |
| TileLang Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_d77ae12d_kernel` | 4.281 | 5.65x | — | — | 0.995 | 0.985 | 1.400 |
| TileLang PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_0a3fed5c_kernel` | 4.825 | 5.01x | — | — | 0.775 | 0.933 | 1.792 |

### 第 02 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 6.889 | 1.00x | 1.976 | 4.702 | 4.057 | 0.001 | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 6.127 | 1.12x | 1.923 | 3.961 | 3.469 | 0.001 | — |
| TileLang Ascend | `tl_mm_199fd140_kernel` | 6.225 | 1.11x | 2.176 | 0.626 | 4.361 | 0.001 | — |
| TileLang PTO | `tl_mm_b4b3caac_kernel` | 6.154 | 1.12x | 2.182 | 0.625 | 4.438 | 0.001 | — |

### 第 03 组 · view + float + square + mean + add + rsqrt + mul + to + mul + npu_rotary_mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 2.931 |  | — | — | 0.502 | 0.382 | 0.175 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.853 |  | — | — | 0.320 | 0.342 | 0.107 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.471 |  | — | — | 0.949 | 0.260 | 0.285 |
| Eager | `aclnnAdds_AddAiCore_Add` | 2.057 |  | — | — | 0.247 | 0.458 | 0.327 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.753 |  | — | — | 0.146 | 0.117 | 0.329 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.582 |  | — | — | 1.984 | 0.348 | 0.272 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.142 |  | — | — | 0.354 | 0.403 | 0.204 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.979 |  | — | — | 0.903 | 0.257 | 0.550 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.951 |  | — | — | 0.901 | 0.183 | 0.559 |
| Eager | 单算子汇总 | 28.720 | 1.00x | — | — | 6.306 | 2.750 | 2.809 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 3.053 |  | — | — | 0.549 | 0.371 | 0.252 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.471 |  | — | — | 0.332 | 0.256 | 0.110 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 2.963 |  | — | — | 0.760 | 0.213 | 0.307 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.538 |  | — | — | 0.257 | 0.194 | 0.283 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.434 |  | — | — | 0.143 | 0.109 | 0.340 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.959 |  | — | — | 1.702 | 0.354 | 0.277 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 2.471 |  | — | — | 0.369 | 0.407 | 0.229 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.349 |  | — | — | 0.642 | 0.174 | 0.567 |
| npugraph_ex | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.412 |  | — | — | 0.725 | 0.175 | 0.595 |
| npugraph_ex | npugraph_ex 汇总 | 24.650 | 1.17x | — | — | 5.479 | 2.253 | 2.961 |
| TileLang Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_4031ea61_kernel` | 3.706 |  | — | — | 0.509 | 0.462 | 1.522 |
| TileLang Ascend | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.641 |  | — | — | 1.149 | 0.340 | 0.499 |
| TileLang Ascend | TileLang Ascend 汇总 | 7.347 | 3.91x | — | — | 1.658 | 0.802 | 2.021 |
| TileLang PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_8361915e_kernel` | 3.520 |  | — | — | 0.480 | 0.455 | 1.375 |
| TileLang PTO | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.532 |  | — | — | 1.085 | 0.333 | 0.487 |
| TileLang PTO | TileLang PTO 汇总 | 7.052 | 4.07x | — | — | 1.565 | 0.788 | 1.862 |

### 第 04 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 5.458 | 1.00x | 1.140 | 3.383 | 2.761 | 0.001 | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 4.913 | 1.11x | 1.129 | 3.140 | 2.517 | 0.001 | — |
| TileLang Ascend | `tl_mm_85f87b75_kernel` | 4.133 | 1.32x | 1.360 | 0.429 | 2.662 | 0.001 | — |
| TileLang PTO | `tl_mm_f5b87d94_kernel` | 4.170 | 1.31x | 1.351 | 0.418 | 2.724 | 0.001 | — |

### 第 05 组 · view + float + square + mean + add + rsqrt + mul + to + mul + npu_rotary_mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 2.916 |  | — | — | 0.502 | 0.209 | 0.191 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.634 |  | — | — | 0.241 | 0.290 | 0.082 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.034 |  | — | — | 0.988 | 0.167 | 0.249 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.883 |  | — | — | 0.245 | 0.332 | 0.296 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.958 |  | — | — | 0.342 | 0.262 | 0.303 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.257 |  | — | — | 2.018 | 0.340 | 0.256 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.379 |  | — | — | 0.252 | 0.373 | 0.277 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.264 |  | — | — | 0.763 | 0.238 | 0.513 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.347 |  | — | — | 0.976 | 0.348 | 0.281 |
| Eager | 单算子汇总 | 26.670 | 1.00x | — | — | 6.326 | 2.559 | 2.448 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 2.510 |  | — | — | 0.514 | 0.335 | 0.162 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.249 |  | — | — | 0.249 | 0.308 | 0.093 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 2.546 |  | — | — | 0.669 | 0.233 | 0.255 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.434 |  | — | — | 0.275 | 0.223 | 0.246 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.693 |  | — | — | 0.318 | 0.265 | 0.309 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.736 |  | — | — | 1.716 | 0.357 | 0.263 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 2.728 |  | — | — | 0.258 | 0.378 | 0.318 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 2.682 |  | — | — | 0.527 | 0.169 | 0.525 |
| npugraph_ex | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2.725 |  | — | — | 0.853 | 0.245 | 0.274 |
| npugraph_ex | npugraph_ex 汇总 | 22.303 | 1.20x | — | — | 5.380 | 2.511 | 2.445 |
| TileLang Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_76821e74_kernel` | 3.803 |  | — | — | 0.301 | 0.427 | 1.383 |
| TileLang Ascend | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2.879 |  | — | — | 1.177 | 0.141 | 0.265 |
| TileLang Ascend | TileLang Ascend 汇总 | 6.682 | 3.99x | — | — | 1.478 | 0.568 | 1.648 |
| TileLang PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_9f186cbc_kernel` | 2.805 |  | — | — | 0.201 | 0.417 | 0.980 |
| TileLang PTO | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2.933 |  | — | — | 1.210 | 0.144 | 0.269 |
| TileLang PTO | TileLang PTO 汇总 | 5.738 | 4.65x | — | — | 1.411 | 0.561 | 1.250 |

### 第 06 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 5.429 | 1.00x | 1.134 | 3.388 | 2.770 | 0.001 | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 5.238 | 1.04x | 1.176 | 3.373 | 2.745 | 0.001 | — |
| TileLang Ascend | `tl_mm_85f87b75_kernel` | 4.155 | 1.31x | 1.378 | 0.398 | 2.846 | 0.001 | — |
| TileLang PTO | `tl_mm_f5b87d94_kernel` | 4.103 | 1.32x | 1.383 | 0.403 | 2.792 | 0.001 | — |

### 第 11 组 · scaled_dot_product_attention + transpose + flatten

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot` | 1.850 |  | — | — | 0.145 | 0.279 | 0.202 |
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 15.047 |  | — | — | 2.999 | 0.010 | 5.142 |
| Eager | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 9.421 |  | 1.063 | 0.574 | 1.525 | 0.432 | 1.475 |
| Eager | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 5.225 |  | — | — | 0.843 | 0.003 | 2.135 |
| Eager | 单算子汇总 | 31.543 | 1.00x | 1.063 | 0.574 | 5.512 | 0.724 | 8.954 |
| npugraph_ex | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot` | 1.789 |  | — | — | 0.271 | 0.342 | 0.225 |
| npugraph_ex | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 12.255 |  | — | — | 1.869 | 0.009 | 4.613 |
| npugraph_ex | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 9.001 |  | 1.026 | 0.551 | 1.564 | 0.433 | 1.479 |
| npugraph_ex | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 4.493 |  | — | — | 0.588 | 0.003 | 2.037 |
| npugraph_ex | npugraph_ex 汇总 | 27.538 | 1.15x | 1.026 | 0.551 | 4.293 | 0.787 | 8.354 |
| TileLang Ascend | `tl_logical_not_07b7d0af_kernel` | 2.863 |  | — | — | 0.187 | 0.528 | 0.204 |
| TileLang Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 8.765 |  | 0.995 | 0.538 | 1.676 | 0.666 | 1.529 |
| TileLang Ascend | TileLang Ascend 汇总 | 11.628 | 2.71x | 0.995 | 0.538 | 1.863 | 1.194 | 1.732 |
| TileLang PTO | `tl_logical_not_160190b7_kernel` | 2.089 |  | — | — | 0.180 | 0.508 | 0.123 |
| TileLang PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 8.952 |  | 1.012 | 0.546 | 1.697 | 0.688 | 1.527 |
| TileLang PTO | TileLang PTO 汇总 | 11.041 | 2.86x | 1.012 | 0.546 | 1.877 | 1.197 | 1.650 |

### 第 12 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.625 | 1.00x | 2.240 | 2.606 | 5.002 | 0.001 | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.046 | 1.08x | 2.179 | 2.644 | 4.659 | 0.001 | — |
| TileLang Ascend | `tl_mm_b0e1869d_kernel` | 7.146 | 1.07x | 2.617 | 0.376 | 5.297 | 0.001 | — |
| TileLang PTO | `tl_mm_ff0b3395_kernel` | 7.050 | 1.08x | 2.618 | 0.390 | 5.616 | 0.001 | — |

### 第 13 组 · add + float + square + mean + add + rsqrt + mul + to + mul + add

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.726 |  | — | — | 0.851 | 0.646 | 0.370 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 2.979 |  | — | — | 0.235 | 0.346 | 0.248 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.480 |  | — | — | 0.247 | 0.342 | 0.087 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.665 |  | — | — | 0.853 | 0.193 | 0.240 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.523 |  | — | — | 0.117 | 0.251 | 0.142 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.414 |  | — | — | 0.116 | 0.096 | 0.088 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.982 |  | — | — | 1.781 | 0.337 | 0.248 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.221 |  | — | — | 0.241 | 0.360 | 0.290 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.502 |  | — | — | 0.874 | 0.239 | 0.576 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.754 |  | — | — | 0.854 | 0.648 | 0.370 |
| Eager | 单算子汇总 | 29.245 | 1.00x | — | — | 6.170 | 3.459 | 2.659 |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` | 2.283 |  | — | — | 0.874 | 0.572 | 0.456 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 2.547 |  | — | — | 0.243 | 0.443 | 0.231 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.196 |  | — | — | 0.252 | 0.416 | 0.101 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.332 |  | — | — | 0.706 | 0.194 | 0.239 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.211 |  | — | — | 0.124 | 0.099 | 0.155 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.187 |  | — | — | 0.122 | 0.100 | 0.107 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.507 |  | — | — | 1.532 | 0.340 | 0.258 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 2.913 |  | — | — | 0.244 | 0.357 | 0.310 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 2.843 |  | — | — | 0.584 | 0.159 | 0.590 |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` | 2.166 |  | — | — | 0.884 | 0.283 | 0.460 |
| npugraph_ex | npugraph_ex 汇总 | 25.186 | 1.16x | — | — | 5.564 | 2.963 | 2.906 |
| TileLang Ascend | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_b11b56cf_kernel` | 4.328 |  | — | — | 1.085 | 0.980 | 1.473 |
| TileLang Ascend | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_2ff50c8d_kernel` | 3.286 |  | — | — | 0.699 | 0.803 | 0.575 |
| TileLang Ascend | TileLang Ascend 汇总 | 7.614 | 3.84x | — | — | 1.783 | 1.783 | 2.048 |
| TileLang PTO | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_bd116b2d_kernel` | 5.218 |  | — | — | 0.888 | 0.969 | 2.245 |
| TileLang PTO | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_9e71afdf_kernel` | 4.103 |  | — | — | 0.664 | 0.882 | 1.119 |
| TileLang PTO | TileLang PTO 汇总 | 9.321 | 3.14x | — | — | 1.553 | 1.851 | 3.365 |

### 第 14 组 · Linear + silu + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.915 |  | 2.423 | 3.055 | 4.227 | 0.001 | — |
| Eager | `aclnnSilu_SiluAiCore_Swish` | 3.290 |  | — | — | 0.485 | 0.347 | 0.542 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.021 |  | — | — | 1.032 | 0.696 | 0.710 |
| Eager | 单算子汇总 | 14.226 | 1.00x | 2.423 | 3.055 | 5.744 | 1.044 | 1.252 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.443 |  | 2.418 | 3.010 | 3.903 | 0.001 | — |
| npugraph_ex | `aclnnSilu_SiluAiCore_Swish` | 2.988 |  | — | — | 0.528 | 0.365 | 0.552 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 2.472 |  | — | — | 1.112 | 0.373 | 0.737 |
| npugraph_ex | npugraph_ex 汇总 | 12.903 | 1.10x | 2.418 | 3.010 | 5.544 | 0.739 | 1.288 |
| TileLang Ascend | `tl_mm_1ce5ad41_kernel` | 6.838 |  | 2.903 | 0.712 | 4.447 | 0.001 | — |
| TileLang Ascend | `tl_cast_cast_neg_exp_add_div_cast_cast_cast_6560235c_kernel` | 6.191 |  | — | — | 2.161 | 2.742 | 3.174 |
| TileLang Ascend | TileLang Ascend 汇总 | 13.029 | 1.09x | 2.903 | 0.712 | 6.608 | 2.743 | 3.174 |
| TileLang PTO | `tl_mm_781bfb8b_kernel` | 6.769 |  | 2.891 | 0.721 | 4.717 | 0.001 | — |
| TileLang PTO | `tl_cast_cast_neg_exp_add_div_cast_cast_cast_bb9560d5_kernel` | 5.267 |  | — | — | 2.130 | 2.606 | 2.933 |
| TileLang PTO | TileLang PTO 汇总 | 12.037 | 1.18x | 2.891 | 0.721 | 6.847 | 2.607 | 2.933 |

### 第 15 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.509 | 1.00x | 2.429 | 2.975 | 3.923 | 0.001 | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.187 | 1.04x | 2.444 | 3.065 | 3.737 | 0.001 | — |
| TileLang Ascend | `tl_mm_1ce5ad41_kernel` | 5.712 | 1.31x | 2.818 | 0.736 | 3.834 | 0.001 | — |
| TileLang PTO | `tl_mm_781bfb8b_kernel` | 5.747 | 1.31x | 2.882 | 0.750 | 3.883 | 0.001 | — |

### 第 16 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 9.250 | 1.00x | 3.273 | 2.475 | 6.628 | 0.001 | — |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 9.058 | 1.02x | 3.244 | 2.539 | 6.462 | 0.001 | — |
| TileLang Ascend | `tl_mm_d0f45704_kernel` | 11.132 | 0.83x | 3.711 | 0.383 | 9.647 | 0.001 | — |
| TileLang PTO | `tl_mm_58806232_kernel` | 11.068 | 0.84x | 3.664 | 0.395 | 9.699 | 0.001 | — |
