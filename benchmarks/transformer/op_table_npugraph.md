# 算子分析表格 · transformer · ACLGraph

[ACLGraph 性能报告](report_npugraph.md)

总表和分组均取诊断采集的每次 forward 均值。算子个数按 kernel 执行次数统计。组号沿用[详细报告](op_analysis_npugraph.md)，省略无设备任务的组。

加速比 = 同一测例或组内的 Eager kernel 总耗时 / 该后端 kernel 总耗时。耗时先汇总再取三位小数。

MTE2、MTE3、SCALAR 分别合计 Cube 和 Vector 的同名流水线耗时。— 表示不适用，N/A 表示数据缺失。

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

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5.258 | 1.00x | — | — | — | 0.992 | 1.675 | 0.424 | 2.693 |
| npugraph_ex | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5.747 | 0.92x | — | — | — | 1.514 | 1.648 | 0.515 | 1.980 |
| TileLang Ascend | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_51b31d04_kernel` | 2.702 | 1.95x | — | — | — | 0.241 | 0.445 | 0.894 | 0.176 |
| TileLang PTO | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_f793dcf6_kernel` | 2.683 | 1.96x | — | — | — | 0.237 | 0.451 | 0.872 | 0.185 |

### 第 02 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.176 | 1.00x | 4.087 | 5.273 | 0.853 | 2.549 | 0.001 | — | 1.644 |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.979 | 1.03x | 4.044 | 4.896 | 0.844 | 2.140 | 0.001 | — | 1.269 |
| TileLang Ascend | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.132 | 1.01x | 4.006 | 5.057 | 0.836 | 2.698 | 0.001 | — | 1.258 |
| TileLang PTO | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.126 | 1.01x | 4.029 | 5.038 | 0.841 | 2.610 | 0.001 | — | 1.267 |

### 第 05 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.038 | 1.00x | 4.112 | 5.106 | 0.858 | 2.163 | 0.001 | — | 1.673 |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.570 | 1.07x | 4.076 | 4.949 | 0.850 | 1.971 | 0.001 | — | 1.357 |
| TileLang Ascend | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.546 | 1.08x | 4.064 | 4.930 | 0.848 | 1.978 | 0.001 | — | 1.357 |
| TileLang PTO | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.585 | 1.07x | 4.079 | 4.963 | 0.851 | 1.990 | 0.001 | — | 1.362 |

### 第 08 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.037 | 1.00x | 4.106 | 5.114 | 0.857 | 2.173 | 0.001 | — | 1.662 |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.566 | 1.07x | 4.081 | 4.942 | 0.851 | 1.937 | 0.001 | — | 1.364 |
| TileLang Ascend | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.599 | 1.07x | 4.086 | 4.955 | 0.852 | 1.955 | 0.001 | — | 1.376 |
| TileLang PTO | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.583 | 1.07x | 4.077 | 4.963 | 0.851 | 2.004 | 0.001 | — | 1.364 |

### 第 11 组 · scaled_dot_product_attention + transpose + reshape

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 11.488 |  | — | — | — | 3.016 | 0.010 | 2.144 | 5.285 |
| Eager | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 6.398 |  | 1.405 | 0.149 | 0.216 | 0.816 | 0.523 | 0.272 | 6.841 |
| Eager | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 4.363 |  | — | — | — | 0.975 | 0.003 | 1.031 | 1.842 |
| Eager | 单算子汇总 | 22.249 | 1.00x | 1.405 | 0.149 | 0.216 | 4.806 | 0.537 | 3.446 | 13.967 |
| npugraph_ex | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 10.077 |  | — | — | — | 1.806 | 0.009 | 2.098 | 4.508 |
| npugraph_ex | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 6.025 |  | 1.356 | 0.144 | 0.209 | 0.762 | 0.649 | 0.272 | 6.416 |
| npugraph_ex | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 3.613 |  | — | — | — | 0.619 | 0.003 | 0.984 | 1.494 |
| npugraph_ex | npugraph_ex 汇总 | 19.715 | 1.13x | 1.356 | 0.144 | 0.209 | 3.187 | 0.661 | 3.355 | 12.418 |
| TileLang Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 5.877 | 3.79x | 1.339 | 0.142 | 0.206 | 0.622 | 0.646 | 0.273 | 6.351 |
| TileLang PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 5.886 | 3.78x | 1.346 | 0.143 | 0.207 | 0.630 | 0.643 | 0.274 | 6.357 |

### 第 12 组 · Linear + add + layer_norm + Linear + add

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.211 |  | 4.096 | 5.289 | 0.855 | 2.573 | 0.001 | — | 1.658 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.756 |  | — | — | — | 0.831 | 0.627 | 0.092 | 0.974 |
| Eager | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5.482 |  | — | — | — | 1.017 | 1.889 | 0.541 | 2.425 |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 18.360 |  | 15.373 | 16.375 | 3.268 | 11.836 | 0.001 | — | 2.901 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.357 |  | — | — | — | 0.683 | 0.555 | 0.107 | 1.144 |
| Eager | 单算子汇总 | 36.167 | 1.00x | 19.469 | 21.664 | 4.123 | 16.939 | 3.073 | 0.740 | 9.102 |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.750 |  | 4.043 | 5.120 | 0.843 | 2.421 | 0.001 | — | 1.355 |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` | 2.517 |  | — | — | — | 0.880 | 0.646 | 0.091 | 0.475 |
| npugraph_ex | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5.499 |  | — | — | — | 1.041 | 1.613 | 0.824 | 1.971 |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 18.242 |  | 15.372 | 16.076 | 3.268 | 10.442 | 0.001 | — | 2.591 |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` | 1.751 |  | — | — | — | 0.714 | 0.279 | 0.101 | 0.676 |
| npugraph_ex | npugraph_ex 汇总 | 34.759 | 1.04x | 19.415 | 21.195 | 4.111 | 15.497 | 2.540 | 1.016 | 7.069 |
| TileLang Ascend | `aclnnMm_MatMulV3Common_MatMulV3` | 6.774 |  | 4.127 | 5.021 | 0.858 | 2.279 | 0.001 | — | 1.383 |
| TileLang Ascend | `tl_add_add_sum_div_add_add_sub_square_sum_a_98a2b272_kernel` | 2.882 |  | — | — | — | 0.480 | 0.460 | 0.817 | 0.189 |
| TileLang Ascend | `aclnnMm_MatMulV3Common_MatMulV3` | 18.346 |  | 15.299 | 16.180 | 3.249 | 12.536 | 0.001 | — | 2.578 |
| TileLang Ascend | `tl_add_add_add_add_f44e63c6_kernel` | 2.876 |  | — | — | — | 0.552 | 0.501 | 0.122 | 0.228 |
| TileLang Ascend | TileLang Ascend 汇总 | 30.878 | 1.17x | 19.426 | 21.201 | 4.107 | 15.848 | 0.962 | 0.940 | 4.377 |
| TileLang PTO | `aclnnMm_MatMulV3Common_MatMulV3` | 6.799 |  | 4.131 | 5.045 | 0.859 | 2.279 | 0.001 | — | 1.386 |
| TileLang PTO | `tl_add_add_sum_div_add_add_sub_square_sum_a_8917ced8_kernel` | 4.152 |  | — | — | — | 0.541 | 0.515 | 1.704 | 0.201 |
| TileLang PTO | `aclnnMm_MatMulV3Common_MatMulV3` | 18.342 |  | 15.307 | 16.174 | 3.251 | 12.425 | 0.001 | — | 2.573 |
| TileLang PTO | `tl_add_add_add_add_0db21bab_kernel` | 2.418 |  | — | — | — | 0.502 | 0.465 | 0.124 | 0.197 |
| TileLang PTO | TileLang PTO 汇总 | 31.711 | 1.14x | 19.438 | 21.219 | 4.109 | 15.748 | 0.982 | 1.828 | 4.357 |

### 第 13 组 · Linear + mul + Sigmoid + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 17.751 |  | 13.518 | 11.537 | 1.614 | 3.878 | 0.001 | — | 2.290 |
| Eager | `aclnnMuls_MulAiCore_Mul` | 2.994 |  | — | — | — | 0.812 | 0.648 | 0.480 | 1.105 |
| Eager | `aclnnSigmoid_SigmoidAiCore_Sigmoid` | 3.310 |  | — | — | — | 0.963 | 0.208 | 0.262 | 1.314 |
| Eager | `aclnnMul_MulAiCore_Mul` | 2.303 |  | — | — | — | 0.709 | 0.376 | 0.199 | 1.144 |
| Eager | 单算子汇总 | 26.358 | 1.00x | 13.518 | 11.537 | 1.614 | 6.362 | 1.233 | 0.941 | 5.852 |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 17.340 |  | 13.480 | 11.537 | 1.604 | 3.505 | 0.001 | — | 1.925 |
| npugraph_ex | `aclnnMuls_MulAiCore_Mul` | 2.407 |  | — | — | — | 0.931 | 0.360 | 0.500 | 0.697 |
| npugraph_ex | `aclnnInplaceSigmoid_SigmoidAiCore_Sigmoid` | 3.150 |  | — | — | — | 0.650 | 0.205 | 0.301 | 0.847 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 1.927 |  | — | — | — | 0.694 | 0.628 | 0.192 | 0.618 |
| npugraph_ex | npugraph_ex 汇总 | 24.824 | 1.06x | 13.480 | 11.537 | 1.604 | 5.780 | 1.194 | 0.993 | 4.087 |
| TileLang Ascend | `aclnnMm_MatMulV3Common_MatMulV3` | 17.774 |  | 13.478 | 11.511 | 1.589 | 3.882 | 0.001 | — | 1.905 |
| TileLang Ascend | `tl_add_add_mul_sigmoid_mul_7511f1f5_kernel` | 3.894 |  | — | — | — | 0.966 | 1.280 | 1.641 | 0.290 |
| TileLang Ascend | TileLang Ascend 汇总 | 21.668 | 1.22x | 13.478 | 11.511 | 1.589 | 4.849 | 1.281 | 1.641 | 2.195 |
| TileLang PTO | `aclnnMm_MatMulV3Common_MatMulV3` | 17.846 |  | 13.490 | 11.547 | 1.599 | 4.022 | 0.001 | — | 1.900 |
| TileLang PTO | `tl_add_add_mul_sigmoid_mul_d2b43faa_kernel` | 4.285 |  | — | — | — | 0.960 | 1.182 | 1.492 | 0.235 |
| TileLang PTO | TileLang PTO 汇总 | 22.131 | 1.19x | 13.490 | 11.547 | 1.599 | 4.982 | 1.183 | 1.492 | 2.135 |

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

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.564 |  | — | — | — | 0.276 | 0.368 | 0.084 | 1.105 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.620 |  | — | — | — | 0.953 | 0.214 | 0.226 | 1.911 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.312 |  | — | — | — | 0.126 | 0.099 | 0.136 | 0.637 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.429 |  | — | — | — | 0.119 | 0.097 | 0.088 | 0.626 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.028 |  | — | — | — | 1.791 | 0.339 | 0.249 | 1.242 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.397 |  | — | — | — | 0.974 | 0.292 | 0.426 | 1.446 |
| Eager | 单算子汇总 | 17.350 | 1.00x | — | — | — | 4.240 | 1.409 | 1.210 | 6.968 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.549 |  | — | — | — | 0.263 | 0.188 | 0.159 | 0.366 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.358 |  | — | — | — | 0.725 | 0.189 | 0.251 | 1.490 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.206 |  | — | — | — | 0.130 | 0.105 | 0.155 | 0.403 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.188 |  | — | — | — | 0.127 | 0.105 | 0.103 | 0.277 |
| npugraph_ex | `aclnnMul_MulAiCore_Mul` | 3.743 |  | — | — | — | 1.592 | 0.356 | 0.262 | 1.039 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 2.799 |  | — | — | — | 0.702 | 0.272 | 0.437 | 1.164 |
| npugraph_ex | npugraph_ex 汇总 | 15.842 | 1.10x | — | — | — | 3.539 | 1.216 | 1.367 | 4.739 |
| TileLang Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_a9e829fa_kernel` | 3.837 | 4.52x | — | — | — | 0.821 | 0.920 | 1.000 | 0.260 |
| TileLang PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_aee30219_kernel` | 4.407 | 3.94x | — | — | — | 0.865 | 0.880 | 1.373 | 0.242 |

### 第 04 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 29.415 | 1.00x | 25.603 | 16.685 | 2.358 | 8.296 | 0.001 | — | 2.353 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 29.536 | 1.00x | 25.540 | 16.641 | 2.352 | 7.913 | 0.001 | — | 1.959 |
| TileLang Ascend | `tl_mm_977d9a89_kernel` | 28.915 | 1.02x | 25.555 | 1.219 | 3.618 | 16.073 | 0.001 | — | 0.724 |
| TileLang PTO | `tl_mm_03450305_kernel` | 28.793 | 1.02x | 25.587 | 1.223 | 3.597 | 16.290 | 0.001 | — | 0.919 |

### 第 05 组 · view + square + mean + add + rsqrt + mul + mul + npu_rotary_mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 3.113 |  | — | — | — | 0.613 | 0.507 | 0.115 | 1.430 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.591 |  | — | — | — | 0.947 | 0.277 | 0.258 | 1.730 |
| Eager | `aclnnAdds_AddAiCore_Add` | 2.062 |  | — | — | — | 0.247 | 0.486 | 0.320 | 0.893 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.724 |  | — | — | — | 0.153 | 0.116 | 0.328 | 0.608 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.540 |  | — | — | — | 1.971 | 0.344 | 0.267 | 1.456 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.971 |  | — | — | — | 1.764 | 0.473 | 0.272 | 1.376 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.507 |  | — | — | — | 1.123 | 0.418 | 0.445 | 1.917 |
| Eager | 单算子汇总 | 23.508 | 1.00x | — | — | — | 6.820 | 2.621 | 2.005 | 9.411 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.903 |  | — | — | — | 0.533 | 0.448 | 0.128 | 0.340 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 2.981 |  | — | — | — | 0.741 | 0.220 | 0.340 | 1.301 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.520 |  | — | — | — | 0.279 | 0.222 | 0.275 | 0.557 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.474 |  | — | — | — | 0.155 | 0.126 | 0.332 | 0.277 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 4.072 |  | — | — | — | 1.724 | 0.476 | 0.274 | 1.133 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.299 |  | — | — | — | 1.456 | 0.349 | 0.276 | 1.145 |
| npugraph_ex | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.804 |  | — | — | — | 0.976 | 0.403 | 0.460 | 1.334 |
| npugraph_ex | npugraph_ex 汇总 | 20.053 | 1.17x | — | — | — | 5.864 | 2.244 | 2.084 | 6.087 |
| TileLang Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_667a503a_kernel` | 4.760 |  | — | — | — | 0.689 | 0.549 | 1.443 | 0.259 |
| TileLang Ascend | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.487 |  | — | — | — | 1.387 | 0.386 | 0.471 | 1.276 |
| TileLang Ascend | TileLang Ascend 汇总 | 9.247 | 2.54x | — | — | — | 2.076 | 0.935 | 1.914 | 1.535 |
| TileLang PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_531db6e8_kernel` | 3.678 |  | — | — | — | 0.615 | 0.500 | 1.167 | 0.175 |
| TileLang PTO | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.295 |  | — | — | — | 1.342 | 0.400 | 0.440 | 1.233 |
| TileLang PTO | TileLang PTO 汇总 | 7.974 | 2.95x | — | — | — | 1.957 | 0.900 | 1.607 | 1.407 |

### 第 08 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 16.625 | 1.00x | 13.019 | 8.409 | 1.734 | 5.413 | 0.001 | — | 2.130 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 16.269 | 1.02x | 12.943 | 8.432 | 1.724 | 5.075 | 0.001 | — | 1.871 |
| TileLang Ascend | `tl_mm_77b52018_kernel` | 15.588 | 1.07x | 13.148 | 0.643 | 1.878 | 7.873 | 0.001 | — | 0.456 |
| TileLang PTO | `tl_mm_f9a2fe57_kernel` | 15.282 | 1.09x | 13.017 | 0.634 | 1.880 | 8.779 | 0.001 | — | 0.452 |

### 第 09 组 · view + square + mean + add + rsqrt + mul + mul + npu_rotary_mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.815 |  | — | — | — | 0.589 | 0.316 | 0.081 | 1.270 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 2.941 |  | — | — | — | 1.049 | 0.194 | 0.247 | 1.451 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.699 |  | — | — | — | 0.246 | 0.378 | 0.250 | 0.803 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.873 |  | — | — | — | 0.338 | 0.306 | 0.303 | 0.581 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.990 |  | — | — | — | 2.083 | 0.339 | 0.258 | 1.276 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.650 |  | — | — | — | 1.646 | 0.469 | 0.256 | 1.201 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.736 |  | — | — | — | 1.042 | 0.372 | 0.211 | 2.182 |
| Eager | 单算子汇总 | 20.704 | 1.00x | — | — | — | 6.994 | 2.375 | 1.606 | 8.764 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.346 |  | — | — | — | 0.609 | 0.319 | 0.082 | 0.694 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 2.467 |  | — | — | — | 0.726 | 0.215 | 0.259 | 1.254 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.459 |  | — | — | — | 0.285 | 0.227 | 0.255 | 0.680 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.610 |  | — | — | — | 0.349 | 0.314 | 0.313 | 0.255 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 4.033 |  | — | — | — | 1.947 | 0.499 | 0.279 | 1.282 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.251 |  | — | — | — | 1.463 | 0.350 | 0.267 | 1.103 |
| npugraph_ex | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.083 |  | — | — | — | 0.989 | 0.369 | 0.207 | 1.583 |
| npugraph_ex | npugraph_ex 汇总 | 18.249 | 1.13x | — | — | — | 6.368 | 2.292 | 1.663 | 6.851 |
| TileLang Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_122407d0_kernel` | 4.202 |  | — | — | — | 0.280 | 0.442 | 1.272 | 0.290 |
| TileLang Ascend | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.586 |  | — | — | — | 1.407 | 0.333 | 0.198 | 1.673 |
| TileLang Ascend | TileLang Ascend 汇总 | 7.788 | 2.66x | — | — | — | 1.687 | 0.775 | 1.471 | 1.963 |
| TileLang PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_a78e1db8_kernel` | 3.289 |  | — | — | — | 0.257 | 0.427 | 0.940 | 0.287 |
| TileLang PTO | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.043 |  | — | — | — | 1.241 | 0.326 | 0.193 | 1.300 |
| TileLang PTO | TileLang PTO 汇总 | 6.333 | 3.27x | — | — | — | 1.497 | 0.754 | 1.133 | 1.587 |

### 第 12 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 16.766 | 1.00x | 13.054 | 8.425 | 1.739 | 5.451 | 0.001 | — | 2.195 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 16.429 | 1.02x | 13.038 | 8.406 | 1.737 | 5.149 | 0.001 | — | 2.010 |
| TileLang Ascend | `tl_mm_77b52018_kernel` | 14.904 | 1.12x | 12.990 | 0.509 | 1.858 | 8.353 | 0.001 | — | 0.646 |
| TileLang PTO | `tl_mm_f9a2fe57_kernel` | 14.778 | 1.13x | 12.958 | 0.516 | 1.861 | 8.613 | 0.001 | — | 0.534 |

### 第 17 组 · scaled_dot_product_attention + transpose + flatten

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot` | 1.889 |  | — | — | — | 0.154 | 0.283 | 0.200 | 0.631 |
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 14.810 |  | — | — | — | 2.874 | 0.010 | 4.762 | 5.255 |
| Eager | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 18.013 |  | 10.858 | 0.405 | 0.812 | 2.027 | 0.818 | 0.942 | 8.494 |
| Eager | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 5.236 |  | — | — | — | 0.858 | 0.003 | 2.102 | 1.714 |
| Eager | 单算子汇总 | 39.949 | 1.00x | 10.858 | 0.405 | 0.812 | 5.914 | 1.114 | 8.006 | 16.095 |
| npugraph_ex | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot` | 2.169 |  | — | — | — | 0.289 | 0.261 | 0.240 | 0.367 |
| npugraph_ex | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 13.553 |  | — | — | — | 2.133 | 0.010 | 4.788 | 4.979 |
| npugraph_ex | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 17.659 |  | 10.663 | 0.398 | 0.797 | 2.014 | 0.884 | 1.006 | 8.190 |
| npugraph_ex | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 4.335 |  | — | — | — | 0.546 | 0.003 | 1.909 | 1.352 |
| npugraph_ex | npugraph_ex 汇总 | 37.717 | 1.06x | 10.663 | 0.398 | 0.797 | 4.982 | 1.158 | 7.943 | 14.889 |
| TileLang Ascend | `tl_logical_not_07b7d0af_kernel` | 2.045 |  | — | — | — | 0.184 | 0.469 | 0.113 | 0.224 |
| TileLang Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 18.656 |  | 10.894 | 0.406 | 0.797 | 2.501 | 0.985 | 0.975 | 8.605 |
| TileLang Ascend | TileLang Ascend 汇总 | 20.701 | 1.93x | 10.894 | 0.406 | 0.797 | 2.686 | 1.454 | 1.088 | 8.829 |
| TileLang PTO | `tl_logical_not_160190b7_kernel` | 2.158 |  | — | — | — | 0.174 | 0.431 | 0.143 | 0.386 |
| TileLang PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 18.324 |  | 10.835 | 0.404 | 0.795 | 2.403 | 1.009 | 0.994 | 8.548 |
| TileLang PTO | TileLang PTO 汇总 | 20.481 | 1.95x | 10.835 | 0.404 | 0.795 | 2.577 | 1.441 | 1.137 | 8.934 |

### 第 18 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 29.245 | 1.00x | 25.419 | 16.725 | 3.406 | 10.653 | 0.001 | — | 3.044 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 29.287 | 1.00x | 25.445 | 16.787 | 3.409 | 10.365 | 0.001 | — | 2.741 |
| TileLang Ascend | `tl_mm_20367e4f_kernel` | 27.624 | 1.06x | 25.544 | 0.553 | 3.561 | 17.692 | 0.001 | — | 0.624 |
| TileLang PTO | `tl_mm_515a7b0c_kernel` | 27.713 | 1.06x | 25.523 | 0.583 | 3.574 | 18.595 | 0.001 | — | 0.801 |

### 第 19 组 · add + square + mean + add + rsqrt + mul + mul + add

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.871 |  | — | — | — | 0.993 | 0.678 | 0.157 | 0.762 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.593 |  | — | — | — | 0.246 | 0.364 | 0.081 | 1.171 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.644 |  | — | — | — | 0.921 | 0.201 | 0.235 | 1.924 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.494 |  | — | — | — | 0.122 | 0.223 | 0.130 | 0.706 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.391 |  | — | — | — | 0.120 | 0.098 | 0.087 | 0.587 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.043 |  | — | — | — | 1.791 | 0.342 | 0.252 | 1.262 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.470 |  | — | — | — | 1.029 | 0.416 | 0.426 | 1.398 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.677 |  | — | — | — | 0.810 | 0.639 | 0.154 | 0.829 |
| Eager | 单算子汇总 | 23.184 | 1.00x | — | — | — | 6.031 | 2.962 | 1.523 | 8.638 |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` | 2.528 |  | — | — | — | 0.957 | 0.653 | 0.156 | 0.462 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.118 |  | — | — | — | 0.277 | 0.226 | 0.092 | 0.628 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.143 |  | — | — | — | 0.770 | 0.188 | 0.231 | 1.589 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.102 |  | — | — | — | 0.123 | 0.095 | 0.150 | 0.413 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.188 |  | — | — | — | 0.114 | 0.092 | 0.116 | 0.290 |
| npugraph_ex | `aclnnMul_MulAiCore_Mul` | 3.608 |  | — | — | — | 1.588 | 0.355 | 0.258 | 1.036 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 2.819 |  | — | — | — | 0.745 | 0.286 | 0.424 | 1.152 |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` | 2.328 |  | — | — | — | 0.880 | 0.377 | 0.166 | 0.482 |
| npugraph_ex | npugraph_ex 汇总 | 19.834 | 1.17x | — | — | — | 5.454 | 2.272 | 1.592 | 6.052 |
| TileLang Ascend | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_66060d4c_kernel` | 4.916 |  | — | — | — | 0.921 | 1.146 | 1.471 | 0.313 |
| TileLang Ascend | `tl_add_add_7b425360_kernel` | 4.303 |  | — | — | — | 1.139 | 0.868 | 0.539 | 0.320 |
| TileLang Ascend | TileLang Ascend 汇总 | 9.219 | 2.51x | — | — | — | 2.060 | 2.013 | 2.011 | 0.632 |
| TileLang PTO | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_0a66146d_kernel` | 4.735 |  | — | — | — | 0.978 | 1.075 | 1.435 | 0.527 |
| TileLang PTO | `tl_add_add_76f73f02_kernel` | 4.522 |  | — | — | — | 0.917 | 0.846 | 0.592 | 0.413 |
| TileLang PTO | TileLang PTO 汇总 | 9.257 | 2.50x | — | — | — | 1.895 | 1.922 | 2.027 | 0.940 |

### 第 22 组 · Linear + silu + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 39.983 |  | 35.776 | 23.254 | 2.682 | 9.506 | 0.001 | — | 2.352 |
| Eager | `aclnnSilu_SiluAiCore_Swish` | 3.543 |  | — | — | — | 0.684 | 0.435 | 0.441 | 0.792 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.905 |  | — | — | — | 1.748 | 0.934 | 0.378 | 0.838 |
| Eager | 单算子汇总 | 47.431 | 1.00x | 35.776 | 23.254 | 2.682 | 11.938 | 1.370 | 0.819 | 3.983 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 39.775 |  | 35.551 | 23.122 | 2.665 | 8.771 | 0.001 | — | 2.004 |
| npugraph_ex | `aclnnSilu_SiluAiCore_Swish` | 3.360 |  | — | — | — | 0.684 | 0.448 | 0.439 | 0.327 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.830 |  | — | — | — | 1.864 | 0.593 | 0.391 | 0.471 |
| npugraph_ex | npugraph_ex 汇总 | 46.965 | 1.01x | 35.551 | 23.122 | 2.665 | 11.319 | 1.042 | 0.829 | 2.803 |
| TileLang Ascend | `tl_mm_18f4130e_kernel` | 39.588 |  | 35.958 | 1.621 | 4.230 | 18.065 | 0.001 | — | 0.628 |
| TileLang Ascend | `tl_neg_exp_add_div_mul_6634622e_kernel` | 5.560 |  | — | — | — | 2.239 | 2.335 | 2.657 | 0.575 |
| TileLang Ascend | TileLang Ascend 汇总 | 45.148 | 1.05x | 35.958 | 1.621 | 4.230 | 20.304 | 2.336 | 2.657 | 1.203 |
| TileLang PTO | `tl_mm_4dd1757b_kernel` | 39.343 |  | 35.856 | 1.463 | 4.218 | 19.324 | 0.001 | — | 0.862 |
| TileLang PTO | `tl_neg_exp_add_div_mul_ad976726_kernel` | 5.087 |  | — | — | — | 2.197 | 2.193 | 2.452 | 0.551 |
| TileLang PTO | TileLang PTO 汇总 | 44.430 | 1.07x | 35.856 | 1.463 | 4.218 | 21.521 | 2.194 | 2.452 | 1.412 |

### 第 23 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 39.358 | 1.00x | 35.531 | 22.871 | 2.663 | 8.721 | 0.001 | — | 2.289 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 39.219 | 1.00x | 35.523 | 23.009 | 2.663 | 8.433 | 0.001 | — | 2.103 |
| TileLang Ascend | `tl_mm_18f4130e_kernel` | 38.719 | 1.02x | 35.792 | 1.371 | 4.228 | 16.533 | 0.001 | — | 0.746 |
| TileLang PTO | `tl_mm_4dd1757b_kernel` | 39.184 | 1.00x | 35.927 | 1.612 | 4.229 | 16.348 | 0.001 | — | 0.971 |

### 第 24 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 41.214 | 1.00x | 37.753 | 24.699 | 5.067 | 16.041 | 0.001 | — | 3.941 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 41.335 | 1.00x | 37.787 | 24.802 | 5.072 | 16.031 | 0.001 | — | 3.638 |
| TileLang Ascend | `tl_mm_d0dcf733_kernel` | 40.611 | 1.01x | 37.971 | 0.616 | 5.279 | 29.504 | 0.001 | — | 0.896 |
| TileLang PTO | `tl_mm_99057651_kernel` | 40.235 | 1.02x | 37.941 | 0.633 | 5.324 | 30.204 | 0.001 | — | 0.997 |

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

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.077 |  | — | — | — | 0.217 | 0.304 | 0.278 | 0.869 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.791 |  | — | — | — | 0.227 | 0.369 | 0.074 | 1.002 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.525 |  | — | — | — | 0.922 | 0.192 | 0.229 | 1.899 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.476 |  | — | — | — | 0.118 | 0.095 | 0.139 | 0.744 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.448 |  | — | — | — | 0.115 | 0.096 | 0.089 | 0.620 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.023 |  | — | — | — | 1.797 | 0.341 | 0.251 | 1.255 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.406 |  | — | — | — | 0.241 | 0.358 | 0.312 | 1.268 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.448 |  | — | — | — | 0.833 | 0.236 | 0.570 | 1.501 |
| Eager | 单算子汇总 | 24.194 | 1.00x | — | — | — | 4.470 | 1.991 | 1.943 | 9.158 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 3.095 |  | — | — | — | 0.245 | 0.348 | 0.382 | 0.515 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.622 |  | — | — | — | 0.229 | 0.391 | 0.140 | 0.341 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.486 |  | — | — | — | 0.787 | 0.197 | 0.257 | 1.583 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.168 |  | — | — | — | 0.114 | 0.083 | 0.157 | 0.414 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.177 |  | — | — | — | 0.110 | 0.083 | 0.118 | 0.284 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.499 |  | — | — | — | 1.522 | 0.339 | 0.259 | 1.022 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 3.063 |  | — | — | — | 0.248 | 0.273 | 0.392 | 0.504 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 2.821 |  | — | — | — | 0.592 | 0.158 | 0.587 | 1.230 |
| npugraph_ex | npugraph_ex 汇总 | 21.931 | 1.10x | — | — | — | 3.847 | 1.871 | 2.292 | 5.893 |
| TileLang Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_d77ae12d_kernel` | 4.281 | 5.65x | — | — | — | 0.995 | 0.985 | 1.400 | 0.683 |
| TileLang PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_0a3fed5c_kernel` | 4.825 | 5.01x | — | — | — | 0.775 | 0.933 | 1.792 | 0.709 |

### 第 02 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 6.889 | 1.00x | 1.976 | 4.702 | 1.224 | 4.057 | 0.001 | — | 1.914 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 6.127 | 1.12x | 1.923 | 3.961 | 1.191 | 3.469 | 0.001 | — | 1.411 |
| TileLang Ascend | `tl_mm_199fd140_kernel` | 6.225 | 1.11x | 2.176 | 0.626 | 1.805 | 4.361 | 0.001 | — | 0.317 |
| TileLang PTO | `tl_mm_b4b3caac_kernel` | 6.154 | 1.12x | 2.182 | 0.625 | 1.795 | 4.438 | 0.001 | — | 0.260 |

### 第 03 组 · view + float + square + mean + add + rsqrt + mul + to + mul + npu_rotary_mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 2.931 |  | — | — | — | 0.502 | 0.382 | 0.175 | 0.791 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.853 |  | — | — | — | 0.320 | 0.342 | 0.107 | 1.004 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.471 |  | — | — | — | 0.949 | 0.260 | 0.285 | 1.567 |
| Eager | `aclnnAdds_AddAiCore_Add` | 2.057 |  | — | — | — | 0.247 | 0.458 | 0.327 | 0.876 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.753 |  | — | — | — | 0.146 | 0.117 | 0.329 | 0.644 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.582 |  | — | — | — | 1.984 | 0.348 | 0.272 | 1.491 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.142 |  | — | — | — | 0.354 | 0.403 | 0.204 | 1.584 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.979 |  | — | — | — | 0.903 | 0.257 | 0.550 | 1.770 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.951 |  | — | — | — | 0.901 | 0.183 | 0.559 | 1.560 |
| Eager | 单算子汇总 | 28.720 | 1.00x | — | — | — | 6.306 | 2.750 | 2.809 | 11.286 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 3.053 |  | — | — | — | 0.549 | 0.371 | 0.252 | 0.472 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.471 |  | — | — | — | 0.332 | 0.256 | 0.110 | 0.351 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 2.963 |  | — | — | — | 0.760 | 0.213 | 0.307 | 1.320 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.538 |  | — | — | — | 0.257 | 0.194 | 0.283 | 0.580 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.434 |  | — | — | — | 0.143 | 0.109 | 0.340 | 0.283 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.959 |  | — | — | — | 1.702 | 0.354 | 0.277 | 1.161 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 2.471 |  | — | — | — | 0.369 | 0.407 | 0.229 | 0.803 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.349 |  | — | — | — | 0.642 | 0.174 | 0.567 | 1.417 |
| npugraph_ex | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.412 |  | — | — | — | 0.725 | 0.175 | 0.595 | 1.214 |
| npugraph_ex | npugraph_ex 汇总 | 24.650 | 1.17x | — | — | — | 5.479 | 2.253 | 2.961 | 7.601 |
| TileLang Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_4031ea61_kernel` | 3.706 |  | — | — | — | 0.509 | 0.462 | 1.522 | 0.199 |
| TileLang Ascend | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.641 |  | — | — | — | 1.149 | 0.340 | 0.499 | 1.200 |
| TileLang Ascend | TileLang Ascend 汇总 | 7.347 | 3.91x | — | — | — | 1.658 | 0.802 | 2.021 | 1.399 |
| TileLang PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_8361915e_kernel` | 3.520 |  | — | — | — | 0.480 | 0.455 | 1.375 | 0.179 |
| TileLang PTO | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.532 |  | — | — | — | 1.085 | 0.333 | 0.487 | 1.166 |
| TileLang PTO | TileLang PTO 汇总 | 7.052 | 4.07x | — | — | — | 1.565 | 0.788 | 1.862 | 1.344 |

### 第 04 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 5.458 | 1.00x | 1.140 | 3.383 | 0.908 | 2.761 | 0.001 | — | 1.818 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 4.913 | 1.11x | 1.129 | 3.140 | 0.900 | 2.517 | 0.001 | — | 1.516 |
| TileLang Ascend | `tl_mm_85f87b75_kernel` | 4.133 | 1.32x | 1.360 | 0.429 | 1.370 | 2.662 | 0.001 | — | 0.274 |
| TileLang PTO | `tl_mm_f5b87d94_kernel` | 4.170 | 1.31x | 1.351 | 0.418 | 1.373 | 2.724 | 0.001 | — | 0.275 |

### 第 05 组 · view + float + square + mean + add + rsqrt + mul + to + mul + npu_rotary_mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 2.916 |  | — | — | — | 0.502 | 0.209 | 0.191 | 1.220 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.634 |  | — | — | — | 0.241 | 0.290 | 0.082 | 1.052 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.034 |  | — | — | — | 0.988 | 0.167 | 0.249 | 1.405 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.883 |  | — | — | — | 0.245 | 0.332 | 0.296 | 0.877 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.958 |  | — | — | — | 0.342 | 0.262 | 0.303 | 0.565 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.257 |  | — | — | — | 2.018 | 0.340 | 0.256 | 1.278 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.379 |  | — | — | — | 0.252 | 0.373 | 0.277 | 1.749 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.264 |  | — | — | — | 0.763 | 0.238 | 0.513 | 1.466 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.347 |  | — | — | — | 0.976 | 0.348 | 0.281 | 1.788 |
| Eager | 单算子汇总 | 26.670 | 1.00x | — | — | — | 6.326 | 2.559 | 2.448 | 11.399 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 2.510 |  | — | — | — | 0.514 | 0.335 | 0.162 | 0.765 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.249 |  | — | — | — | 0.249 | 0.308 | 0.093 | 0.387 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 2.546 |  | — | — | — | 0.669 | 0.233 | 0.255 | 1.171 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.434 |  | — | — | — | 0.275 | 0.223 | 0.246 | 0.557 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.693 |  | — | — | — | 0.318 | 0.265 | 0.309 | 0.245 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.736 |  | — | — | — | 1.716 | 0.357 | 0.263 | 1.054 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 2.728 |  | — | — | — | 0.258 | 0.378 | 0.318 | 0.936 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 2.682 |  | — | — | — | 0.527 | 0.169 | 0.525 | 1.187 |
| npugraph_ex | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2.725 |  | — | — | — | 0.853 | 0.245 | 0.274 | 1.402 |
| npugraph_ex | npugraph_ex 汇总 | 22.303 | 1.20x | — | — | — | 5.380 | 2.511 | 2.445 | 7.704 |
| TileLang Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_76821e74_kernel` | 3.803 |  | — | — | — | 0.301 | 0.427 | 1.383 | 0.331 |
| TileLang Ascend | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2.879 |  | — | — | — | 1.177 | 0.141 | 0.265 | 1.319 |
| TileLang Ascend | TileLang Ascend 汇总 | 6.682 | 3.99x | — | — | — | 1.478 | 0.568 | 1.648 | 1.650 |
| TileLang PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_9f186cbc_kernel` | 2.805 |  | — | — | — | 0.201 | 0.417 | 0.980 | 0.193 |
| TileLang PTO | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2.933 |  | — | — | — | 1.210 | 0.144 | 0.269 | 1.337 |
| TileLang PTO | TileLang PTO 汇总 | 5.738 | 4.65x | — | — | — | 1.411 | 0.561 | 1.250 | 1.530 |

### 第 06 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 5.429 | 1.00x | 1.134 | 3.388 | 0.904 | 2.770 | 0.001 | — | 1.786 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 5.238 | 1.04x | 1.176 | 3.373 | 0.937 | 2.745 | 0.001 | — | 1.594 |
| TileLang Ascend | `tl_mm_85f87b75_kernel` | 4.155 | 1.31x | 1.378 | 0.398 | 1.419 | 2.846 | 0.001 | — | 0.444 |
| TileLang PTO | `tl_mm_f5b87d94_kernel` | 4.103 | 1.32x | 1.383 | 0.403 | 1.413 | 2.792 | 0.001 | — | 0.453 |

### 第 11 组 · scaled_dot_product_attention + transpose + flatten

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot` | 1.850 |  | — | — | — | 0.145 | 0.279 | 0.202 | 0.596 |
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 15.047 |  | — | — | — | 2.999 | 0.010 | 5.142 | 5.450 |
| Eager | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 9.421 |  | 1.063 | 0.574 | 0.504 | 1.525 | 0.432 | 1.475 | 10.058 |
| Eager | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 5.225 |  | — | — | — | 0.843 | 0.003 | 2.135 | 1.727 |
| Eager | 单算子汇总 | 31.543 | 1.00x | 1.063 | 0.574 | 0.504 | 5.512 | 0.724 | 8.954 | 17.832 |
| npugraph_ex | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot` | 1.789 |  | — | — | — | 0.271 | 0.342 | 0.225 | 0.283 |
| npugraph_ex | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 12.255 |  | — | — | — | 1.869 | 0.009 | 4.613 | 4.281 |
| npugraph_ex | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 9.001 |  | 1.026 | 0.551 | 0.487 | 1.564 | 0.433 | 1.479 | 9.444 |
| npugraph_ex | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 4.493 |  | — | — | — | 0.588 | 0.003 | 2.037 | 1.376 |
| npugraph_ex | npugraph_ex 汇总 | 27.538 | 1.15x | 1.026 | 0.551 | 0.487 | 4.293 | 0.787 | 8.354 | 15.384 |
| TileLang Ascend | `tl_logical_not_07b7d0af_kernel` | 2.863 |  | — | — | — | 0.187 | 0.528 | 0.204 | 0.252 |
| TileLang Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 8.765 |  | 0.995 | 0.538 | 0.472 | 1.676 | 0.666 | 1.529 | 9.063 |
| TileLang Ascend | TileLang Ascend 汇总 | 11.628 | 2.71x | 0.995 | 0.538 | 0.472 | 1.863 | 1.194 | 1.732 | 9.316 |
| TileLang PTO | `tl_logical_not_160190b7_kernel` | 2.089 |  | — | — | — | 0.180 | 0.508 | 0.123 | 0.192 |
| TileLang PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 8.952 |  | 1.012 | 0.546 | 0.480 | 1.697 | 0.688 | 1.527 | 9.125 |
| TileLang PTO | TileLang PTO 汇总 | 11.041 | 2.86x | 1.012 | 0.546 | 0.480 | 1.877 | 1.197 | 1.650 | 9.317 |

### 第 12 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.625 | 1.00x | 2.240 | 2.606 | 1.783 | 5.002 | 0.001 | — | 2.334 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.046 | 1.08x | 2.179 | 2.644 | 1.734 | 4.659 | 0.001 | — | 1.987 |
| TileLang Ascend | `tl_mm_b0e1869d_kernel` | 7.146 | 1.07x | 2.617 | 0.376 | 2.714 | 5.297 | 0.001 | — | 0.516 |
| TileLang PTO | `tl_mm_ff0b3395_kernel` | 7.050 | 1.08x | 2.618 | 0.390 | 2.597 | 5.616 | 0.001 | — | 0.456 |

### 第 13 组 · add + float + square + mean + add + rsqrt + mul + to + mul + add

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.726 |  | — | — | — | 0.851 | 0.646 | 0.370 | 0.953 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 2.979 |  | — | — | — | 0.235 | 0.346 | 0.248 | 1.164 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.480 |  | — | — | — | 0.247 | 0.342 | 0.087 | 0.920 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.665 |  | — | — | — | 0.853 | 0.193 | 0.240 | 1.832 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.523 |  | — | — | — | 0.117 | 0.251 | 0.142 | 0.609 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.414 |  | — | — | — | 0.116 | 0.096 | 0.088 | 0.608 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.982 |  | — | — | — | 1.781 | 0.337 | 0.248 | 1.232 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.221 |  | — | — | — | 0.241 | 0.360 | 0.290 | 0.831 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.502 |  | — | — | — | 0.874 | 0.239 | 0.576 | 1.516 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.754 |  | — | — | — | 0.854 | 0.648 | 0.370 | 0.967 |
| Eager | 单算子汇总 | 29.245 | 1.00x | — | — | — | 6.170 | 3.459 | 2.659 | 10.632 |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` | 2.283 |  | — | — | — | 0.874 | 0.572 | 0.456 | 0.456 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 2.547 |  | — | — | — | 0.243 | 0.443 | 0.231 | 0.645 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.196 |  | — | — | — | 0.252 | 0.416 | 0.101 | 0.424 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.332 |  | — | — | — | 0.706 | 0.194 | 0.239 | 1.509 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.211 |  | — | — | — | 0.124 | 0.099 | 0.155 | 0.438 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.187 |  | — | — | — | 0.122 | 0.100 | 0.107 | 0.276 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.507 |  | — | — | — | 1.532 | 0.340 | 0.258 | 1.023 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 2.913 |  | — | — | — | 0.244 | 0.357 | 0.310 | 0.490 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 2.843 |  | — | — | — | 0.584 | 0.159 | 0.590 | 1.234 |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` | 2.166 |  | — | — | — | 0.884 | 0.283 | 0.460 | 0.463 |
| npugraph_ex | npugraph_ex 汇总 | 25.186 | 1.16x | — | — | — | 5.564 | 2.963 | 2.906 | 6.959 |
| TileLang Ascend | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_b11b56cf_kernel` | 4.328 |  | — | — | — | 1.085 | 0.980 | 1.473 | 0.696 |
| TileLang Ascend | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_2ff50c8d_kernel` | 3.286 |  | — | — | — | 0.699 | 0.803 | 0.575 | 0.274 |
| TileLang Ascend | TileLang Ascend 汇总 | 7.614 | 3.84x | — | — | — | 1.783 | 1.783 | 2.048 | 0.970 |
| TileLang PTO | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_bd116b2d_kernel` | 5.218 |  | — | — | — | 0.888 | 0.969 | 2.245 | 0.765 |
| TileLang PTO | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_9e71afdf_kernel` | 4.103 |  | — | — | — | 0.664 | 0.882 | 1.119 | 0.238 |
| TileLang PTO | TileLang PTO 汇总 | 9.321 | 3.14x | — | — | — | 1.553 | 1.851 | 3.365 | 1.003 |

### 第 14 组 · Linear + silu + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.915 |  | 2.423 | 3.055 | 1.633 | 4.227 | 0.001 | — | 2.004 |
| Eager | `aclnnSilu_SiluAiCore_Swish` | 3.290 |  | — | — | — | 0.485 | 0.347 | 0.542 | 0.765 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.021 |  | — | — | — | 1.032 | 0.696 | 0.710 | 0.917 |
| Eager | 单算子汇总 | 14.226 | 1.00x | 2.423 | 3.055 | 1.633 | 5.744 | 1.044 | 1.252 | 3.686 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.443 |  | 2.418 | 3.010 | 1.627 | 3.903 | 0.001 | — | 1.634 |
| npugraph_ex | `aclnnSilu_SiluAiCore_Swish` | 2.988 |  | — | — | — | 0.528 | 0.365 | 0.552 | 0.318 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 2.472 |  | — | — | — | 1.112 | 0.373 | 0.737 | 0.439 |
| npugraph_ex | npugraph_ex 汇总 | 12.903 | 1.10x | 2.418 | 3.010 | 1.627 | 5.544 | 0.739 | 1.288 | 2.390 |
| TileLang Ascend | `tl_mm_1ce5ad41_kernel` | 6.838 |  | 2.903 | 0.712 | 2.288 | 4.447 | 0.001 | — | 0.339 |
| TileLang Ascend | `tl_cast_cast_neg_exp_add_div_cast_cast_cast_6560235c_kernel` | 6.191 |  | — | — | — | 2.161 | 2.742 | 3.174 | 0.427 |
| TileLang Ascend | TileLang Ascend 汇总 | 13.029 | 1.09x | 2.903 | 0.712 | 2.288 | 6.608 | 2.743 | 3.174 | 0.766 |
| TileLang PTO | `tl_mm_781bfb8b_kernel` | 6.769 |  | 2.891 | 0.721 | 2.240 | 4.717 | 0.001 | — | 0.267 |
| TileLang PTO | `tl_cast_cast_neg_exp_add_div_cast_cast_cast_bb9560d5_kernel` | 5.267 |  | — | — | — | 2.130 | 2.606 | 2.933 | 0.357 |
| TileLang PTO | TileLang PTO 汇总 | 12.037 | 1.18x | 2.891 | 0.721 | 2.240 | 6.847 | 2.607 | 2.933 | 0.624 |

### 第 15 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.509 | 1.00x | 2.429 | 2.975 | 1.640 | 3.923 | 0.001 | — | 2.012 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.187 | 1.04x | 2.444 | 3.065 | 1.647 | 3.737 | 0.001 | — | 1.782 |
| TileLang Ascend | `tl_mm_1ce5ad41_kernel` | 5.712 | 1.31x | 2.818 | 0.736 | 2.414 | 3.834 | 0.001 | — | 0.467 |
| TileLang PTO | `tl_mm_781bfb8b_kernel` | 5.747 | 1.31x | 2.882 | 0.750 | 2.484 | 3.883 | 0.001 | — | 0.430 |

### 第 16 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 9.250 | 1.00x | 3.273 | 2.475 | 2.604 | 6.628 | 0.001 | — | 2.790 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 9.058 | 1.02x | 3.244 | 2.539 | 2.581 | 6.462 | 0.001 | — | 2.321 |
| TileLang Ascend | `tl_mm_d0f45704_kernel` | 11.132 | 0.83x | 3.711 | 0.383 | 3.778 | 9.647 | 0.001 | — | 0.583 |
| TileLang PTO | `tl_mm_58806232_kernel` | 11.068 | 0.84x | 3.664 | 0.395 | 3.705 | 9.699 | 0.001 | — | 0.528 |
