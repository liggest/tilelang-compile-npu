# 算子分析表格 · transformer · ACLGraph

[ACLGraph性能报告](report_npugraph.md)

总表和分组均取诊断采集的每次 forward 均值。算子个数按 kernel 执行次数统计。组号沿用[详细报告](op_analysis_npugraph.md)，省略无设备任务的组。

加速比 = 同一测例或组内的 Eager kernel 总耗时 / 该后端 kernel 总耗时。耗时先汇总再取三位小数。

MTE2、MTE3、SCALAR 分别合计 Cube 和 Vector 的同名流水线耗时。— 表示不适用，N/A 表示数据缺失。

## transformer/clip-vit-b32

| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |
| --- | ---: | ---: | ---: |
| Eager | 18 | 111.403 | 1.00x |
| npugraph_ex | 18 | 105.166 | 1.06x |
| Triton | N/A | N/A | N/A |
| TileLang Ascend | 12 | 80.568 | 1.38x |
| TileLang PTO | 12 | 80.043 | 1.39x |

Triton 诊断失败，未列入分组。 TileLang Ascend 的图输入拷贝 5.315 μs 仅计入总表。 TileLang PTO 的图输入拷贝 5.200 μs 仅计入总表。

### 第 01 组 · layer_norm

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5.240 | 1.00x | — | — | — | 1.025 | 1.619 | 0.437 | 2.695 |
| npugraph_ex | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5.678 | 0.92x | — | — | — | 1.498 | 1.592 | 0.547 | 1.977 |
| TileLang Ascend | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_51b31d04_kernel` | 2.701 | 1.94x | — | — | — | 0.243 | 0.455 | 0.875 | 0.181 |
| TileLang PTO | `tl_sum_div_sub_square_sum_sub_div_add_rsqrt_f793dcf6_kernel` | 2.741 | 1.91x | — | — | — | 0.240 | 0.458 | 0.880 | 0.184 |

### 第 02 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.166 | 1.00x | 4.071 | 5.252 | 0.849 | 2.556 | 0.001 | — | 1.637 |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.994 | 1.02x | 4.055 | 4.905 | 0.846 | 2.144 | 0.001 | — | 1.273 |
| TileLang Ascend | `tl_addmm_2b353518_kernel` | 6.380 | 1.12x | 4.290 | 0.052 | 1.392 | 4.511 | 0.184 | 0.055 | 0.817 |
| TileLang PTO | `tl_addmm_ea7eb78a_kernel` | 6.392 | 1.12x | 4.275 | 0.052 | 1.392 | 4.499 | 0.185 | 0.041 | 0.811 |

### 第 05 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.042 | 1.00x | 4.107 | 5.085 | 0.857 | 2.140 | 0.001 | — | 1.675 |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.590 | 1.07x | 4.076 | 4.961 | 0.850 | 1.982 | 0.001 | — | 1.361 |
| TileLang Ascend | `tl_addmm_2b353518_kernel` | 6.090 | 1.16x | 4.332 | 0.054 | 1.162 | 3.080 | 0.237 | 0.055 | 1.342 |
| TileLang PTO | `tl_addmm_ea7eb78a_kernel` | 5.994 | 1.17x | 4.290 | 0.054 | 1.141 | 2.923 | 0.237 | 0.041 | 1.363 |

### 第 08 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.021 | 1.00x | 4.094 | 5.091 | 0.854 | 2.167 | 0.001 | — | 1.647 |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.596 | 1.06x | 4.076 | 4.973 | 0.850 | 1.989 | 0.001 | — | 1.360 |
| TileLang Ascend | `tl_addmm_2b353518_kernel` | 6.063 | 1.16x | 4.313 | 0.053 | 1.153 | 2.997 | 0.249 | 0.055 | 1.350 |
| TileLang PTO | `tl_addmm_ea7eb78a_kernel` | 6.016 | 1.17x | 4.296 | 0.054 | 1.159 | 3.040 | 0.249 | 0.041 | 1.363 |

### 第 11 组 · scaled_dot_product_attention + transpose + reshape

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 11.793 |  | — | — | — | 3.011 | 0.009 | 2.084 | 5.645 |
| Eager | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 6.272 |  | 1.374 | 0.146 | 0.211 | 0.792 | 0.529 | 0.272 | 6.709 |
| Eager | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 4.602 |  | — | — | — | 0.995 | 0.003 | 1.011 | 2.069 |
| Eager | 单算子汇总 | 22.666 | 1.00x | 1.374 | 0.146 | 0.211 | 4.797 | 0.542 | 3.367 | 14.423 |
| npugraph_ex | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 10.113 |  | — | — | — | 1.889 | 0.009 | 2.094 | 4.472 |
| npugraph_ex | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 5.944 |  | 1.348 | 0.143 | 0.207 | 0.761 | 0.652 | 0.272 | 6.304 |
| npugraph_ex | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 3.579 |  | — | — | — | 0.606 | 0.003 | 0.981 | 1.498 |
| npugraph_ex | npugraph_ex 汇总 | 19.637 | 1.15x | 1.348 | 0.143 | 0.207 | 3.255 | 0.664 | 3.347 | 12.273 |
| TileLang Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 5.879 | 3.86x | 1.349 | 0.143 | 0.208 | 0.630 | 0.644 | 0.274 | 6.355 |
| TileLang PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 5.898 | 3.84x | 1.340 | 0.142 | 0.206 | 0.630 | 0.649 | 0.273 | 6.321 |

### 第 12 组 · Linear + add + layer_norm + Linear + add

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 7.189 |  | 4.067 | 5.255 | 0.848 | 2.560 | 0.001 | — | 1.650 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.734 |  | — | — | — | 0.838 | 0.634 | 0.094 | 0.962 |
| Eager | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5.373 |  | — | — | — | 1.024 | 1.710 | 0.565 | 2.443 |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 18.391 |  | 15.366 | 16.382 | 3.266 | 11.957 | 0.001 | — | 2.919 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.331 |  | — | — | — | 0.682 | 0.556 | 0.108 | 1.115 |
| Eager | 单算子汇总 | 36.019 | 1.00x | 19.433 | 21.637 | 4.115 | 17.061 | 2.902 | 0.767 | 9.088 |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 6.761 |  | 4.012 | 5.155 | 0.837 | 2.506 | 0.001 | — | 1.339 |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` | 2.514 |  | — | — | — | 0.885 | 0.656 | 0.093 | 0.478 |
| npugraph_ex | `aclnnLayerNormWithImplMode_LayerNormV4_LayerNormV4` | 5.556 |  | — | — | — | 1.062 | 1.623 | 0.865 | 1.991 |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 18.253 |  | 15.391 | 16.110 | 3.272 | 10.300 | 0.001 | — | 2.586 |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` | 1.761 |  | — | — | — | 0.709 | 0.285 | 0.101 | 0.675 |
| npugraph_ex | npugraph_ex 汇总 | 34.845 | 1.03x | 19.403 | 21.265 | 4.109 | 15.462 | 2.566 | 1.059 | 7.068 |
| TileLang Ascend | `tl_mm_479823d7_kernel` | 5.701 |  | 4.074 | 0.154 | 1.168 | 3.642 | 0.001 | — | 0.332 |
| TileLang Ascend | `tl_add_add_sum_div_add_add_sub_square_sum_a_98a2b272_kernel` | 2.958 |  | — | — | — | 0.514 | 0.461 | 0.823 | 0.178 |
| TileLang Ascend | `tl_mm_8a6a0d44_kernel` | 17.447 |  | 15.506 | 0.300 | 4.917 | 15.843 | 0.001 | — | 0.884 |
| TileLang Ascend | `tl_add_add_add_add_f44e63c6_kernel` | 2.425 |  | — | — | — | 0.510 | 0.470 | 0.126 | 0.184 |
| TileLang Ascend | TileLang Ascend 汇总 | 28.531 | 1.26x | 19.580 | 0.454 | 6.085 | 20.509 | 0.933 | 0.949 | 1.578 |
| TileLang PTO | `tl_mm_db013bbf_kernel` | 5.699 |  | 4.084 | 0.153 | 1.173 | 3.616 | 0.001 | — | 0.325 |
| TileLang PTO | `tl_add_add_sum_div_add_add_sub_square_sum_a_8917ced8_kernel` | 3.131 |  | — | — | — | 0.540 | 0.475 | 0.924 | 0.184 |
| TileLang PTO | `tl_mm_4096b027_kernel` | 17.154 |  | 15.362 | 0.300 | 4.522 | 15.464 | 0.001 | — | 0.989 |
| TileLang PTO | `tl_add_add_add_add_0db21bab_kernel` | 2.254 |  | — | — | — | 0.503 | 0.449 | 0.084 | 0.308 |
| TileLang PTO | TileLang PTO 汇总 | 28.239 | 1.28x | 19.446 | 0.453 | 5.695 | 20.123 | 0.925 | 1.008 | 1.807 |

### 第 13 组 · Linear + mul + Sigmoid + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 17.685 |  | 13.490 | 11.507 | 1.605 | 3.788 | 0.001 | — | 2.285 |
| Eager | `aclnnMuls_MulAiCore_Mul` | 2.958 |  | — | — | — | 0.811 | 0.638 | 0.479 | 1.068 |
| Eager | `aclnnSigmoid_SigmoidAiCore_Sigmoid` | 3.298 |  | — | — | — | 0.956 | 0.207 | 0.257 | 1.298 |
| Eager | `aclnnMul_MulAiCore_Mul` | 2.307 |  | — | — | — | 0.703 | 0.369 | 0.196 | 1.126 |
| Eager | 单算子汇总 | 26.248 | 1.00x | 13.490 | 11.507 | 1.605 | 6.258 | 1.215 | 0.933 | 5.778 |
| npugraph_ex | `aclnnAddmm_MatMulV3Common_MatMulV3` | 17.266 |  | 13.438 | 11.503 | 1.596 | 3.422 | 0.001 | — | 1.940 |
| npugraph_ex | `aclnnMuls_MulAiCore_Mul` | 2.432 |  | — | — | — | 0.927 | 0.366 | 0.508 | 0.691 |
| npugraph_ex | `aclnnInplaceSigmoid_SigmoidAiCore_Sigmoid` | 3.176 |  | — | — | — | 0.627 | 0.201 | 0.313 | 0.825 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 1.950 |  | — | — | — | 0.710 | 0.640 | 0.194 | 0.624 |
| npugraph_ex | npugraph_ex 汇总 | 24.825 | 1.06x | 13.438 | 11.503 | 1.596 | 5.685 | 1.207 | 1.015 | 4.080 |
| TileLang Ascend | `tl_mm_cc2d587e_kernel` | 15.776 |  | 13.559 | 0.532 | 1.685 | 7.287 | 0.001 | — | 0.345 |
| TileLang Ascend | `tl_add_add_mul_sigmoid_mul_d9061867_kernel` | 3.832 |  | — | — | — | 0.954 | 1.268 | 1.586 | 0.263 |
| TileLang Ascend | TileLang Ascend 汇总 | 19.608 | 1.34x | 13.559 | 0.532 | 1.685 | 8.241 | 1.269 | 1.586 | 0.608 |
| TileLang PTO | `tl_mm_e4d3766c_kernel` | 15.685 |  | 13.545 | 0.538 | 1.683 | 7.597 | 0.001 | — | 0.356 |
| TileLang PTO | `tl_add_add_mul_sigmoid_mul_1aa62e39_kernel` | 3.879 |  | — | — | — | 0.968 | 1.227 | 1.400 | 0.239 |
| TileLang PTO | TileLang PTO 汇总 | 19.564 | 1.34x | 13.545 | 0.538 | 1.683 | 8.566 | 1.228 | 1.400 | 0.595 |

## transformer/qwen3-0_6b-prefill

| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |
| --- | ---: | ---: | ---: |
| Eager | 43 | 345.905 | 1.00x |
| npugraph_ex | 45 | 346.719 | 1.00x |
| Triton | N/A | N/A | N/A |
| TileLang Ascend | 17 | 265.117 | 1.30x |
| TileLang PTO | 17 | 265.658 | 1.30x |

npugraph_ex 的图输入拷贝 11.737 μs 仅计入总表。 Triton 诊断失败，未列入分组。 TileLang Ascend 的图输入拷贝 10.455 μs 仅计入总表。 TileLang PTO 的图输入拷贝 11.009 μs 仅计入总表。

### 第 02 组 · square + mean + add + rsqrt + mul + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.466 |  | — | — | — | 0.368 | 0.225 | 0.084 | 1.096 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.641 |  | — | — | — | 0.901 | 0.194 | 0.225 | 1.866 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.326 |  | — | — | — | 0.133 | 0.158 | 0.145 | 0.604 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.427 |  | — | — | — | 0.126 | 0.105 | 0.089 | 0.619 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.019 |  | — | — | — | 1.783 | 0.342 | 0.250 | 1.263 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.506 |  | — | — | — | 1.031 | 0.380 | 0.411 | 1.415 |
| Eager | 单算子汇总 | 17.385 | 1.00x | — | — | — | 4.343 | 1.403 | 1.205 | 6.862 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.612 |  | — | — | — | 0.273 | 0.194 | 0.149 | 0.381 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.343 |  | — | — | — | 0.700 | 0.187 | 0.244 | 1.471 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.219 |  | — | — | — | 0.121 | 0.096 | 0.160 | 0.422 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.637 |  | — | — | — | 0.110 | 0.088 | 0.101 | 0.272 |
| npugraph_ex | `aclnnMul_MulAiCore_Mul` | 3.634 |  | — | — | — | 1.609 | 0.352 | 0.260 | 1.026 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 2.832 |  | — | — | — | 0.719 | 0.278 | 0.437 | 1.166 |
| npugraph_ex | npugraph_ex 汇总 | 16.278 | 1.07x | — | — | — | 3.532 | 1.196 | 1.350 | 4.738 |
| TileLang Ascend | `tl_mul_sum_mul_add_rsqrt_mul_mul_a9e829fa_kernel` | 3.824 | 4.55x | — | — | — | 0.837 | 0.975 | 0.881 | 0.477 |
| TileLang PTO | `tl_mul_sum_mul_add_rsqrt_mul_mul_aee30219_kernel` | 4.836 | 3.59x | — | — | — | 1.018 | 0.832 | 1.337 | 0.305 |

### 第 04 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 29.630 | 1.00x | 25.747 | 16.791 | 2.371 | 8.420 | 0.001 | — | 2.375 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 29.365 | 1.01x | 25.511 | 16.622 | 2.349 | 8.183 | 0.001 | — | 1.956 |
| TileLang Ascend | `tl_mm_977d9a89_kernel` | 28.824 | 1.03x | 25.501 | 1.285 | 3.650 | 16.699 | 0.001 | — | 0.849 |
| TileLang PTO | `tl_mm_03450305_kernel` | 29.367 | 1.01x | 25.610 | 1.341 | 3.673 | 16.675 | 0.001 | — | 1.000 |

### 第 07 组 · Q 分支 RMSNorm + RoPE

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 3.110 |  | — | — | — | 0.629 | 0.480 | 0.114 | 1.441 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.668 |  | — | — | — | 0.937 | 0.164 | 0.261 | 1.738 |
| Eager | `aclnnAdds_AddAiCore_Add` | 2.051 |  | — | — | — | 0.236 | 0.372 | 0.349 | 0.914 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 2.242 |  | — | — | — | 0.175 | 0.122 | 0.442 | 0.712 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.591 |  | — | — | — | 2.014 | 0.348 | 0.271 | 1.445 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.022 |  | — | — | — | 1.785 | 0.522 | 0.270 | 1.378 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.524 |  | — | — | — | 1.139 | 0.388 | 0.451 | 1.945 |
| Eager | 单算子汇总 | 24.207 | 1.00x | — | — | — | 6.914 | 2.396 | 2.158 | 9.572 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.928 |  | — | — | — | 0.533 | 0.475 | 0.121 | 0.340 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 2.983 |  | — | — | — | 0.752 | 0.217 | 0.307 | 1.338 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.517 |  | — | — | — | 0.259 | 0.200 | 0.290 | 0.571 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.528 |  | — | — | — | 0.155 | 0.121 | 0.346 | 0.294 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 4.067 |  | — | — | — | 1.719 | 0.475 | 0.274 | 1.122 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.280 |  | — | — | — | 1.451 | 0.347 | 0.274 | 1.130 |
| npugraph_ex | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 4.870 |  | — | — | — | 1.189 | 0.419 | 0.521 | 1.586 |
| npugraph_ex | npugraph_ex 汇总 | 21.172 | 1.14x | — | — | — | 6.056 | 2.253 | 2.133 | 6.381 |
| TileLang Ascend | `tl_rmsnorm_rope_5057d266_kernel` | 4.342 | 5.58x | — | — | — | 0.677 | 0.476 | 1.967 | 0.411 |
| TileLang PTO | `tl_rmsnorm_rope_385972e0_kernel` | 4.839 | 5.00x | — | — | — | 0.728 | 0.475 | 2.163 | 0.302 |

### 第 09 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 16.736 | 1.00x | 13.054 | 8.418 | 1.739 | 5.591 | 0.001 | — | 2.141 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 16.386 | 1.02x | 12.955 | 8.444 | 1.726 | 5.409 | 0.001 | — | 1.885 |
| TileLang Ascend | `tl_mm_77b52018_kernel` | 15.731 | 1.06x | 13.145 | 0.676 | 1.879 | 8.172 | 0.001 | — | 0.508 |
| TileLang PTO | `tl_mm_f9a2fe57_kernel` | 15.408 | 1.09x | 13.107 | 0.708 | 1.888 | 8.639 | 0.001 | — | 0.488 |

### 第 12 组 · K 分支 RMSNorm + RoPE

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.686 |  | — | — | — | 0.579 | 0.305 | 0.078 | 1.224 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 2.937 |  | — | — | — | 1.059 | 0.187 | 0.247 | 1.450 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.741 |  | — | — | — | 0.273 | 0.395 | 0.260 | 0.836 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.802 |  | — | — | — | 0.322 | 0.262 | 0.299 | 0.576 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.036 |  | — | — | — | 2.102 | 0.341 | 0.259 | 1.298 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.712 |  | — | — | — | 1.702 | 0.472 | 0.257 | 1.199 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.701 |  | — | — | — | 0.984 | 0.374 | 0.209 | 2.194 |
| Eager | 单算子汇总 | 20.616 | 1.00x | — | — | — | 7.021 | 2.337 | 1.610 | 8.777 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.305 |  | — | — | — | 0.605 | 0.316 | 0.082 | 0.717 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 2.467 |  | — | — | — | 0.733 | 0.216 | 0.259 | 1.251 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.384 |  | — | — | — | 0.270 | 0.216 | 0.232 | 0.654 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.811 |  | — | — | — | 0.344 | 0.308 | 0.305 | 0.465 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.844 |  | — | — | — | 1.830 | 0.459 | 0.256 | 1.245 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.342 |  | — | — | — | 1.510 | 0.343 | 0.261 | 1.145 |
| npugraph_ex | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.543 |  | — | — | — | 1.091 | 0.373 | 0.209 | 1.945 |
| npugraph_ex | npugraph_ex 汇总 | 18.696 | 1.10x | — | — | — | 6.383 | 2.231 | 1.604 | 7.422 |
| TileLang Ascend | `tl_rmsnorm_rope_09054631_kernel` | 4.069 | 5.07x | — | — | — | 0.311 | 0.484 | 1.400 | 0.366 |
| TileLang PTO | `tl_rmsnorm_rope_98c6a5f0_kernel` | 3.905 | 5.28x | — | — | — | 0.436 | 0.470 | 1.372 | 0.327 |

### 第 14 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 16.770 | 1.00x | 13.072 | 8.430 | 1.741 | 5.562 | 0.001 | — | 2.180 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 16.576 | 1.01x | 13.019 | 8.396 | 1.734 | 5.266 | 0.001 | — | 2.108 |
| TileLang Ascend | `tl_mm_77b52018_kernel` | 15.096 | 1.11x | 13.017 | 0.588 | 1.872 | 8.650 | 0.001 | — | 0.655 |
| TileLang PTO | `tl_mm_f9a2fe57_kernel` | 14.836 | 1.13x | 12.962 | 0.567 | 1.861 | 8.720 | 0.001 | — | 0.529 |

### 第 19 组 · scaled_dot_product_attention + transpose + flatten

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot` | 2.152 |  | — | — | — | 0.437 | 0.221 | 0.209 | 0.657 |
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 14.708 |  | — | — | — | 2.940 | 0.010 | 4.613 | 5.710 |
| Eager | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 17.916 |  | 10.839 | 0.404 | 0.811 | 2.087 | 1.030 | 0.973 | 8.041 |
| Eager | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 5.226 |  | — | — | — | 0.913 | 0.003 | 1.977 | 1.784 |
| Eager | 单算子汇总 | 40.002 | 1.00x | 10.839 | 0.404 | 0.811 | 6.377 | 1.264 | 7.772 | 16.192 |
| npugraph_ex | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot` | 2.214 |  | — | — | — | 0.262 | 0.232 | 0.219 | 0.357 |
| npugraph_ex | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 13.696 |  | — | — | — | 2.047 | 0.010 | 4.896 | 4.829 |
| npugraph_ex | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 17.802 |  | 10.723 | 0.400 | 0.802 | 2.035 | 0.868 | 0.950 | 8.357 |
| npugraph_ex | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 4.661 |  | — | — | — | 0.641 | 0.003 | 1.954 | 1.532 |
| npugraph_ex | npugraph_ex 汇总 | 38.373 | 1.04x | 10.723 | 0.400 | 0.802 | 4.985 | 1.113 | 8.019 | 15.076 |
| TileLang Ascend | `tl_logical_not_07b7d0af_kernel` | 2.596 |  | — | — | — | 0.169 | 0.411 | 0.352 | 0.440 |
| TileLang Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 18.690 |  | 10.772 | 0.402 | 0.789 | 2.986 | 1.019 | 1.019 | 8.326 |
| TileLang Ascend | TileLang Ascend 汇总 | 21.286 | 1.88x | 10.772 | 0.402 | 0.789 | 3.155 | 1.430 | 1.371 | 8.766 |
| TileLang PTO | `tl_logical_not_160190b7_kernel` | 2.022 |  | — | — | — | 0.185 | 0.458 | 0.111 | 0.212 |
| TileLang PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 18.570 |  | 10.724 | 0.400 | 0.786 | 2.872 | 0.985 | 0.994 | 8.032 |
| TileLang PTO | TileLang PTO 汇总 | 20.592 | 1.94x | 10.724 | 0.400 | 0.786 | 3.058 | 1.443 | 1.106 | 8.244 |

### 第 20 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 29.293 | 1.00x | 25.415 | 16.808 | 3.405 | 10.839 | 0.001 | — | 3.054 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 29.287 | 1.00x | 25.409 | 16.748 | 3.404 | 10.587 | 0.001 | — | 2.754 |
| TileLang Ascend | `tl_mm_20367e4f_kernel` | 27.951 | 1.05x | 25.403 | 0.553 | 3.544 | 17.973 | 0.001 | — | 0.699 |
| TileLang PTO | `tl_mm_515a7b0c_kernel` | 27.463 | 1.07x | 25.448 | 0.585 | 3.558 | 18.347 | 0.001 | — | 0.636 |

### 第 21 组 · add + square + mean + add + rsqrt + mul + mul + add

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.764 |  | — | — | — | 0.937 | 0.673 | 0.154 | 0.744 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.696 |  | — | — | — | 0.244 | 0.408 | 0.083 | 1.039 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.605 |  | — | — | — | 0.910 | 0.183 | 0.226 | 1.935 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.375 |  | — | — | — | 0.132 | 0.106 | 0.145 | 0.705 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.428 |  | — | — | — | 0.126 | 0.105 | 0.093 | 0.612 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.021 |  | — | — | — | 1.802 | 0.340 | 0.250 | 1.253 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.473 |  | — | — | — | 1.058 | 0.385 | 0.411 | 1.389 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.818 |  | — | — | — | 0.842 | 0.633 | 0.156 | 0.942 |
| Eager | 单算子汇总 | 23.181 | 1.00x | — | — | — | 6.052 | 2.831 | 1.517 | 8.619 |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` | 2.493 |  | — | — | — | 0.942 | 0.650 | 0.154 | 0.456 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.161 |  | — | — | — | 0.284 | 0.233 | 0.095 | 0.651 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.110 |  | — | — | — | 0.796 | 0.214 | 0.230 | 1.582 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.081 |  | — | — | — | 0.124 | 0.096 | 0.156 | 0.379 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.176 |  | — | — | — | 0.116 | 0.093 | 0.111 | 0.274 |
| npugraph_ex | `aclnnMul_MulAiCore_Mul` | 3.627 |  | — | — | — | 1.610 | 0.355 | 0.259 | 1.034 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 2.925 |  | — | — | — | 0.702 | 0.292 | 0.570 | 1.143 |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` | 2.565 |  | — | — | — | 0.894 | 0.395 | 0.172 | 0.674 |
| npugraph_ex | npugraph_ex 汇总 | 20.138 | 1.15x | — | — | — | 5.468 | 2.328 | 1.748 | 6.193 |
| TileLang Ascend | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_66060d4c_kernel` | 5.283 |  | — | — | — | 1.113 | 1.177 | 1.401 | 0.411 |
| TileLang Ascend | `tl_add_add_7b425360_kernel` | 4.195 |  | — | — | — | 0.993 | 0.802 | 0.550 | 0.403 |
| TileLang Ascend | TileLang Ascend 汇总 | 9.478 | 2.45x | — | — | — | 2.106 | 1.979 | 1.951 | 0.814 |
| TileLang PTO | `tl_add_mul_sum_add_mul_add_rsqrt_mul_mul_0a66146d_kernel` | 4.670 |  | — | — | — | 1.473 | 1.060 | 1.309 | 0.275 |
| TileLang PTO | `tl_add_add_76f73f02_kernel` | 4.501 |  | — | — | — | 1.228 | 0.828 | 0.444 | 0.286 |
| TileLang PTO | TileLang PTO 汇总 | 9.171 | 2.53x | — | — | — | 2.701 | 1.888 | 1.753 | 0.561 |

### 第 24 组 · Linear + silu + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 39.925 |  | 35.728 | 23.214 | 2.678 | 9.382 | 0.001 | — | 2.364 |
| Eager | `aclnnSilu_SiluAiCore_Swish` | 3.490 |  | — | — | — | 0.679 | 0.427 | 0.434 | 0.779 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.116 |  | — | — | — | 1.750 | 0.908 | 0.367 | 0.860 |
| Eager | 单算子汇总 | 47.531 | 1.00x | 35.728 | 23.214 | 2.678 | 11.811 | 1.336 | 0.802 | 4.004 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 39.912 |  | 35.458 | 23.078 | 2.658 | 8.933 | 0.001 | — | 2.202 |
| npugraph_ex | `aclnnSilu_SiluAiCore_Swish` | 4.297 |  | — | — | — | 0.627 | 0.420 | 0.471 | 0.604 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.512 |  | — | — | — | 1.793 | 0.565 | 0.375 | 0.598 |
| npugraph_ex | npugraph_ex 汇总 | 47.721 | 1.00x | 35.458 | 23.078 | 2.658 | 11.354 | 0.986 | 0.846 | 3.403 |
| TileLang Ascend | `tl_mm_18f4130e_kernel` | 39.645 |  | 35.884 | 1.557 | 4.213 | 19.156 | 0.001 | — | 0.690 |
| TileLang Ascend | `tl_neg_exp_add_div_mul_6634622e_kernel` | 5.164 |  | — | — | — | 2.240 | 2.146 | 2.483 | 0.519 |
| TileLang Ascend | TileLang Ascend 汇总 | 44.809 | 1.06x | 35.884 | 1.557 | 4.213 | 21.396 | 2.147 | 2.483 | 1.209 |
| TileLang PTO | `tl_mm_4dd1757b_kernel` | 39.138 |  | 35.750 | 1.527 | 4.225 | 21.201 | 0.001 | — | 0.683 |
| TileLang PTO | `tl_neg_exp_add_div_mul_ad976726_kernel` | 5.692 |  | — | — | — | 2.299 | 2.281 | 2.655 | 0.496 |
| TileLang PTO | TileLang PTO 汇总 | 44.831 | 1.06x | 35.750 | 1.527 | 4.225 | 23.501 | 2.282 | 2.655 | 1.179 |

### 第 25 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 39.240 | 1.00x | 35.430 | 22.759 | 2.656 | 8.826 | 0.001 | — | 2.325 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 39.472 | 0.99x | 35.513 | 22.947 | 2.662 | 8.839 | 0.001 | — | 2.355 |
| TileLang Ascend | `tl_mm_18f4130e_kernel` | 39.029 | 1.01x | 35.852 | 1.526 | 4.226 | 17.066 | 0.001 | — | 0.875 |
| TileLang PTO | `tl_mm_4dd1757b_kernel` | 38.912 | 1.01x | 35.817 | 1.514 | 4.237 | 16.940 | 0.001 | — | 0.788 |

### 第 26 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 41.314 | 1.00x | 37.824 | 24.775 | 5.077 | 16.118 | 0.001 | — | 3.976 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 41.519 | 1.00x | 37.742 | 24.773 | 5.066 | 15.979 | 0.001 | — | 3.833 |
| TileLang Ascend | `tl_mm_d0dcf733_kernel` | 40.223 | 1.03x | 37.849 | 0.605 | 5.255 | 29.291 | 0.001 | — | 0.981 |
| TileLang PTO | `tl_mm_99057651_kernel` | 40.491 | 1.02x | 38.067 | 0.650 | 5.349 | 30.452 | 0.001 | — | 0.921 |

## transformer/qwen3-0_6b-prefill-bf16

| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |
| --- | ---: | ---: | ---: |
| Eager | 51 | 196.326 | 1.00x |
| npugraph_ex | 53 | 187.630 | 1.05x |
| Triton | N/A | N/A | N/A |
| TileLang Ascend | 17 | 95.432 | 2.06x |
| TileLang PTO | 17 | 95.668 | 2.05x |

npugraph_ex 的图输入拷贝 10.091 μs 仅计入总表。 Triton 诊断失败，未列入分组。 TileLang Ascend 的图输入拷贝 10.826 μs 仅计入总表。 TileLang PTO 的图输入拷贝 10.322 μs 仅计入总表。

### 第 01 组 · float + square + mean + add + rsqrt + mul + to + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 2.995 |  | — | — | — | 0.227 | 0.250 | 0.272 | 0.867 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.774 |  | — | — | — | 0.231 | 0.334 | 0.075 | 0.997 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.614 |  | — | — | — | 0.942 | 0.200 | 0.232 | 1.936 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.465 |  | — | — | — | 0.118 | 0.096 | 0.152 | 0.726 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.411 |  | — | — | — | 0.116 | 0.097 | 0.100 | 0.589 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.070 |  | — | — | — | 1.824 | 0.342 | 0.252 | 1.271 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.328 |  | — | — | — | 0.238 | 0.271 | 0.339 | 1.272 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.451 |  | — | — | — | 0.863 | 0.237 | 0.566 | 1.476 |
| Eager | 单算子汇总 | 24.108 | 1.00x | — | — | — | 4.559 | 1.826 | 1.987 | 9.134 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 3.229 |  | — | — | — | 0.237 | 0.337 | 0.437 | 0.490 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.597 |  | — | — | — | 0.233 | 0.390 | 0.142 | 0.347 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.516 |  | — | — | — | 0.768 | 0.197 | 0.249 | 1.596 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.212 |  | — | — | — | 0.129 | 0.105 | 0.160 | 0.438 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.185 |  | — | — | — | 0.126 | 0.106 | 0.103 | 0.265 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.466 |  | — | — | — | 1.508 | 0.334 | 0.257 | 1.013 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 3.116 |  | — | — | — | 0.243 | 0.266 | 0.402 | 0.496 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 2.994 |  | — | — | — | 0.542 | 0.162 | 0.614 | 1.241 |
| npugraph_ex | npugraph_ex 汇总 | 22.314 | 1.08x | — | — | — | 3.787 | 1.897 | 2.363 | 5.886 |
| TileLang Ascend | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_d77ae12d_kernel` | 4.242 | 5.68x | — | — | — | 0.977 | 0.971 | 1.352 | 0.668 |
| TileLang PTO | `tl_cast_cast_cast_mul_sum_cast_cast_cast_mu_0a3fed5c_kernel` | 4.842 | 4.98x | — | — | — | 0.843 | 0.943 | 1.786 | 0.730 |

### 第 02 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 6.693 | 1.00x | 1.971 | 4.565 | 1.221 | 3.927 | 0.001 | — | 1.852 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 6.364 | 1.05x | 1.950 | 4.093 | 1.208 | 3.626 | 0.001 | — | 1.481 |
| TileLang Ascend | `tl_mm_199fd140_kernel` | 6.347 | 1.05x | 2.169 | 0.621 | 1.803 | 4.506 | 0.001 | — | 0.323 |
| TileLang PTO | `tl_mm_b4b3caac_kernel` | 6.190 | 1.08x | 2.168 | 0.640 | 1.817 | 4.470 | 0.001 | — | 0.262 |

### 第 04 组 · Q 分支 RMSNorm + RoPE

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.008 |  | — | — | — | 0.497 | 0.414 | 0.181 | 0.798 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.840 |  | — | — | — | 0.326 | 0.329 | 0.108 | 0.988 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.629 |  | — | — | — | 0.881 | 0.298 | 0.285 | 1.557 |
| Eager | `aclnnAdds_AddAiCore_Add` | 2.058 |  | — | — | — | 0.249 | 0.444 | 0.342 | 0.878 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.757 |  | — | — | — | 0.153 | 0.126 | 0.337 | 0.628 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.532 |  | — | — | — | 1.994 | 0.343 | 0.268 | 1.454 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.167 |  | — | — | — | 0.358 | 0.405 | 0.209 | 1.601 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.927 |  | — | — | — | 0.907 | 0.254 | 0.544 | 1.707 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.924 |  | — | — | — | 0.892 | 0.181 | 0.557 | 1.536 |
| Eager | 单算子汇总 | 28.842 | 1.00x | — | — | — | 6.257 | 2.794 | 2.829 | 11.147 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 3.197 |  | — | — | — | 0.444 | 0.363 | 0.322 | 0.507 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.553 |  | — | — | — | 0.338 | 0.259 | 0.112 | 0.435 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.185 |  | — | — | — | 0.831 | 0.228 | 0.324 | 1.442 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.604 |  | — | — | — | 0.287 | 0.232 | 0.290 | 0.629 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.600 |  | — | — | — | 0.171 | 0.140 | 0.349 | 0.354 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 4.203 |  | — | — | — | 1.826 | 0.353 | 0.277 | 1.277 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 2.734 |  | — | — | — | 0.373 | 0.418 | 0.253 | 1.030 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.325 |  | — | — | — | 0.630 | 0.171 | 0.560 | 1.397 |
| npugraph_ex | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.402 |  | — | — | — | 0.718 | 0.174 | 0.595 | 1.205 |
| npugraph_ex | npugraph_ex 汇总 | 25.804 | 1.12x | — | — | — | 5.617 | 2.338 | 3.084 | 8.276 |
| TileLang Ascend | `tl_rmsnorm_rope_c3bb3299_kernel` | 5.148 | 5.60x | — | — | — | 0.490 | 0.430 | 2.749 | 0.263 |
| TileLang PTO | `tl_rmsnorm_rope_e26325f7_kernel` | 4.539 | 6.35x | — | — | — | 0.505 | 0.417 | 2.585 | 0.171 |

### 第 05 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 5.421 | 1.00x | 1.132 | 3.393 | 0.902 | 2.760 | 0.001 | — | 1.761 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 5.152 | 1.05x | 1.140 | 3.345 | 0.908 | 2.717 | 0.001 | — | 1.548 |
| TileLang Ascend | `tl_mm_85f87b75_kernel` | 4.599 | 1.18x | 1.324 | 0.448 | 1.293 | 2.876 | 0.001 | — | 0.329 |
| TileLang PTO | `tl_mm_f5b87d94_kernel` | 4.194 | 1.29x | 1.288 | 0.441 | 1.353 | 2.742 | 0.001 | — | 0.270 |

### 第 07 组 · K 分支 RMSNorm + RoPE

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 2.876 |  | — | — | — | 0.504 | 0.205 | 0.186 | 1.177 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.585 |  | — | — | — | 0.231 | 0.285 | 0.083 | 1.026 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 3.035 |  | — | — | — | 0.993 | 0.194 | 0.247 | 1.388 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.839 |  | — | — | — | 0.245 | 0.320 | 0.289 | 0.853 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.972 |  | — | — | — | 0.338 | 0.299 | 0.302 | 0.569 |
| Eager | `aclnnMul_MulAiCore_Mul` | 4.257 |  | — | — | — | 2.010 | 0.336 | 0.256 | 1.300 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.504 |  | — | — | — | 0.254 | 0.380 | 0.287 | 1.839 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.359 |  | — | — | — | 0.818 | 0.245 | 0.524 | 1.475 |
| Eager | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 3.323 |  | — | — | — | 0.957 | 0.347 | 0.282 | 1.789 |
| Eager | 单算子汇总 | 26.752 | 1.00x | — | — | — | 6.350 | 2.611 | 2.454 | 11.416 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 2.617 |  | — | — | — | 0.542 | 0.359 | 0.158 | 0.782 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.295 |  | — | — | — | 0.260 | 0.316 | 0.092 | 0.402 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 2.556 |  | — | — | — | 0.676 | 0.217 | 0.257 | 1.184 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.410 |  | — | — | — | 0.268 | 0.207 | 0.253 | 0.537 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.725 |  | — | — | — | 0.329 | 0.283 | 0.307 | 0.254 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.764 |  | — | — | — | 1.742 | 0.354 | 0.265 | 1.067 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 2.801 |  | — | — | — | 0.260 | 0.377 | 0.344 | 0.944 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 2.769 |  | — | — | — | 0.515 | 0.174 | 0.543 | 1.228 |
| npugraph_ex | `aclnnRotaryPositionEmbeddingV2_RotaryPositionEmbedding_RotaryPositionEmbedding` | 2.741 |  | — | — | — | 0.838 | 0.248 | 0.276 | 1.421 |
| npugraph_ex | npugraph_ex 汇总 | 22.678 | 1.18x | — | — | — | 5.430 | 2.536 | 2.496 | 7.819 |
| TileLang Ascend | `tl_rmsnorm_rope_abcb6d81_kernel` | 3.622 | 7.39x | — | — | — | 0.210 | 0.452 | 1.636 | 0.192 |
| TileLang PTO | `tl_rmsnorm_rope_6d69f75a_kernel` | 3.553 | 7.53x | — | — | — | 0.207 | 0.442 | 1.611 | 0.187 |

### 第 08 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 5.447 | 1.00x | 1.140 | 3.402 | 0.909 | 2.758 | 0.001 | — | 1.775 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 5.194 | 1.05x | 1.150 | 3.353 | 0.916 | 2.741 | 0.001 | — | 1.560 |
| TileLang Ascend | `tl_mm_85f87b75_kernel` | 4.376 | 1.24x | 1.337 | 0.397 | 1.355 | 3.077 | 0.001 | — | 0.431 |
| TileLang PTO | `tl_mm_f5b87d94_kernel` | 4.468 | 1.22x | 1.382 | 0.398 | 1.407 | 3.154 | 0.002 | — | 0.453 |

### 第 13 组 · scaled_dot_product_attention + transpose + flatten

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot` | 1.877 |  | — | — | — | 0.164 | 0.294 | 0.202 | 0.601 |
| Eager | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 14.485 |  | — | — | — | 2.761 | 0.009 | 4.727 | 5.540 |
| Eager | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 9.304 |  | 1.044 | 0.565 | 0.495 | 1.480 | 0.441 | 1.481 | 9.973 |
| Eager | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 5.390 |  | — | — | — | 0.917 | 0.003 | 2.096 | 1.860 |
| Eager | 单算子汇总 | 31.055 | 1.00x | 1.044 | 0.565 | 0.495 | 5.321 | 0.747 | 8.506 | 17.975 |
| npugraph_ex | `aclnnLogicalNot_LogicalNotAiCore_LogicalNot` | 1.670 |  | — | — | — | 0.206 | 0.328 | 0.214 | 0.259 |
| npugraph_ex | `aclnnFlashAttentionScoreV4_TransposeAiCore_Transpose` × 3 | 12.970 |  | — | — | — | 1.886 | 0.010 | 4.999 | 4.489 |
| npugraph_ex | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 8.890 |  | 1.034 | 0.556 | 0.490 | 1.583 | 0.435 | 1.506 | 9.121 |
| npugraph_ex | `aclnnInplaceCopy_TransposeAiCore_Transpose` | 4.515 |  | — | — | — | 0.592 | 0.003 | 2.047 | 1.377 |
| npugraph_ex | npugraph_ex 汇总 | 28.044 | 1.11x | 1.034 | 0.556 | 0.490 | 4.267 | 0.776 | 8.767 | 15.247 |
| TileLang Ascend | `tl_logical_not_07b7d0af_kernel` | 2.156 |  | — | — | — | 0.191 | 0.530 | 0.118 | 0.222 |
| TileLang Ascend | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 9.280 |  | 1.051 | 0.565 | 0.499 | 2.064 | 0.721 | 1.564 | 9.206 |
| TileLang Ascend | TileLang Ascend 汇总 | 11.436 | 2.72x | 1.051 | 0.565 | 0.499 | 2.255 | 1.251 | 1.681 | 9.428 |
| TileLang PTO | `tl_logical_not_160190b7_kernel` | 2.065 |  | — | — | — | 0.182 | 0.505 | 0.113 | 0.207 |
| TileLang PTO | `aclnnFlashAttentionScoreV4_FlashAttentionScore_FlashAttentionScore` | 9.517 |  | 1.014 | 0.544 | 0.481 | 1.921 | 0.675 | 1.488 | 9.978 |
| TileLang PTO | TileLang PTO 汇总 | 11.582 | 2.68x | 1.014 | 0.544 | 0.481 | 2.102 | 1.180 | 1.602 | 10.185 |

### 第 14 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.579 | 1.00x | 2.226 | 2.673 | 1.772 | 4.864 | 0.001 | — | 2.347 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.249 | 1.05x | 2.191 | 2.754 | 1.744 | 4.841 | 0.001 | — | 2.004 |
| TileLang Ascend | `tl_mm_b0e1869d_kernel` | 7.468 | 1.01x | 2.615 | 0.417 | 2.498 | 5.871 | 0.001 | — | 0.471 |
| TileLang PTO | `tl_mm_ff0b3395_kernel` | 7.128 | 1.06x | 2.588 | 0.403 | 2.649 | 5.683 | 0.001 | — | 0.442 |

### 第 15 组 · add + float + square + mean + add + rsqrt + mul + to + mul + add

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.649 |  | — | — | — | 0.845 | 0.472 | 0.376 | 0.966 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 2.926 |  | — | — | — | 0.229 | 0.412 | 0.228 | 1.101 |
| Eager | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.498 |  | — | — | — | 0.243 | 0.339 | 0.092 | 0.927 |
| Eager | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.682 |  | — | — | — | 0.840 | 0.198 | 0.232 | 1.817 |
| Eager | `aclnnAdds_AddAiCore_Add` | 1.397 |  | — | — | — | 0.120 | 0.097 | 0.156 | 0.637 |
| Eager | `aclnnRsqrt_RsqrtAiCore_Rsqrt` | 1.418 |  | — | — | — | 0.116 | 0.097 | 0.101 | 0.615 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.997 |  | — | — | — | 1.798 | 0.340 | 0.249 | 1.232 |
| Eager | `aclnnInplaceCopy_CastAiCore_Cast` | 3.201 |  | — | — | — | 0.240 | 0.356 | 0.293 | 0.818 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.466 |  | — | — | — | 0.832 | 0.237 | 0.570 | 1.523 |
| Eager | `aclnnAdd_AddAiCore_Add` | 2.741 |  | — | — | — | 0.850 | 0.648 | 0.372 | 0.961 |
| Eager | 单算子汇总 | 28.976 | 1.00x | — | — | — | 6.113 | 3.196 | 2.669 | 10.597 |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` | 2.356 |  | — | — | — | 0.928 | 0.587 | 0.445 | 0.458 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 2.587 |  | — | — | — | 0.242 | 0.439 | 0.249 | 0.629 |
| npugraph_ex | `aclnnPowTensorScalar_SquareAiCore_Square` | 2.191 |  | — | — | — | 0.260 | 0.423 | 0.097 | 0.424 |
| npugraph_ex | `aclnnMean_ReduceMeanAiCore_ReduceMean` | 4.304 |  | — | — | — | 0.703 | 0.195 | 0.234 | 1.500 |
| npugraph_ex | `aclnnAdds_AddAiCore_Add` | 1.199 |  | — | — | — | 0.129 | 0.103 | 0.160 | 0.422 |
| npugraph_ex | `aclnnInplaceRsqrt_RsqrtAiCore_Rsqrt` | 1.205 |  | — | — | — | 0.126 | 0.104 | 0.102 | 0.283 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 3.458 |  | — | — | — | 1.510 | 0.335 | 0.254 | 1.003 |
| npugraph_ex | `aclnnInplaceCopy_CastAiCore_Cast` | 2.957 |  | — | — | — | 0.241 | 0.354 | 0.352 | 0.490 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 2.848 |  | — | — | — | 0.543 | 0.160 | 0.599 | 1.239 |
| npugraph_ex | `aclnnAdd_AddAiCore_Add` | 2.214 |  | — | — | — | 0.897 | 0.290 | 0.445 | 0.483 |
| npugraph_ex | npugraph_ex 汇总 | 25.319 | 1.14x | — | — | — | 5.579 | 2.991 | 2.937 | 6.930 |
| TileLang Ascend | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_b11b56cf_kernel` | 4.189 |  | — | — | — | 0.876 | 0.971 | 1.330 | 0.669 |
| TileLang Ascend | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_2ff50c8d_kernel` | 3.743 |  | — | — | — | 0.677 | 0.762 | 0.713 | 0.454 |
| TileLang Ascend | TileLang Ascend 汇总 | 7.932 | 3.65x | — | — | — | 1.553 | 1.732 | 2.042 | 1.123 |
| TileLang PTO | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_bd116b2d_kernel` | 5.251 |  | — | — | — | 0.875 | 0.968 | 2.260 | 0.744 |
| TileLang PTO | `tl_cast_cast_cast_cast_add_cast_cast_cast_c_9e71afdf_kernel` | 3.379 |  | — | — | — | 0.680 | 0.879 | 0.507 | 0.243 |
| TileLang PTO | TileLang PTO 汇总 | 8.630 | 3.36x | — | — | — | 1.555 | 1.847 | 2.767 | 0.987 |

### 第 16 组 · Linear + silu + mul

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.973 |  | 2.406 | 3.036 | 1.615 | 4.344 | 0.001 | — | 2.020 |
| Eager | `aclnnSilu_SiluAiCore_Swish` | 3.303 |  | — | — | — | 0.500 | 0.349 | 0.539 | 0.764 |
| Eager | `aclnnMul_MulAiCore_Mul` | 3.019 |  | — | — | — | 1.035 | 0.692 | 0.705 | 0.914 |
| Eager | 单算子汇总 | 14.295 | 1.00x | 2.406 | 3.036 | 1.615 | 5.879 | 1.042 | 1.244 | 3.698 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.531 |  | 2.421 | 3.018 | 1.627 | 4.085 | 0.001 | — | 1.595 |
| npugraph_ex | `aclnnSilu_SiluAiCore_Swish` | 2.942 |  | — | — | — | 0.494 | 0.366 | 0.552 | 0.330 |
| npugraph_ex | `aclnnInplaceMul_MulAiCore_Mul` | 2.484 |  | — | — | — | 1.115 | 0.377 | 0.733 | 0.440 |
| npugraph_ex | npugraph_ex 汇总 | 12.956 | 1.10x | 2.421 | 3.018 | 1.627 | 5.693 | 0.744 | 1.285 | 2.365 |
| TileLang Ascend | `tl_mm_1ce5ad41_kernel` | 7.091 |  | 2.886 | 0.783 | 2.269 | 4.922 | 0.001 | — | 0.333 |
| TileLang Ascend | `tl_cast_cast_neg_exp_add_div_cast_cast_cast_6560235c_kernel` | 5.221 |  | — | — | — | 2.045 | 2.439 | 2.944 | 0.389 |
| TileLang Ascend | TileLang Ascend 汇总 | 12.312 | 1.16x | 2.886 | 0.783 | 2.269 | 6.967 | 2.440 | 2.944 | 0.722 |
| TileLang PTO | `tl_mm_781bfb8b_kernel` | 6.786 |  | 2.935 | 0.736 | 2.353 | 4.792 | 0.001 | — | 0.262 |
| TileLang PTO | `tl_cast_cast_neg_exp_add_div_cast_cast_cast_bb9560d5_kernel` | 6.215 |  | — | — | — | 2.254 | 2.570 | 3.135 | 0.393 |
| TileLang PTO | TileLang PTO 汇总 | 13.001 | 1.10x | 2.935 | 0.736 | 2.353 | 7.046 | 2.571 | 3.135 | 0.655 |

### 第 17 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.539 | 1.00x | 2.427 | 2.973 | 1.632 | 3.964 | 0.001 | — | 2.008 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 7.281 | 1.04x | 2.441 | 3.109 | 1.641 | 3.862 | 0.001 | — | 1.748 |
| TileLang Ascend | `tl_mm_1ce5ad41_kernel` | 5.746 | 1.31x | 2.798 | 0.711 | 2.405 | 3.922 | 0.001 | — | 0.460 |
| TileLang PTO | `tl_mm_781bfb8b_kernel` | 5.793 | 1.30x | 2.846 | 0.744 | 2.443 | 3.967 | 0.001 | — | 0.424 |

### 第 18 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnMatmul_MatMulV3Common_MatMulV3` | 9.618 | 1.00x | 3.261 | 2.582 | 2.594 | 7.022 | 0.001 | — | 2.766 |
| npugraph_ex | `aclnnMatmul_MatMulV3Common_MatMulV3` | 9.182 | 1.05x | 3.210 | 2.541 | 2.554 | 6.612 | 0.001 | — | 2.292 |
| TileLang Ascend | `tl_mm_d0f45704_kernel` | 11.378 | 0.85x | 3.657 | 0.412 | 3.679 | 9.653 | 0.001 | — | 0.583 |
| TileLang PTO | `tl_mm_58806232_kernel` | 11.425 | 0.84x | 3.707 | 0.420 | 3.705 | 9.841 | 0.001 | — | 0.548 |
