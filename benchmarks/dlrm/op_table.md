# 算子分析表格

总表和分组均取诊断采集的每次 forward 均值。算子个数按 kernel 执行次数统计。组号沿用[详细报告](op_analysis.md)，省略无设备任务的组。

加速比 = 同一测例或组内的 Eager kernel 总耗时 / 该后端 kernel 总耗时。耗时先汇总再取三位小数。

MTE2、MTE3、SCALAR 分别合计 Cube 和 Vector 的同名流水线耗时。— 表示不适用，N/A 表示数据缺失。

## dlrm/dot-b256

| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |
| --- | ---: | ---: | ---: |
| Eager | 20 | 91.900 | 1.00x |
| Triton | 22 | 90.500 | 1.02x |
| TileLang Ascend | 10 | 42.540 | 2.16x |
| TileLang PTO | 10 | 43.843 | 2.10x |

### 第 01 组 · Linear + ReLU

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 2.642 |  | 0.109 | 0.595 | 0.042 | 0.343 | 0.002 | — | 1.716 |
| Eager | `aclnnRelu_Relu_Relu` | 1.715 |  | — | — | — | 0.187 | 0.289 | 0.052 | 0.954 |
| Eager | 单算子汇总 | 4.357 | 1.00x | 0.109 | 0.595 | 0.042 | 0.530 | 0.290 | 0.052 | 2.670 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 2.669 |  | 0.110 | 0.512 | 0.038 | 0.307 | 0.002 | — | 1.875 |
| Triton | `triton_poi_fused_addmm_relu_0` | 1.664 |  | — | — | — | 0.285 | 0.163 | 0.066 | 0.953 |
| Triton | Triton 汇总 | 4.333 | 1.01x | 0.110 | 0.512 | 0.038 | 0.592 | 0.164 | 0.066 | 2.827 |
| TileLang Ascend | `tl_mm_add_relu_d9e87436_kernel` | 2.203 | 1.98x | 0.163 | 0.066 | 0.061 | 0.415 | 0.273 | 0.063 | 0.940 |
| TileLang PTO | `tl_mm_add_relu_213ee466_kernel` | 2.348 | 1.86x | 0.166 | 0.069 | 0.060 | 0.415 | 0.272 | 0.045 | 1.383 |

### 第 02 组 · Linear + ReLU

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 3.127 |  | 0.223 | 0.922 | 0.071 | 0.403 | 0.002 | — | 1.959 |
| Eager | `aclnnRelu_Relu_Relu` | 1.972 |  | — | — | — | 0.553 | 0.324 | 0.047 | 0.847 |
| Eager | 单算子汇总 | 5.099 | 1.00x | 0.223 | 0.922 | 0.071 | 0.956 | 0.326 | 0.047 | 2.807 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 3.305 |  | 0.226 | 0.940 | 0.070 | 0.399 | 0.002 | — | 2.077 |
| Triton | `triton_poi_fused_addmm_relu_0` | 2.073 |  | — | — | — | 0.638 | 0.285 | 0.059 | 0.879 |
| Triton | Triton 汇总 | 5.378 | 0.95x | 0.226 | 0.940 | 0.070 | 1.037 | 0.287 | 0.059 | 2.955 |
| TileLang Ascend | `tl_mm_add_relu_7ef88bd7_kernel` | 2.594 | 1.97x | 0.406 | 0.058 | 0.100 | 0.767 | 0.310 | 0.045 | 1.087 |
| TileLang PTO | `tl_mm_add_relu_38b39776_kernel` | 3.248 | 1.57x | 0.430 | 0.063 | 0.105 | 0.730 | 0.306 | 0.038 | 2.390 |

### 第 03 组 · Linear + ReLU + cat + getitem + cat

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 2.714 |  | 0.209 | 0.753 | 0.047 | 0.317 | 0.001 | — | 1.692 |
| Eager | `aclnnRelu_Relu_Relu` | 1.490 |  | — | — | — | 0.174 | 0.315 | 0.047 | 0.772 |
| Eager | `aclnnCat_ConcatD_ConcatD` | 3.998 |  | — | — | — | 0.961 | 0.977 | 0.000 | 2.007 |
| Eager | `aclnnIndex_IndexAiCore_Index` | 3.545 |  | — | — | — | 0.360 | 0.004 | 1.065 | 1.983 |
| Eager | `aclnnCat_ConcatD_ConcatD` | 3.314 |  | — | — | — | 0.890 | 0.322 | 0.641 | 1.672 |
| Eager | 单算子汇总 | 15.060 | 1.00x | 0.209 | 0.753 | 0.047 | 2.700 | 1.619 | 1.754 | 8.126 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 2.784 |  | 0.217 | 0.640 | 0.047 | 0.324 | 0.002 | — | 1.875 |
| Triton | `triton_poi_fused_addmm_cat_index_relu_1` | 2.003 |  | — | — | — | 0.247 | 0.391 | 0.054 | 1.152 |
| Triton | `triton_poi_fused_addmm_cat_relu_2` | 1.745 |  | — | — | — | 0.295 | 0.343 | 0.000 | 0.825 |
| Triton | `triton_poi_fused_addmm_cat_relu_2` | 1.691 |  | — | — | — | 0.286 | 0.328 | 0.000 | 0.848 |
| Triton | `triton_poi_fused_addmm_cat_relu_2` | 1.669 |  | — | — | — | 0.285 | 0.328 | 0.000 | 0.815 |
| Triton | `triton_poi_fused_addmm_cat_relu_2` | 1.518 |  | — | — | — | 0.288 | 0.169 | 0.000 | 0.819 |
| Triton | `triton_poi_fused_index_3` | 2.068 |  | — | — | — | 0.005 | 0.002 | 1.172 | 0.543 |
| Triton | Triton 汇总 | 13.477 | 1.12x | 0.217 | 0.640 | 0.047 | 1.730 | 1.564 | 1.227 | 6.876 |
| TileLang Ascend | `tl_mm_add_relu_9988bf1a_kernel` | 2.106 |  | 0.224 | 0.053 | 0.079 | 0.742 | 0.269 | 0.047 | 0.742 |
| TileLang Ascend | `aclnnCat_ConcatD_ConcatD` | 4.245 |  | — | — | — | 1.170 | 1.101 | 0.000 | 2.005 |
| TileLang Ascend | `tl_gather_concat_55e59b49_kernel` | 3.823 |  | — | — | — | 0.006 | 0.003 | 2.868 | 0.784 |
| TileLang Ascend | TileLang Ascend 汇总 | 10.174 | 1.48x | 0.224 | 0.053 | 0.079 | 1.918 | 1.373 | 2.914 | 3.531 |
| TileLang PTO | `tl_mm_add_relu_9f9ba2cc_kernel` | 2.189 |  | 0.229 | 0.055 | 0.079 | 0.719 | 0.274 | 0.038 | 0.871 |
| TileLang PTO | `aclnnCat_ConcatD_ConcatD` | 4.282 |  | — | — | — | 1.156 | 1.157 | 0.000 | 1.917 |
| TileLang PTO | `tl_gather_concat_0ef7bae7_kernel` | 3.792 |  | — | — | — | 0.006 | 0.003 | 2.864 | 0.772 |
| TileLang PTO | TileLang PTO 汇总 | 10.263 | 1.47x | 0.229 | 0.055 | 0.079 | 1.881 | 1.434 | 2.901 | 3.561 |

### 第 04 组 · EmbeddingBag + EmbeddingBag + EmbeddingBag + EmbeddingBag

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.507 |  | — | — | — | 0.856 | 0.007 | 8.221 | 3.455 |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.542 |  | — | — | — | 0.952 | 0.007 | 8.236 | 3.496 |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.589 |  | — | — | — | 0.944 | 0.007 | 8.182 | 3.574 |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.533 |  | — | — | — | 0.944 | 0.007 | 8.293 | 3.447 |
| Eager | 单算子汇总 | 50.171 | 1.00x | — | — | — | 3.697 | 0.028 | 32.932 | 13.973 |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.502 |  | — | — | — | 0.898 | 0.007 | 8.378 | 3.241 |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.617 |  | — | — | — | 1.000 | 0.007 | 8.373 | 3.371 |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.553 |  | — | — | — | 0.994 | 0.007 | 8.336 | 3.355 |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.533 |  | — | — | — | 0.914 | 0.007 | 8.390 | 3.365 |
| Triton | Triton 汇总 | 50.205 | 1.00x | — | — | — | 3.806 | 0.028 | 33.477 | 13.332 |
| TileLang Ascend | `tl_embedding_bag_ee3f7fe4_kernel` | 17.347 | 2.89x | — | — | — | 0.006 | 0.003 | 4.775 | 16.321 |
| TileLang PTO | `tl_embedding_bag_9a60631b_kernel` | 16.900 | 2.97x | — | — | — | 0.006 | 0.003 | 4.620 | 15.699 |

### 第 07 组 · bmm

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnBatchMatMul_BatchMatMulV3Nd_BatchMatMulV3` | 3.566 | 1.00x | 0.410 | 0.463 | 0.128 | 0.522 | 0.002 | — | 2.344 |
| Triton | `aclnnBatchMatMul_BatchMatMulV3Nd_BatchMatMulV3` | 3.489 | 1.02x | 0.417 | 0.499 | 0.132 | 0.342 | 0.002 | — | 2.357 |
| TileLang Ascend | `tl_bmm_285531d1_kernel` | 3.255 | 1.10x | 0.795 | 1.590 | 0.337 | 1.565 | 0.002 | — | 0.784 |
| TileLang PTO | `tl_bmm_9d293b21_kernel` | 3.216 | 1.11x | 0.832 | 1.645 | 0.345 | 1.660 | 0.002 | — | 0.915 |

### 第 08 组 · Linear + ReLU

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 2.910 |  | 0.132 | 0.750 | 0.048 | 0.327 | 0.002 | — | 1.913 |
| Eager | `aclnnRelu_Relu_Relu` | 2.006 |  | — | — | — | 0.587 | 0.283 | 0.049 | 0.867 |
| Eager | 单算子汇总 | 4.916 | 1.00x | 0.132 | 0.750 | 0.048 | 0.914 | 0.285 | 0.049 | 2.780 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 2.969 |  | 0.138 | 0.766 | 0.048 | 0.345 | 0.002 | — | 1.937 |
| Triton | `triton_poi_fused_addmm_relu_0` | 2.100 |  | — | — | — | 0.623 | 0.289 | 0.059 | 0.918 |
| Triton | Triton 汇总 | 5.069 | 0.97x | 0.138 | 0.766 | 0.048 | 0.968 | 0.291 | 0.059 | 2.855 |
| TileLang Ascend | `tl_mm_add_relu_36f90c53_kernel` | 2.475 | 1.99x | 0.248 | 0.069 | 0.086 | 0.505 | 0.305 | 0.057 | 1.269 |
| TileLang PTO | `tl_mm_add_relu_5a018f89_kernel` | 3.040 | 1.62x | 0.242 | 0.068 | 0.082 | 0.427 | 0.300 | 0.040 | 2.553 |

### 第 09 组 · Linear + ReLU

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 2.760 |  | 0.212 | 0.825 | 0.059 | 0.288 | 0.001 | — | 1.669 |
| Eager | `aclnnRelu_Relu_Relu` | 1.504 |  | — | — | — | 0.183 | 0.246 | 0.050 | 0.850 |
| Eager | 单算子汇总 | 4.263 | 1.00x | 0.212 | 0.825 | 0.059 | 0.471 | 0.247 | 0.050 | 2.519 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 2.747 |  | 0.216 | 0.785 | 0.059 | 0.293 | 0.002 | — | 1.696 |
| Triton | `triton_poi_fused_addmm_relu_4` | 1.694 |  | — | — | — | 0.221 | 0.133 | 0.062 | 1.004 |
| Triton | Triton 汇总 | 4.441 | 0.96x | 0.216 | 0.785 | 0.059 | 0.514 | 0.135 | 0.062 | 2.700 |
| TileLang Ascend | `tl_mm_add_relu_dea4ac37_kernel` | 2.307 | 1.85x | 0.376 | 0.054 | 0.091 | 0.764 | 0.314 | 0.045 | 0.784 |
| TileLang PTO | `tl_mm_add_relu_8b88e4f7_kernel` | 2.422 | 1.76x | 0.392 | 0.057 | 0.094 | 0.779 | 0.317 | 0.038 | 0.873 |

### 第 10 组 · Linear + Sigmoid

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 2.482 |  | 0.144 | 0.490 | 0.037 | 0.207 | 0.002 | — | 1.743 |
| Eager | `aclnnSigmoid_SigmoidAiCore_Sigmoid` | 1.984 |  | — | — | — | 0.517 | 0.110 | 0.061 | 1.005 |
| Eager | 单算子汇总 | 4.467 | 1.00x | 0.144 | 0.490 | 0.037 | 0.724 | 0.111 | 0.061 | 2.748 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 2.537 |  | 0.145 | 0.505 | 0.035 | 0.203 | 0.002 | — | 1.767 |
| Triton | `triton_poi_fused_addmm_sigmoid_5` | 1.570 |  | — | — | — | 0.176 | 0.097 | 0.070 | 0.892 |
| Triton | Triton 汇总 | 4.107 | 1.09x | 0.145 | 0.505 | 0.035 | 0.379 | 0.099 | 0.070 | 2.659 |
| TileLang Ascend | `tl_mm_add_sigmoid_88c1d792_kernel` | 2.185 | 2.04x | 0.167 | 0.059 | 0.050 | 0.766 | 0.237 | 0.254 | 0.928 |
| TileLang PTO | `tl_mm_add_sigmoid_f84678a9_kernel` | 2.406 | 1.86x | 0.181 | 0.066 | 0.053 | 0.817 | 0.242 | 0.251 | 1.122 |

## dlrm/cat-b256

| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |
| --- | ---: | ---: | ---: |
| Eager | 17 | 82.347 | 1.00x |
| Triton | 20 | 85.367 | 0.96x |
| TileLang Ascend | 8 | 38.707 | 2.13x |
| TileLang PTO | 8 | 36.764 | 2.24x |

### 第 01 组 · Linear + ReLU

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 2.747 |  | 0.109 | 0.590 | 0.042 | 0.354 | 0.002 | — | 1.733 |
| Eager | `aclnnRelu_Relu_Relu` | 1.734 |  | — | — | — | 0.181 | 0.339 | 0.058 | 0.864 |
| Eager | 单算子汇总 | 4.481 | 1.00x | 0.109 | 0.590 | 0.042 | 0.535 | 0.341 | 0.058 | 2.597 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 2.689 |  | 0.108 | 0.645 | 0.037 | 0.316 | 0.002 | — | 1.773 |
| Triton | `triton_poi_fused_addmm_relu_0` | 1.660 |  | — | — | — | 0.285 | 0.162 | 0.064 | 0.945 |
| Triton | Triton 汇总 | 4.349 | 1.03x | 0.108 | 0.645 | 0.037 | 0.600 | 0.163 | 0.064 | 2.718 |
| TileLang Ascend | `tl_mm_add_relu_d9e87436_kernel` | 2.628 | 1.70x | 0.175 | 0.071 | 0.065 | 0.438 | 0.255 | 0.050 | 1.743 |
| TileLang PTO | `tl_mm_add_relu_213ee466_kernel` | 2.462 | 1.82x | 0.166 | 0.069 | 0.060 | 0.405 | 0.256 | 0.043 | 1.728 |

### 第 02 组 · Linear + ReLU

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 3.136 |  | 0.223 | 0.918 | 0.071 | 0.415 | 0.002 | — | 1.946 |
| Eager | `aclnnRelu_Relu_Relu` | 1.980 |  | — | — | — | 0.563 | 0.318 | 0.047 | 0.867 |
| Eager | 单算子汇总 | 5.116 | 1.00x | 0.223 | 0.918 | 0.071 | 0.978 | 0.319 | 0.047 | 2.813 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 3.150 |  | 0.224 | 0.920 | 0.070 | 0.396 | 0.002 | — | 1.975 |
| Triton | `triton_poi_fused_addmm_relu_0` | 2.064 |  | — | — | — | 0.626 | 0.283 | 0.059 | 0.887 |
| Triton | Triton 汇总 | 5.215 | 0.98x | 0.224 | 0.920 | 0.070 | 1.022 | 0.285 | 0.059 | 2.863 |
| TileLang Ascend | `tl_mm_add_relu_7ef88bd7_kernel` | 2.669 | 1.92x | 0.410 | 0.059 | 0.102 | 0.742 | 0.299 | 0.045 | 1.187 |
| TileLang PTO | `tl_mm_add_relu_38b39776_kernel` | 2.649 | 1.93x | 0.407 | 0.059 | 0.099 | 0.722 | 0.307 | 0.038 | 1.350 |

### 第 03 组 · Linear + ReLU + cat

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 2.677 |  | 0.214 | 0.727 | 0.047 | 0.352 | 0.001 | — | 1.711 |
| Eager | `aclnnRelu_Relu_Relu` | 1.391 |  | — | — | — | 0.170 | 0.251 | 0.047 | 0.753 |
| Eager | `aclnnCat_ConcatD_ConcatD` | 4.175 |  | — | — | — | 1.037 | 1.155 | 0.000 | 1.951 |
| Eager | 单算子汇总 | 8.242 | 1.00x | 0.214 | 0.727 | 0.047 | 1.560 | 1.407 | 0.047 | 4.415 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 2.768 |  | 0.209 | 0.767 | 0.045 | 0.317 | 0.001 | — | 1.732 |
| Triton | `triton_poi_fused_addmm_relu_1` | 1.885 |  | — | — | — | 0.234 | 0.313 | 0.051 | 1.048 |
| Triton | `triton_poi_fused_addmm_cat_relu_2` | 1.750 |  | — | — | — | 0.275 | 0.321 | 0.000 | 0.862 |
| Triton | `triton_poi_fused_addmm_cat_relu_2` | 1.720 |  | — | — | — | 0.275 | 0.322 | 0.000 | 0.884 |
| Triton | `triton_poi_fused_addmm_cat_relu_2` | 1.750 |  | — | — | — | 0.275 | 0.324 | 0.000 | 0.877 |
| Triton | `triton_poi_fused_addmm_cat_relu_2` | 1.618 |  | — | — | — | 0.286 | 0.171 | 0.000 | 0.919 |
| Triton | Triton 汇总 | 11.491 | 0.72x | 0.209 | 0.767 | 0.045 | 1.663 | 1.452 | 0.051 | 6.323 |
| TileLang Ascend | `tl_mm_add_relu_9988bf1a_kernel` | 2.308 |  | 0.239 | 0.056 | 0.084 | 0.766 | 0.268 | 0.047 | 0.957 |
| TileLang Ascend | `aclnnCat_ConcatD_ConcatD` | 4.317 |  | — | — | — | 1.158 | 1.092 | 0.000 | 2.034 |
| TileLang Ascend | TileLang Ascend 汇总 | 6.625 | 1.24x | 0.239 | 0.056 | 0.084 | 1.925 | 1.360 | 0.047 | 2.991 |
| TileLang PTO | `tl_mm_add_relu_9f9ba2cc_kernel` | 2.244 |  | 0.230 | 0.055 | 0.079 | 0.741 | 0.268 | 0.038 | 1.027 |
| TileLang PTO | `aclnnCat_ConcatD_ConcatD` | 4.276 |  | — | — | — | 1.158 | 1.171 | 0.000 | 1.932 |
| TileLang PTO | TileLang PTO 汇总 | 6.520 | 1.26x | 0.230 | 0.055 | 0.079 | 1.899 | 1.438 | 0.038 | 2.958 |

### 第 04 组 · EmbeddingBag + EmbeddingBag + EmbeddingBag + EmbeddingBag

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.625 |  | — | — | — | 1.050 | 0.007 | 8.163 | 3.399 |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.738 |  | — | — | — | 0.939 | 0.007 | 8.268 | 3.654 |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.572 |  | — | — | — | 1.031 | 0.007 | 8.225 | 3.450 |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.596 |  | — | — | — | 0.996 | 0.007 | 8.195 | 3.519 |
| Eager | 单算子汇总 | 50.531 | 1.00x | — | — | — | 4.016 | 0.028 | 32.851 | 14.022 |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.582 |  | — | — | — | 0.894 | 0.007 | 8.365 | 3.304 |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.559 |  | — | — | — | 0.985 | 0.007 | 8.324 | 3.378 |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.618 |  | — | — | — | 1.010 | 0.007 | 8.327 | 3.410 |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.530 |  | — | — | — | 0.956 | 0.007 | 8.318 | 3.381 |
| Triton | Triton 汇总 | 50.289 | 1.00x | — | — | — | 3.845 | 0.028 | 33.333 | 13.473 |
| TileLang Ascend | `tl_embedding_bag_ee3f7fe4_kernel` | 18.289 | 2.76x | — | — | — | 0.006 | 0.003 | 4.882 | 17.077 |
| TileLang PTO | `tl_embedding_bag_9a60631b_kernel` | 17.054 | 2.96x | — | — | — | 0.006 | 0.003 | 4.652 | 15.854 |

### 第 05 组 · Linear + ReLU

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 3.418 |  | 0.253 | 1.218 | 0.080 | 0.647 | 0.001 | — | 1.936 |
| Eager | `aclnnRelu_Relu_Relu` | 1.938 |  | — | — | — | 0.562 | 0.276 | 0.047 | 0.878 |
| Eager | 单算子汇总 | 5.356 | 1.00x | 0.253 | 1.218 | 0.080 | 1.209 | 0.278 | 0.047 | 2.813 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 3.362 |  | 0.252 | 1.195 | 0.079 | 0.602 | 0.002 | — | 1.922 |
| Triton | `triton_poi_fused_addmm_relu_0` | 2.064 |  | — | — | — | 0.636 | 0.282 | 0.060 | 0.885 |
| Triton | Triton 汇总 | 5.427 | 0.99x | 0.252 | 1.195 | 0.079 | 1.238 | 0.284 | 0.060 | 2.808 |
| TileLang Ascend | `tl_mm_add_relu_d41bcd7e_kernel` | 3.518 | 1.52x | 0.746 | 0.055 | 0.267 | 1.918 | 0.301 | 0.045 | 1.275 |
| TileLang PTO | `tl_mm_add_relu_5d449ae4_kernel` | 3.429 | 1.56x | 0.751 | 0.056 | 0.267 | 1.881 | 0.303 | 0.038 | 1.257 |

### 第 06 组 · Linear + ReLU

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 2.727 |  | 0.209 | 0.779 | 0.058 | 0.306 | 0.001 | — | 1.698 |
| Eager | `aclnnRelu_Relu_Relu` | 1.510 |  | — | — | — | 0.189 | 0.255 | 0.052 | 0.857 |
| Eager | 单算子汇总 | 4.238 | 1.00x | 0.209 | 0.779 | 0.058 | 0.496 | 0.256 | 0.052 | 2.555 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 2.861 |  | 0.214 | 0.790 | 0.059 | 0.271 | 0.002 | — | 1.804 |
| Triton | `triton_poi_fused_addmm_relu_3` | 1.613 |  | — | — | — | 0.234 | 0.137 | 0.065 | 0.960 |
| Triton | Triton 汇总 | 4.474 | 0.95x | 0.214 | 0.790 | 0.059 | 0.506 | 0.139 | 0.065 | 2.765 |
| TileLang Ascend | `tl_mm_add_relu_dea4ac37_kernel` | 2.539 | 1.67x | 0.404 | 0.058 | 0.098 | 0.770 | 0.274 | 0.045 | 1.052 |
| TileLang PTO | `tl_mm_add_relu_8b88e4f7_kernel` | 2.378 | 1.78x | 0.386 | 0.056 | 0.092 | 0.748 | 0.275 | 0.038 | 1.015 |

### 第 07 组 · Linear + Sigmoid

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 2.557 |  | 0.149 | 0.508 | 0.038 | 0.225 | 0.002 | — | 1.786 |
| Eager | `aclnnSigmoid_SigmoidAiCore_Sigmoid` | 1.827 |  | — | — | — | 0.565 | 0.126 | 0.063 | 0.890 |
| Eager | 单算子汇总 | 4.384 | 1.00x | 0.149 | 0.508 | 0.038 | 0.790 | 0.128 | 0.063 | 2.677 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 2.581 |  | 0.147 | 0.479 | 0.036 | 0.198 | 0.002 | — | 1.851 |
| Triton | `triton_poi_fused_addmm_sigmoid_4` | 1.541 |  | — | — | — | 0.180 | 0.104 | 0.062 | 0.942 |
| Triton | Triton 汇总 | 4.122 | 1.06x | 0.147 | 0.479 | 0.036 | 0.378 | 0.106 | 0.062 | 2.793 |
| TileLang Ascend | `tl_mm_add_sigmoid_88c1d792_kernel` | 2.439 | 1.80x | 0.177 | 0.063 | 0.054 | 0.800 | 0.183 | 0.254 | 1.097 |
| TileLang PTO | `tl_mm_add_sigmoid_f84678a9_kernel` | 2.272 | 1.93x | 0.174 | 0.063 | 0.051 | 0.777 | 0.172 | 0.251 | 0.936 |
