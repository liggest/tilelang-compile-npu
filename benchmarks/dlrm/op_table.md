# 算子分析表格

[常规性能报告](report.md)

总表和分组均取诊断采集的每次 forward 均值。算子个数按 kernel 执行次数统计。组号沿用[详细报告](op_analysis.md)，省略无设备任务的组。

加速比 = 同一测例或组内的 Eager kernel 总耗时 / 该后端 kernel 总耗时。耗时先汇总再取三位小数。

MTE2、MTE3、SCALAR 分别合计 Cube 和 Vector 的同名流水线耗时。— 表示不适用，N/A 表示数据缺失。

## dlrm/dot-b256

| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |
| --- | ---: | ---: | ---: |
| Eager | 20 | 87.656 | 1.00x |
| Triton | 22 | 85.075 | 1.03x |
| TileLang Ascend | 10 | 26.387 | 3.32x |
| TileLang PTO | 10 | 26.591 | 3.30x |

### 第 01 组 · Linear + ReLU

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 2.542 |  | 0.112 | 0.615 | 0.043 | 0.352 | 0.002 | — | 1.498 |
| Eager | `aclnnRelu_Relu_Relu` | 1.651 |  | — | — | — | 0.188 | 0.299 | 0.052 | 0.832 |
| Eager | 单算子汇总 | 4.193 | 1.00x | 0.112 | 0.615 | 0.043 | 0.540 | 0.301 | 0.052 | 2.330 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 2.526 |  | 0.114 | 0.570 | 0.040 | 0.362 | 0.002 | — | 1.565 |
| Triton | `triton_poi_fused_addmm_relu_0` | 1.442 |  | — | — | — | 0.287 | 0.167 | 0.069 | 0.704 |
| Triton | Triton 汇总 | 3.969 | 1.06x | 0.114 | 0.570 | 0.040 | 0.650 | 0.169 | 0.069 | 2.269 |
| TileLang Ascend | `tl_mm_add_relu_72cac383_kernel` | 2.252 | 1.86x | 0.157 | 0.064 | 0.058 | 0.420 | 0.201 | 0.051 | 1.170 |
| TileLang PTO | `tl_mm_add_relu_14f3704f_kernel` | 2.466 | 1.70x | 0.164 | 0.068 | 0.059 | 0.418 | 0.200 | 0.043 | 1.528 |

### 第 02 组 · Linear + ReLU

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 2.848 |  | 0.223 | 0.933 | 0.071 | 0.408 | 0.002 | — | 1.621 |
| Eager | `aclnnRelu_Relu_Relu` | 1.959 |  | — | — | — | 0.568 | 0.332 | 0.047 | 0.734 |
| Eager | 单算子汇总 | 4.807 | 1.00x | 0.223 | 0.933 | 0.071 | 0.976 | 0.334 | 0.047 | 2.355 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 2.976 |  | 0.225 | 0.958 | 0.071 | 0.412 | 0.002 | — | 1.710 |
| Triton | `triton_poi_fused_addmm_relu_0` | 1.891 |  | — | — | — | 0.665 | 0.307 | 0.062 | 0.635 |
| Triton | Triton 汇总 | 4.867 | 0.99x | 0.225 | 0.958 | 0.071 | 1.077 | 0.309 | 0.062 | 2.346 |
| TileLang Ascend | `tl_mm_add_relu_2ceee1a7_kernel` | 2.342 | 2.05x | 0.418 | 0.060 | 0.119 | 0.506 | 0.126 | 0.045 | 1.092 |
| TileLang PTO | `tl_mm_add_relu_b788097e_kernel` | 2.347 | 2.05x | 0.411 | 0.060 | 0.115 | 0.497 | 0.125 | 0.038 | 1.146 |

### 第 03 组 · Linear + ReLU + cat + getitem + cat

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 2.577 |  | 0.216 | 0.773 | 0.048 | 0.335 | 0.002 | — | 1.465 |
| Eager | `aclnnRelu_Relu_Relu` | 1.475 |  | — | — | — | 0.166 | 0.336 | 0.048 | 0.650 |
| Eager | `aclnnCat_ConcatD_ConcatD` | 3.431 |  | — | — | — | 1.023 | 0.970 | 0.000 | 1.272 |
| Eager | `aclnnIndex_IndexAiCore_Index` | 3.008 |  | — | — | — | 0.360 | 0.004 | 1.048 | 1.300 |
| Eager | `aclnnCat_ConcatD_ConcatD` | 3.117 |  | — | — | — | 0.892 | 0.313 | 0.648 | 1.320 |
| Eager | 单算子汇总 | 13.607 | 1.00x | 0.216 | 0.773 | 0.048 | 2.776 | 1.624 | 1.743 | 6.006 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 2.645 |  | 0.221 | 0.674 | 0.049 | 0.350 | 0.002 | — | 1.548 |
| Triton | `triton_poi_fused_addmm_cat_index_relu_1` | 1.779 |  | — | — | — | 0.228 | 0.442 | 0.065 | 0.764 |
| Triton | `triton_poi_fused_addmm_cat_relu_2` | 1.681 |  | — | — | — | 0.312 | 0.394 | 0.000 | 0.638 |
| Triton | `triton_poi_fused_addmm_cat_relu_2` | 1.515 |  | — | — | — | 0.296 | 0.367 | 0.000 | 0.613 |
| Triton | `triton_poi_fused_addmm_cat_relu_2` | 1.518 |  | — | — | — | 0.291 | 0.370 | 0.000 | 0.618 |
| Triton | `triton_poi_fused_addmm_cat_relu_2` | 1.374 |  | — | — | — | 0.304 | 0.196 | 0.000 | 0.637 |
| Triton | `triton_poi_fused_index_3` | 1.981 |  | — | — | — | 0.005 | 0.002 | 1.123 | 0.526 |
| Triton | Triton 汇总 | 12.493 | 1.09x | 0.221 | 0.674 | 0.049 | 1.786 | 1.772 | 1.188 | 5.345 |
| TileLang Ascend | `tl_mm_add_relu_b8e7d468_kernel` | 1.892 |  | 0.226 | 0.053 | 0.091 | 0.464 | 0.156 | 0.046 | 0.774 |
| TileLang Ascend | `aclnnCat_ConcatD_ConcatD` | 3.602 |  | — | — | — | 1.035 | 1.044 | 0.000 | 1.383 |
| TileLang Ascend | `tl_gather_concat_55e59b49_kernel` | 4.162 |  | — | — | — | 0.007 | 0.003 | 2.847 | 1.149 |
| TileLang Ascend | TileLang Ascend 汇总 | 9.656 | 1.41x | 0.226 | 0.053 | 0.091 | 1.505 | 1.203 | 2.893 | 3.306 |
| TileLang PTO | `tl_mm_add_relu_2d15da14_kernel` | 1.898 |  | 0.228 | 0.054 | 0.090 | 0.457 | 0.155 | 0.038 | 0.879 |
| TileLang PTO | `aclnnCat_ConcatD_ConcatD` | 3.540 |  | — | — | — | 1.076 | 1.036 | 0.000 | 1.323 |
| TileLang PTO | `tl_gather_concat_0ef7bae7_kernel` | 4.208 |  | — | — | — | 0.007 | 0.003 | 2.828 | 1.191 |
| TileLang PTO | TileLang PTO 汇总 | 9.646 | 1.41x | 0.228 | 0.054 | 0.090 | 1.539 | 1.194 | 2.867 | 3.393 |

### 第 04 组 · EmbeddingBag + EmbeddingBag + EmbeddingBag + EmbeddingBag

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.094 |  | — | — | — | 1.037 | 0.007 | 8.813 | 2.089 |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.129 |  | — | — | — | 1.077 | 0.007 | 8.818 | 2.107 |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.243 |  | — | — | — | 1.153 | 0.007 | 8.754 | 2.202 |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.144 |  | — | — | — | 1.020 | 0.007 | 8.869 | 2.144 |
| Eager | 单算子汇总 | 48.609 | 1.00x | — | — | — | 4.288 | 0.028 | 35.254 | 8.542 |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.047 |  | — | — | — | 1.063 | 0.007 | 8.831 | 1.967 |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.055 |  | — | — | — | 1.162 | 0.007 | 8.786 | 2.002 |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.075 |  | — | — | — | 1.033 | 0.007 | 8.846 | 2.089 |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.024 |  | — | — | — | 1.069 | 0.007 | 8.822 | 2.054 |
| Triton | Triton 汇总 | 48.201 | 1.01x | — | — | — | 4.328 | 0.028 | 35.284 | 8.111 |
| TileLang Ascend | `tl_embedding_bag_d0872320_kernel` | 3.447 | 14.10x | — | — | — | 0.006 | 0.003 | 2.568 | 0.590 |
| TileLang PTO | `tl_embedding_bag_5b0c6ce0_kernel` | 3.356 | 14.48x | — | — | — | 0.006 | 0.003 | 2.475 | 0.601 |

### 第 07 组 · bmm

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnBatchMatMul_BatchMatMulV3Nd_BatchMatMulV3` | 3.480 | 1.00x | 0.443 | 0.483 | 0.139 | 0.587 | 0.002 | — | 2.000 |
| Triton | `aclnnBatchMatMul_BatchMatMulV3Nd_BatchMatMulV3` | 3.200 | 1.09x | 0.442 | 0.542 | 0.140 | 0.356 | 0.002 | — | 1.879 |
| TileLang Ascend | `tl_bmm_7e83a55b_kernel` | 2.477 | 1.41x | 0.642 | 0.961 | 0.261 | 0.808 | 0.002 | — | 0.763 |
| TileLang PTO | `tl_bmm_f508400c_kernel` | 2.545 | 1.37x | 0.643 | 0.992 | 0.266 | 0.836 | 0.002 | — | 0.864 |

### 第 08 组 · Linear + ReLU

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 2.717 |  | 0.134 | 0.799 | 0.048 | 0.337 | 0.002 | — | 1.645 |
| Eager | `aclnnRelu_Relu_Relu` | 1.982 |  | — | — | — | 0.608 | 0.283 | 0.049 | 0.727 |
| Eager | 单算子汇总 | 4.700 | 1.00x | 0.134 | 0.799 | 0.048 | 0.944 | 0.285 | 0.049 | 2.372 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 2.654 |  | 0.136 | 0.784 | 0.048 | 0.358 | 0.002 | — | 1.558 |
| Triton | `triton_poi_fused_addmm_relu_0` | 1.910 |  | — | — | — | 0.666 | 0.312 | 0.063 | 0.655 |
| Triton | Triton 汇总 | 4.564 | 1.03x | 0.136 | 0.784 | 0.048 | 1.024 | 0.314 | 0.063 | 2.213 |
| TileLang Ascend | `tl_mm_add_relu_1df5eb05_kernel` | 2.106 | 2.23x | 0.224 | 0.062 | 0.078 | 0.459 | 0.240 | 0.046 | 1.095 |
| TileLang PTO | `tl_mm_add_relu_ae59b540_kernel` | 2.216 | 2.12x | 0.227 | 0.064 | 0.077 | 0.456 | 0.238 | 0.042 | 1.206 |

### 第 09 组 · Linear + ReLU

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 2.560 |  | 0.213 | 0.833 | 0.060 | 0.291 | 0.002 | — | 1.426 |
| Eager | `aclnnRelu_Relu_Relu` | 1.530 |  | — | — | — | 0.188 | 0.274 | 0.053 | 0.737 |
| Eager | 单算子汇总 | 4.090 | 1.00x | 0.213 | 0.833 | 0.060 | 0.478 | 0.276 | 0.053 | 2.163 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 2.469 |  | 0.213 | 0.794 | 0.059 | 0.293 | 0.002 | — | 1.353 |
| Triton | `triton_poi_fused_addmm_relu_4` | 1.504 |  | — | — | — | 0.234 | 0.146 | 0.067 | 0.655 |
| Triton | Triton 汇总 | 3.974 | 1.03x | 0.213 | 0.794 | 0.059 | 0.527 | 0.147 | 0.067 | 2.008 |
| TileLang Ascend | `tl_mm_add_relu_75f6d7df_kernel` | 2.105 | 1.94x | 0.375 | 0.054 | 0.107 | 0.494 | 0.212 | 0.045 | 0.785 |
| TileLang PTO | `tl_mm_add_relu_614e2003_kernel` | 2.020 | 2.03x | 0.370 | 0.054 | 0.104 | 0.493 | 0.210 | 0.038 | 0.830 |

### 第 10 组 · Linear + Sigmoid

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 2.374 |  | 0.148 | 0.515 | 0.038 | 0.226 | 0.002 | — | 1.492 |
| Eager | `aclnnSigmoid_SigmoidAiCore_Sigmoid` | 1.795 |  | — | — | — | 0.546 | 0.091 | 0.062 | 0.692 |
| Eager | 单算子汇总 | 4.169 | 1.00x | 0.148 | 0.515 | 0.038 | 0.772 | 0.093 | 0.062 | 2.184 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 2.324 |  | 0.149 | 0.510 | 0.037 | 0.213 | 0.002 | — | 1.424 |
| Triton | `triton_poi_fused_addmm_sigmoid_5` | 1.484 |  | — | — | — | 0.172 | 0.099 | 0.066 | 0.611 |
| Triton | Triton 汇总 | 3.808 | 1.09x | 0.149 | 0.510 | 0.037 | 0.385 | 0.101 | 0.066 | 2.035 |
| TileLang Ascend | `tl_mm_add_sigmoid_ad9723a6_kernel` | 2.003 | 2.08x | 0.181 | 0.065 | 0.057 | 0.401 | 0.230 | 0.253 | 0.918 |
| TileLang PTO | `tl_mm_add_sigmoid_f7fd13e4_kernel` | 1.994 | 2.09x | 0.181 | 0.066 | 0.054 | 0.399 | 0.225 | 0.250 | 0.966 |

## dlrm/cat-b256

| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |
| --- | ---: | ---: | ---: |
| Eager | 17 | 78.291 | 1.00x |
| Triton | 20 | 80.768 | 0.97x |
| TileLang Ascend | 8 | 20.253 | 3.87x |
| TileLang PTO | 8 | 20.849 | 3.76x |

### 第 01 组 · Linear + ReLU

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 2.430 |  | 0.114 | 0.619 | 0.044 | 0.367 | 0.002 | — | 1.459 |
| Eager | `aclnnRelu_Relu_Relu` | 1.674 |  | — | — | — | 0.195 | 0.383 | 0.054 | 0.762 |
| Eager | 单算子汇总 | 4.104 | 1.00x | 0.114 | 0.619 | 0.044 | 0.562 | 0.385 | 0.054 | 2.221 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 2.457 |  | 0.110 | 0.688 | 0.039 | 0.348 | 0.002 | — | 1.450 |
| Triton | `triton_poi_fused_addmm_relu_0` | 1.451 |  | — | — | — | 0.287 | 0.177 | 0.067 | 0.707 |
| Triton | Triton 汇总 | 3.908 | 1.05x | 0.110 | 0.688 | 0.039 | 0.635 | 0.179 | 0.067 | 2.157 |
| TileLang Ascend | `tl_mm_add_relu_72cac383_kernel` | 2.193 | 1.87x | 0.158 | 0.064 | 0.059 | 0.427 | 0.213 | 0.050 | 1.333 |
| TileLang PTO | `tl_mm_add_relu_14f3704f_kernel` | 2.647 | 1.55x | 0.162 | 0.067 | 0.059 | 0.424 | 0.212 | 0.042 | 2.031 |

### 第 02 组 · Linear + ReLU

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 2.855 |  | 0.226 | 0.940 | 0.072 | 0.419 | 0.002 | — | 1.616 |
| Eager | `aclnnRelu_Relu_Relu` | 2.003 |  | — | — | — | 0.586 | 0.335 | 0.047 | 0.758 |
| Eager | 单算子汇总 | 4.858 | 1.00x | 0.226 | 0.940 | 0.072 | 1.005 | 0.337 | 0.047 | 2.375 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 2.888 |  | 0.227 | 0.955 | 0.071 | 0.414 | 0.002 | — | 1.634 |
| Triton | `triton_poi_fused_addmm_relu_0` | 1.894 |  | — | — | — | 0.674 | 0.308 | 0.063 | 0.633 |
| Triton | Triton 汇总 | 4.782 | 1.02x | 0.227 | 0.955 | 0.071 | 1.088 | 0.310 | 0.063 | 2.267 |
| TileLang Ascend | `tl_mm_add_relu_2ceee1a7_kernel` | 2.337 | 2.08x | 0.415 | 0.060 | 0.119 | 0.512 | 0.125 | 0.045 | 1.037 |
| TileLang PTO | `tl_mm_add_relu_b788097e_kernel` | 2.343 | 2.07x | 0.413 | 0.060 | 0.116 | 0.507 | 0.125 | 0.038 | 1.066 |

### 第 03 组 · Linear + ReLU + cat

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 2.495 |  | 0.217 | 0.709 | 0.048 | 0.343 | 0.002 | — | 1.423 |
| Eager | `aclnnRelu_Relu_Relu` | 1.426 |  | — | — | — | 0.170 | 0.261 | 0.051 | 0.667 |
| Eager | `aclnnCat_ConcatD_ConcatD` | 3.527 |  | — | — | — | 1.037 | 1.103 | 0.000 | 1.260 |
| Eager | 单算子汇总 | 7.448 | 1.00x | 0.217 | 0.709 | 0.048 | 1.550 | 1.365 | 0.051 | 3.350 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 2.519 |  | 0.213 | 0.797 | 0.047 | 0.343 | 0.002 | — | 1.387 |
| Triton | `triton_poi_fused_addmm_relu_1` | 1.636 |  | — | — | — | 0.281 | 0.365 | 0.067 | 0.656 |
| Triton | `triton_poi_fused_addmm_cat_relu_2` | 1.680 |  | — | — | — | 0.273 | 0.347 | 0.000 | 0.574 |
| Triton | `triton_poi_fused_addmm_cat_relu_2` | 1.524 |  | — | — | — | 0.283 | 0.354 | 0.000 | 0.643 |
| Triton | `triton_poi_fused_addmm_cat_relu_2` | 1.578 |  | — | — | — | 0.305 | 0.358 | 0.000 | 0.642 |
| Triton | `triton_poi_fused_addmm_cat_relu_2` | 1.428 |  | — | — | — | 0.295 | 0.190 | 0.000 | 0.708 |
| Triton | Triton 汇总 | 10.365 | 0.72x | 0.213 | 0.797 | 0.047 | 1.779 | 1.615 | 0.067 | 4.610 |
| TileLang Ascend | `tl_mm_add_relu_b8e7d468_kernel` | 1.961 |  | 0.232 | 0.055 | 0.092 | 0.474 | 0.159 | 0.046 | 0.845 |
| TileLang Ascend | `aclnnCat_ConcatD_ConcatD` | 3.779 |  | — | — | — | 1.102 | 1.143 | 0.000 | 1.407 |
| TileLang Ascend | TileLang Ascend 汇总 | 5.740 | 1.30x | 0.232 | 0.055 | 0.092 | 1.576 | 1.302 | 0.046 | 2.251 |
| TileLang PTO | `tl_mm_add_relu_2d15da14_kernel` | 2.031 |  | 0.240 | 0.057 | 0.094 | 0.466 | 0.160 | 0.038 | 1.005 |
| TileLang PTO | `aclnnCat_ConcatD_ConcatD` | 3.718 |  | — | — | — | 1.097 | 1.165 | 0.000 | 1.333 |
| TileLang PTO | TileLang PTO 汇总 | 5.749 | 1.30x | 0.240 | 0.057 | 0.094 | 1.562 | 1.325 | 0.038 | 2.339 |

### 第 04 组 · EmbeddingBag + EmbeddingBag + EmbeddingBag + EmbeddingBag

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.195 |  | — | — | — | 1.146 | 0.007 | 8.856 | 2.095 |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.109 |  | — | — | — | 1.062 | 0.007 | 8.716 | 2.205 |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.176 |  | — | — | — | 1.137 | 0.007 | 8.863 | 2.085 |
| Eager | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.249 |  | — | — | — | 1.184 | 0.007 | 8.784 | 2.155 |
| Eager | 单算子汇总 | 48.730 | 1.00x | — | — | — | 4.529 | 0.028 | 35.218 | 8.540 |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.343 |  | — | — | — | 0.941 | 0.007 | 8.878 | 2.098 |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.128 |  | — | — | — | 1.114 | 0.007 | 8.791 | 2.134 |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.133 |  | — | — | — | 1.098 | 0.007 | 8.794 | 2.131 |
| Triton | `aclnnEmbeddingBag_EmbeddingBag_EmbeddingBag` | 12.133 |  | — | — | — | 1.001 | 0.007 | 8.835 | 2.181 |
| Triton | Triton 汇总 | 48.737 | 1.00x | — | — | — | 4.153 | 0.028 | 35.298 | 8.543 |
| TileLang Ascend | `tl_embedding_bag_d0872320_kernel` | 3.411 | 14.29x | — | — | — | 0.006 | 0.003 | 2.492 | 0.589 |
| TileLang PTO | `tl_embedding_bag_5b0c6ce0_kernel` | 3.382 | 14.41x | — | — | — | 0.006 | 0.003 | 2.444 | 0.580 |

### 第 05 组 · Linear + ReLU

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 3.141 |  | 0.259 | 1.218 | 0.082 | 0.644 | 0.002 | — | 1.631 |
| Eager | `aclnnRelu_Relu_Relu` | 2.060 |  | — | — | — | 0.628 | 0.305 | 0.051 | 0.798 |
| Eager | 单算子汇总 | 5.201 | 1.00x | 0.259 | 1.218 | 0.082 | 1.272 | 0.307 | 0.051 | 2.429 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 3.078 |  | 0.252 | 1.236 | 0.079 | 0.623 | 0.002 | — | 1.571 |
| Triton | `triton_poi_fused_addmm_relu_0` | 1.892 |  | — | — | — | 0.673 | 0.309 | 0.063 | 0.639 |
| Triton | Triton 汇总 | 4.970 | 1.05x | 0.252 | 1.236 | 0.079 | 1.296 | 0.310 | 0.063 | 2.210 |
| TileLang Ascend | `tl_mm_add_relu_2c682b1b_kernel` | 2.591 | 2.01x | 0.575 | 0.054 | 0.267 | 1.148 | 0.157 | 0.045 | 1.046 |
| TileLang PTO | `tl_mm_add_relu_0667e412_kernel` | 2.596 | 2.00x | 0.575 | 0.055 | 0.265 | 1.165 | 0.158 | 0.038 | 1.065 |

### 第 06 组 · Linear + ReLU

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 2.570 |  | 0.218 | 0.819 | 0.061 | 0.294 | 0.002 | — | 1.450 |
| Eager | `aclnnRelu_Relu_Relu` | 1.420 |  | — | — | — | 0.178 | 0.244 | 0.051 | 0.667 |
| Eager | 单算子汇总 | 3.990 | 1.00x | 0.218 | 0.819 | 0.061 | 0.473 | 0.245 | 0.051 | 2.117 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 2.606 |  | 0.218 | 0.823 | 0.060 | 0.281 | 0.002 | — | 1.477 |
| Triton | `triton_poi_fused_addmm_relu_3` | 1.468 |  | — | — | — | 0.248 | 0.149 | 0.071 | 0.746 |
| Triton | Triton 汇总 | 4.074 | 0.98x | 0.218 | 0.823 | 0.060 | 0.530 | 0.151 | 0.071 | 2.223 |
| TileLang Ascend | `tl_mm_add_relu_75f6d7df_kernel` | 2.080 | 1.92x | 0.378 | 0.055 | 0.106 | 0.503 | 0.199 | 0.045 | 0.818 |
| TileLang PTO | `tl_mm_add_relu_614e2003_kernel` | 2.187 | 1.82x | 0.388 | 0.057 | 0.107 | 0.503 | 0.200 | 0.038 | 1.045 |

### 第 07 组 · Linear + Sigmoid

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 2.339 |  | 0.147 | 0.475 | 0.038 | 0.211 | 0.002 | — | 1.481 |
| Eager | `aclnnSigmoid_SigmoidAiCore_Sigmoid` | 1.621 |  | — | — | — | 0.571 | 0.104 | 0.063 | 0.706 |
| Eager | 单算子汇总 | 3.960 | 1.00x | 0.147 | 0.475 | 0.038 | 0.782 | 0.106 | 0.063 | 2.187 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 2.392 |  | 0.150 | 0.507 | 0.037 | 0.214 | 0.002 | — | 1.512 |
| Triton | `triton_poi_fused_addmm_sigmoid_4` | 1.540 |  | — | — | — | 0.195 | 0.114 | 0.065 | 0.741 |
| Triton | Triton 汇总 | 3.931 | 1.01x | 0.150 | 0.507 | 0.037 | 0.408 | 0.116 | 0.065 | 2.254 |
| TileLang Ascend | `tl_mm_add_sigmoid_ad9723a6_kernel` | 1.902 | 2.08x | 0.173 | 0.062 | 0.054 | 0.384 | 0.177 | 0.252 | 0.883 |
| TileLang PTO | `tl_mm_add_sigmoid_f7fd13e4_kernel` | 1.945 | 2.04x | 0.176 | 0.064 | 0.052 | 0.393 | 0.166 | 0.250 | 0.909 |
