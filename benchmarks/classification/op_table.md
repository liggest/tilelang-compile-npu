# 算子分析表格

[常规性能报告](report.md)

总表和分组均取诊断采集的每次 forward 均值。算子个数按 kernel 执行次数统计。组号沿用[详细报告](op_analysis.md)，省略无设备任务的组。

加速比 = 同一测例或组内的 Eager kernel 总耗时 / 该后端 kernel 总耗时。耗时先汇总再取三位小数。

MTE2、MTE3、SCALAR 分别合计 Cube 和 Vector 的同名流水线耗时。— 表示不适用，N/A 表示数据缺失。

## classification/mlp-b256

| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |
| --- | ---: | ---: | ---: |
| Eager | 5 | 12.739 | 1.00x |
| Triton | 5 | 12.223 | 1.04x |
| TileLang Ascend | 3 | 7.549 | 1.69x |
| TileLang PTO | 3 | 8.344 | 1.53x |

### 第 01 组 · Linear + ReLU

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 2.930 |  | 0.349 | 0.998 | 0.083 | 0.379 | 0.002 | — | 1.590 |
| Eager | `aclnnRelu_Relu_Relu` | 2.300 |  | — | — | — | 0.630 | 0.356 | 0.051 | 0.968 |
| Eager | 单算子汇总 | 5.230 | 1.00x | 0.349 | 0.998 | 0.083 | 1.010 | 0.358 | 0.051 | 2.558 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 2.841 |  | 0.342 | 1.034 | 0.081 | 0.375 | 0.002 | — | 1.477 |
| Triton | `triton_poi_fused_addmm_relu_0` | 2.042 |  | — | — | — | 0.760 | 0.329 | 0.116 | 0.604 |
| Triton | Triton 汇总 | 4.883 | 1.07x | 0.342 | 1.034 | 0.081 | 1.135 | 0.331 | 0.116 | 2.081 |
| TileLang Ascend | `tl_mm_add_relu_3eb7c523_kernel` | 2.959 | 1.77x | 0.508 | 0.072 | 0.138 | 0.565 | 0.161 | 0.051 | 1.802 |
| TileLang PTO | `tl_mm_add_relu_33cb986e_kernel` | 3.475 | 1.51x | 0.520 | 0.075 | 0.140 | 0.568 | 0.158 | 0.050 | 2.564 |

### 第 02 组 · Linear + ReLU

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 3.069 |  | 0.361 | 1.254 | 0.113 | 0.508 | 0.002 | — | 1.536 |
| Eager | `aclnnRelu_Relu_Relu` | 1.983 |  | — | — | — | 0.609 | 0.326 | 0.049 | 0.723 |
| Eager | 单算子汇总 | 5.052 | 1.00x | 0.361 | 1.254 | 0.113 | 1.117 | 0.327 | 0.049 | 2.259 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 3.030 |  | 0.368 | 1.241 | 0.114 | 0.519 | 0.002 | — | 1.496 |
| Triton | `triton_poi_fused_addmm_relu_1` | 1.914 |  | — | — | — | 0.664 | 0.311 | 0.063 | 0.664 |
| Triton | Triton 汇总 | 4.944 | 1.02x | 0.368 | 1.241 | 0.114 | 1.183 | 0.313 | 0.063 | 2.160 |
| TileLang Ascend | `tl_mm_add_relu_43885895_kernel` | 2.675 | 1.89x | 0.690 | 0.055 | 0.173 | 0.650 | 0.129 | 0.045 | 1.062 |
| TileLang PTO | `tl_mm_add_relu_1588e2bf_kernel` | 2.858 | 1.77x | 0.714 | 0.057 | 0.179 | 0.630 | 0.123 | 0.038 | 1.380 |

### 第 03 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 2.457 | 1.00x | 0.211 | 0.788 | 0.047 | 0.354 | 0.001 | — | 1.397 |
| Triton | `aclnnAddmm_MatMulV3Common_MatMulV3` | 2.395 | 1.03x | 0.212 | 0.794 | 0.047 | 0.351 | 0.001 | — | 1.343 |
| TileLang Ascend | `tl_addmm_6b44e5fe_kernel` | 1.916 | 1.28x | 0.227 | 0.053 | 0.091 | 0.492 | 0.160 | 0.044 | 0.855 |
| TileLang PTO | `tl_addmm_9bc7c05d_kernel` | 2.011 | 1.22x | 0.237 | 0.056 | 0.094 | 0.491 | 0.151 | 0.036 | 0.989 |
