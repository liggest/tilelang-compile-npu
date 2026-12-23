# 算子分析表格

总表和分组均取诊断采集的每次 forward 均值。算子个数按 kernel 执行次数统计。组号沿用[详细报告](op_analysis.md)，省略无设备任务的组。

加速比 = 同一测例或组内的 Eager kernel 总耗时 / 该后端 kernel 总耗时。耗时先汇总再取三位小数。

MTE2、MTE3、SCALAR 分别合计 Cube 和 Vector 的同名流水线耗时。— 表示不适用，N/A 表示数据缺失。

## classification/mlp-b256

| 后端 | 算子个数 | kernel 总耗时 (μs) | 加速比 |
| --- | ---: | ---: | ---: |
| Eager | 5 | 12.707 | 1.00x |
| Triton | 5 | 12.204 | 1.04x |
| TileLang Ascend | 3 | 8.287 | 1.53x |
| TileLang PTO | 3 | 8.753 | 1.45x |

### 第 01 组 · Linear + ReLU

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 2.941 |  | 0.350 | 1.000 | 0.083 | 0.380 | 0.002 | — | 1.592 |
| Eager | `aclnnRelu_Relu_Relu` | 2.292 |  | — | — | — | 0.625 | 0.354 | 0.051 | 0.978 |
| Eager | 单算子汇总 | 5.233 | 1.00x | 0.350 | 1.000 | 0.083 | 1.005 | 0.355 | 0.051 | 2.570 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 2.832 |  | 0.342 | 1.036 | 0.081 | 0.376 | 0.002 | — | 1.483 |
| Triton | `triton_poi_fused_addmm_relu_0` | 2.034 |  | — | — | — | 0.680 | 0.321 | 0.077 | 0.732 |
| Triton | Triton 汇总 | 4.866 | 1.08x | 0.342 | 1.036 | 0.081 | 1.056 | 0.323 | 0.077 | 2.214 |
| TileLang Ascend | `tl_mm_add_relu_2e097b06_kernel` | 3.140 | 1.67x | 0.527 | 0.075 | 0.143 | 0.590 | 0.315 | 0.051 | 1.945 |
| TileLang PTO | `tl_mm_add_relu_a1da0bf6_kernel` | 3.409 | 1.54x | 0.534 | 0.077 | 0.144 | 0.577 | 0.316 | 0.050 | 2.402 |

### 第 02 组 · Linear + ReLU

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 3.072 |  | 0.363 | 1.244 | 0.114 | 0.508 | 0.002 | — | 1.549 |
| Eager | `aclnnRelu_Relu_Relu` | 1.941 |  | — | — | — | 0.584 | 0.316 | 0.048 | 0.717 |
| Eager | 单算子汇总 | 5.013 | 1.00x | 0.363 | 1.244 | 0.114 | 1.092 | 0.318 | 0.048 | 2.267 |
| Triton | `aclnnMm_MatMulV3Common_MatMulV3` | 3.039 |  | 0.368 | 1.243 | 0.114 | 0.519 | 0.002 | — | 1.505 |
| Triton | `triton_poi_fused_addmm_relu_1` | 1.899 |  | — | — | — | 0.659 | 0.310 | 0.062 | 0.655 |
| Triton | Triton 汇总 | 4.938 | 1.02x | 0.368 | 1.243 | 0.114 | 1.178 | 0.312 | 0.062 | 2.161 |
| TileLang Ascend | `tl_mm_add_relu_b0e7b39a_kernel` | 2.909 | 1.72x | 0.680 | 0.054 | 0.145 | 0.883 | 0.315 | 0.045 | 1.084 |
| TileLang PTO | `tl_mm_add_relu_86ce19d3_kernel` | 3.060 | 1.64x | 0.698 | 0.056 | 0.149 | 0.857 | 0.315 | 0.038 | 1.376 |

### 第 03 组 · Linear

| 后端 | 算子 | kernel(μs) | 加速比 | MAC(μs) | FIXPIPE(μs) | MTE1(μs) | MTE2(μs) | MTE3(μs) | VEC(μs) | SCALAR(μs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | `aclnnAddmm_MatMulV3Common_MatMulV3` | 2.461 | 1.00x | 0.214 | 0.793 | 0.047 | 0.354 | 0.002 | — | 1.410 |
| Triton | `aclnnAddmm_MatMulV3Common_MatMulV3` | 2.400 | 1.03x | 0.211 | 0.798 | 0.047 | 0.354 | 0.001 | — | 1.345 |
| TileLang Ascend | `tl_addmm_df8e9c29_kernel` | 2.237 | 1.10x | 0.230 | 0.054 | 0.081 | 0.767 | 0.259 | 0.044 | 0.894 |
| TileLang PTO | `tl_addmm_bce4b7b5_kernel` | 2.285 | 1.08x | 0.233 | 0.056 | 0.081 | 0.764 | 0.259 | 0.036 | 0.996 |
