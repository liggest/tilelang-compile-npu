# 算子组与流水线分析

[常规性能报告](report.md)

常规列来自主报告。诊断列和下方各组来自另一次带标记和流水线计数的采集。任务序列按 kernel 名称和核类型逐条核对，即使一致，两次耗时也会有差异。

总耗时按每次 forward 累加全部设备任务，包含未匹配任务。加速比 = 同一轮采集的 Eager 耗时 / 后端耗时，Δ = 后端 − Eager。流水线可并发，各单元耗时不能相加推算设备耗时。

每组列出原始算子、模块或源码位置。FX 节点名用于区分图中的调用实例，可能与源码变量名不同。

— 表示不适用或基准项，N/A 表示缺少数据。归属不全时仅列已匹配部分，不计算差值和加速比。

## residual/residual_4096x1024

**每次 forward 的设备任务与 Kernel 总耗时**

| 后端 | 常规任务数 | 常规耗时 (µs) | 常规加速比 | 诊断任务数 | 诊断耗时 (µs) | 诊断加速比 | 任务序列 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Eager | 6 | 48.164 | 1.00× | 6 | 50.289 | 1.00× | 一致 |
| Triton | 1 | 15.747 | 3.06× | 1 | 15.958 | 3.15× | 一致 |
| Ascend | 1 | 12.333 | 3.91× | 1 | 12.663 | 3.97× | 一致 |
| PTO | 1 | 13.215 | 3.64× | 1 | 14.048 | 3.58× | 一致 |

**诊断任务归属（全部采集轮次）**

| 后端 | 匹配任务数 | 匹配耗时占比 | 状态 |
| --- | ---: | ---: | --- |
| Eager | 60/60 | 100.0% | ok |
| Triton | 10/10 | 100.0% | ok |
| Ascend | 10/10 | 100.0% | ok |
| PTO | 10/10 | 100.0% | ok |

### Group 01 · add + add + mul + ReLU + mul + add

- add · FX 节点 `y` · `cases.py:7` · `y = x + residual`
- add · FX 节点 `y_1` · `cases.py:8` · `y = y + bias`
- mul · FX 节点 `y_2` · `cases.py:9` · `y = y * scale`
- ReLU · FX 节点 `y_3` · `cases.py:10` · `y = y.relu()`
- mul · FX 节点 `mul_1` · `cases.py:11` · `return y * 0.5 + residual`
- add · FX 节点 `add_2` · `cases.py:11` · `return y * 0.5 + residual`

**设备执行情况**

| 后端 | Kernel | 数量 | 耗时 (µs) | Δ (µs) | 加速比 |
| --- | --- | ---: | ---: | ---: | ---: |
| Eager | `aclnnAdd_AddAiCore_Add` × 3<br>`aclnnMul_MulAiCore_Mul`<br>`aclnnRelu_Relu_Relu`<br>`aclnnMuls_MulAiCore_Mul` | 6 | 50.289 | — | — |
| Triton | `triton_poi_fused_add_mul_relu_0` | 1 | 15.958 | -34.330 | 3.15× |
| Ascend | `tl_add_add_mul_relu_mul_add_5f13aaa2_kernel` | 1 | 12.663 | -37.626 | 3.97× |
| PTO | `tl_add_add_mul_relu_mul_add_3a32f3c0_kernel` | 1 | 14.048 | -36.240 | 3.58× |

**Vector 流水线耗时 (µs)**

| 后端 | VEC | Δ VEC | MTE2 | Δ MTE2 | MTE3 | Δ MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager | 13.053 | — | 36.168 | — | 21.892 | — |
| Triton | 5.966 | -7.087 | 14.225 | -21.943 | 4.844 | -17.048 |
| Ascend | 6.613 | -6.440 | 10.518 | -25.650 | 10.470 | -11.421 |
| PTO | 6.707 | -6.347 | 11.749 | -24.419 | 10.912 | -10.980 |
