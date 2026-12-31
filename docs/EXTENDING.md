# 扩展编译能力

遇到项目尚不支持的运算时，可以在不同层级增加支持。

选择入口时，先区分问题发生在运算表示、kernel 调度，还是图外的自定义实现。具体接口以当前 PyTorch、torch_npu 和 TileLang 版本为准。

## 扩展层级

扩展前可先阅读[项目架构与编译流程](ARCHITECTURE.md)，了解 lowering、调度、代码生成和编译调用之间的关系。

| 目标 | 主要入口 | 需要增加的内容 |
| --- | --- | --- |
| 已有 Core ATen 或 Loop IR 运算没有生成 TileLang 代码 | [`codegen/ops.py`](../src/tilelang_compile_npu/codegen/ops.py)、相关 [`lowering/`](../src/tilelang_compile_npu/lowering/) 和 [`op_coverage.py`](../scripts/op_coverage.py) | 增加表达式、dtype、广播、mask、stride、尾块或归约处理。 |
| 运算有特殊语义、多个输出或独立的支持条件 | [`lowering/`](../src/tilelang_compile_npu/lowering/)、相关 [`codegen/`](../src/tilelang_compile_npu/codegen/) | 增加 lowering、参数校验和 TileLang kernel 生成逻辑。 |
| 单独执行正常，融合后失败或性能退化 | [`scheduling.py`](../src/tilelang_compile_npu/scheduling.py) | 调整 `can_fuse_*`、分块计划、输入复用和资源约束。 |
| 运算需要矩阵乘模板或前后处理融合 | `TileLangScheduling.codegen_template`、相关 [`codegen/`](../src/tilelang_compile_npu/codegen/) | 增加模板派发、输入输出布局、prologue、epilogue 或 wrapper 参数。 |

## 接入 `torch.library.custom_op` 的几种路径

自定义操作可以分解为受支持的基础运算，直接接入本项目的 TileLang lowering，或保留自己的原生实现。

| 目标 | 实现方式 | 结果 |
| --- | --- | --- |
| 复用已有 TileLang 能力 | 在 decomposition 或 FX/AOT pass 中将 custom op 改写为受支持的 Core ATen 运算 | 后续沿用现有 lowering、调度和 codegen。 |
| 为 custom op 生成 TileLang kernel | 为该 op overload 注册 lowering，使其返回循环级 IR 或模板表示 | 该操作可以和相邻运算一起调度或融合。`LoopBody` 路径由 `codegen_node` 处理，模板路径由 `codegen_template` 处理。 |
| 保留独立的原生实现 | 提供 fake 实现和 NPU 设备实现，必要时配置图分区 | 该操作继续由原生 NPU 路径执行，可[参与图捕获或回放](../examples/aclgraph.py)。 |

## 重要扩展入口

### Loop IR 和 Core ATen

TorchInductor 的循环级 IR 中，具体循环体由 `LoopBody` 表示。

`TileLangOpsHandler` 负责把 `LoopBody` 中的运算转换为 TileLang 表达式，具体实现位于 [`codegen/ops.py`](../src/tilelang_compile_npu/codegen/ops.py)。新增运算时，需要同时考虑输入输出 dtype、广播、mask、stride 和非对齐形状。

可以用 [`op_coverage.py`](../scripts/op_coverage.py) 查看项目对 Loop IR 和 Core ATen 的覆盖情况。

### 专用 lowering

[`register_lowerings`](../src/tilelang_compile_npu/lowering/__init__.py) 汇总各类 lowering 的注册函数，具体实现位于 [`lowering/`](../src/tilelang_compile_npu/lowering/)。专用 lowering 负责判断支持条件、构造 Inductor 表示，并把必要的参数传给 codegen。

以 EmbeddingBag（`torch.ops.aten._embedding_bag.default`）为例，可参考 [`lowering/embedding_bag.py`](../src/tilelang_compile_npu/lowering/embedding_bag.py)、[`codegen/embedding_bag.py`](../src/tilelang_compile_npu/codegen/embedding_bag.py) 和 [`examples/embedding_bag.py`](../examples/embedding_bag.py)。

### 调度和模板

[`TileLangScheduling`](../src/tilelang_compile_npu/scheduling.py) 负责选择 kernel 类型、判断纵向和水平融合是否可行，并在 `codegen_node` 和 `codegen_template` 中派发代码生成。

Kernel 和 Plan 的实现位于 [`codegen/kernel.py`](../src/tilelang_compile_npu/codegen/kernel.py)、[`codegen/row.py`](../src/tilelang_compile_npu/codegen/row.py)、[`codegen/matmul.py`](../src/tilelang_compile_npu/codegen/matmul.py) 和 [`codegen/pointwise_plan.py`](../src/tilelang_compile_npu/codegen/pointwise_plan.py) 等。

## 验证建议

验证范围可以按改动类型选择。

| 改动 | 建议验证 |
| --- | --- |
| lowering 或 codegen | 离线代码生成、数值结果、不同 dtype、广播和非对齐形状 |
| 调度或融合 | 单独执行、纵向融合、水平融合、fallback 和资源边界 |
| `custom_op` | fake 图捕获、设备实现、图分区，以及需要时的回放行为 |

相关测试位于 [`tests/`](../tests/)，最小可运行样例位于 [`examples/`](../examples/)，性能样例位于 [`benchmarks/`](../benchmarks/)。

调试 FX 图、Inductor IR 和生成源码时，可以参考[调试样例](DEBUG.md)。
