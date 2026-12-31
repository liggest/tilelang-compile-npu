# 项目架构与编译流程

本项目将 TileLang 接入 TorchInductor，使 `torch.compile` 能在昇腾 NPU 上生成和执行 TileLang kernel，并负责相应的 kernel 调度与融合。源码详见 [src/tilelang_compile_npu/](../src/tilelang_compile_npu/)。

## 编译流程总览

```text
PyTorch 模型和输入
    │ torch.compile(backend="inductor")
    ▼
TorchDynamo 捕获计算图
    │ FX Graph
    ▼
AOTDispatcher 分解和分区
    │ 变换后的 FX Graph [1.]
    ▼
Inductor lowering
    │ Inductor IR [2.]
    ▼
TileLang 调度与融合 [3.]
    │ 融合分组、Kernel 和 Plan
    ▼
TileLang 代码生成
    │ Python TileLang 源码和 wrapper 调用
    ▼
TileLang 编译与加载
    │ 可调用的 kernel 执行对象
    ▼
昇腾 NPU 执行并返回结果
```

1. AOTDispatcher 对 FX Graph 进行分解和分区，得到供 Inductor 继续处理的变换后 FX Graph。分解后的节点多为 Core ATen 基础运算。

2. Inductor IR 是 lowering、调度和代码生成使用的整体内部表示，其中包括 `Pointwise`、`TemplateBuffer` 和回退节点等。[算子覆盖率报告](../scripts/op_coverage.md)中的 Loop IR 指 Inductor IR 中面向循环计算的部分，具体循环体在代码中由 `LoopBody` 表示。

3. 调度器将 Inductor IR 节点组成融合分组，并创建不同类型的 Kernel 和 Plan。`TileLang/Row/MatmulKernel` 分别负责逐元素、按行归约和矩阵乘，`Pointwise/Row/MatmulPlan` 保存对应的分块和布局计划。

### 本项目接入的位置

本项目提供 `install()` 函数，用于注册 TileLang 后端和编译选项。

PyTorch 负责图捕获和变换，本项目从 lowering 和调度阶段开始接入，随后完成代码生成、编译和 wrapper 调用。

暂不支持的运算可以继续走原生 NPU 路径。

## 关键代码入口

| 组件 | 入口 | 主要职责 |
| --- | --- | --- |
| 后端注册 | [`loader.py`](../src/tilelang_compile_npu/loader.py) 中的 `load_tilelang_backend` | 注册 lowering、调度器、wrapper codegen 和编译选项 |
| 运算 lowering | [`lowering/__init__.py`](../src/tilelang_compile_npu/lowering/__init__.py) 中的 `register_lowerings`，以及 [`lowering/`](../src/tilelang_compile_npu/lowering/) | 为支持的运算构造 Inductor IR，保留必要的回退路径 |
| 调度与融合 | [`scheduling.py`](../src/tilelang_compile_npu/scheduling.py) 中的 `TileLangScheduling` | 通过 `can_fuse_*` 判断融合，在 `codegen_node` 和 `codegen_template` 中派发代码生成 |
| Kernel | [`codegen/kernel.py`](../src/tilelang_compile_npu/codegen/kernel.py)、[`codegen/row.py`](../src/tilelang_compile_npu/codegen/row.py)、[`codegen/matmul.py`](../src/tilelang_compile_npu/codegen/matmul.py) | 实现 `TileLang/Row/MatmulKernel`，分别处理逐元素、按行归约和矩阵乘 |
| Plan | [`codegen/pointwise_plan.py`](../src/tilelang_compile_npu/codegen/pointwise_plan.py)、[`codegen/row.py`](../src/tilelang_compile_npu/codegen/row.py)、[`codegen/matmul_tiling.py`](../src/tilelang_compile_npu/codegen/matmul_tiling.py) | 实现 `Pointwise/Row/MatmulPlan`，规划分块、布局和硬件资源使用 |
| 运算代码生成 | [`codegen/ops.py`](../src/tilelang_compile_npu/codegen/ops.py) 中的 `TileLangOpsHandler` | 将 `LoopBody` 中的运算转换为 Python TileLang 表达式 |
| 编译与调用 | [`wrapper.py`](../src/tilelang_compile_npu/wrapper.py)、[`compiler.py`](../src/tilelang_compile_npu/compiler.py) | 生成 wrapper 调用，调用 `tilelang.compile` 并返回可执行的 kernel 对象 |
