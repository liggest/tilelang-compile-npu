# tilelang-compile-npu

将 TileLang 接入 PyTorch 的 TorchInductor，让 `torch.compile` 能在昇腾 NPU 上生成并运行 TileLang kernel。这个静态推理原型支持逐元素融合、按行归约和部分矩阵乘，可选择 TileLang 的 `ascend` 或 `pto` target。

## 安装

当前验证环境为 Linux x86_64、Python 3.12、Ascend 950PR 和 CANN 9.2.0。系统需准备好驱动和 CANN；Python 依赖由 uv 安装。PTOAS wheel 要求 glibc 2.34 或更新版本。

在已加载 CANN 环境的 shell 中运行：

```bash
git clone https://github.com/liggest/tilelang-compile-npu.git
cd tilelang-compile-npu
uv sync --locked
source scripts/env.sh
```

默认环境为 `.venv`，包含项目、运行依赖和开发工具。TileLang、PTOAS 使用 PyPI wheel，PyTorch 和 torch_npu 的下载索引已在 `pyproject.toml` 中配置。

依赖声明为 `tilelang>=0.1.16`，当前锁文件记录已验证的 `0.1.16`；PTOAS 固定为 `0.76`。

Triton-Ascend 是可选的对照后端，安装方式见 [scripts/README.md](scripts/README.md#triton-对照环境)。

## 使用示例

下面将 add、mul、ReLU 编译为一个融合 kernel：

```python
import torch

import tilelang_compile_npu as tlcn


def add_mul_relu(a, b):
    return torch.relu((a + b) * 0.5)


tlcn.install()
compiled = torch.compile(
    add_mul_relu,
    backend="inductor",
    options={
        "npu_backend": "tilelang",
        "tilelang_options": {"target": "ascend"},
    },
    dynamic=False,
    fullgraph=True,
)

with torch.inference_mode():
    a = torch.randn(1024, device="npu", dtype=torch.float32)
    b = torch.randn_like(a)
    output = compiled(a, b)
    torch.testing.assert_close(
        output.cpu(), add_mul_relu(a, b).cpu(), rtol=1e-5, atol=1e-6
    )
```

`install()` 显式注册后端，导入本包不会自动注册。选择 PTO 时，将 `target` 改为 `"pto"`；两个 target 共享生成的 TileLang 前端代码。

TileLang 的编译参数统一放在 `tilelang_options` 中，例如 `target`、`execution_backend`、`pass_configs` 和 `compile_flags`。默认使用 `target="ascend"`、`execution_backend="tvm_ffi"`。

首次调用包含编译，后续调用复用编译结果。

## 运行样例与测试

以下命令均从仓库根目录执行：

```bash
python examples/minimal_add.py --target ascend
python examples/pointwise.py --target pto --width 65
python examples/rowwise.py --op rmsnorm --target pto --dtype bfloat16
python examples/matmul.py --target ascend
python examples/matmul_fusion.py --op addmm --target pto
python examples/horizontal_fusion.py --op row-stats --width 129 --target ascend
```

更多样例及参数见 [examples/README.md](examples/README.md)。含 Triton 的环境还需注意 [C++20 启动方式](scripts/README.md#triton-对照环境)。

查看编译图、调度 IR 和生成的源码见 [examples/DEBUG.md](examples/DEBUG.md)。

`uv sync` 已安装测试和开发工具，可直接运行：

```bash
# 不执行 NPU 计算的测试
python -m pytest -q -m 'not npu'

# 只选择 NPU 测试
python -m pytest -q -m npu
```

找不到可用的昇腾 NPU 时，带 `npu` 标记的测试会自动跳过。直接运行 `pytest` 会执行当前环境可运行的全部测试。

设备测试覆盖数值结果、生成代码、尾块、融合、多输出、缓存和流之间的数据交接。性能结果及测量命令见 [benchmarks/README.md](benchmarks/README.md)。

## 项目地图

| 目录 | 用途 |
| --- | --- |
| [src/tilelang_compile_npu/](src/tilelang_compile_npu/) | 后端注册、Inductor 调度、TileLang 代码生成和调用代码生成 |
| [examples/](examples/README.md) | 逐元素与按行计算、水平融合、转置、EmbeddingBag、矩阵乘和线性层 |
| [tests/](tests/) | 代码生成、后端集成和 NPU 测试 |
| [benchmarks/](benchmarks/README.md) | 样例模型、逐元素、残差融合、分类器、DLRM 和 Transformer 的多后端性能对照与算子分析 |
| [scripts/](scripts/README.md) | 环境准备、依赖与工具链检查、编译产物导出和编译器适配 |

## 实现状态与限制

### 主要特性

- **编译后端与运行时**\
  通过 TorchInductor 接入 `torch.compile`，为昇腾 NPU 生成并执行 TileLang kernel。可选择 `ascend` 或 `pto` 编译目标，在同一张图中混用 TileLang 和原生 NPU 算子，也可启用 [ACLGraph 图捕获与回放](examples/README.md#aclgraph-和-custom-op)。

- **算子调度与融合**\
  支持连续算子的纵向融合、[共享输入分支的水平融合](examples/README.md#水平融合)、跨连续 `reshape` 的逐元素融合，以及逐元素计算与归约的融合。还支持 Cube-Vector 融合和 SIMD-SIMT 混合融合。调度器根据片上存储容量规划分块，并根据寄存器压力控制循环展开。

- **逐元素计算（Vector）**\
  支持浮点、整数、布尔及部分混合类型计算，涵盖算术、数学函数、激活函数、比较与条件选择、位运算和类型转换等。支持自动分块和广播数据复用。FP16 / BF16 算子融合时，可保留各算子的舍入行为。

- **归约与归一化（Reduction）**\
  支持求和、求最值及其索引、计算方差等归约操作，以及 Softmax、RMSNorm、LayerNorm 和 GroupNorm。可批量处理多行数据，将同一行的多步计算融合，也可对超宽的行分段归约。

- **矩阵乘（Cube）**\
  支持 `mm`、`addmm` 和 `bmm`，可处理部分非对齐形状和转置权重。矩阵乘可与输入缩放、加偏置、残差相加或激活函数等[前后处理融合](examples/README.md#cube-与-vector-融合)。编译器根据矩阵形状和硬件资源优化分块方式、流水深度和数据复用。

- **索引与稀疏计算**\
  支持转置、拼接、填充、`gather` 等数据访问与重排操作，以及 EmbeddingBag 等稀疏计算。可将[索引生成、间接读取与后续逐元素计算](examples/README.md#整数掩码与间接读取)融合到同一个 kernel 中，也可合并多张表的 EmbeddingBag 求和计算。

- **模型与应用示例**\
  [编译示例](examples/README.md)从单算子扩展到线性层等模型子图。[模型基准](benchmarks/README.md#测例和套件)覆盖残差计算、三层 MLP 分类器、DLRM 推荐模型、CLIP 视觉编码器层和 Qwen3 解码器层。

- **调试与性能分析**\
  可[导出编译图、调度 IR 和生成的 kernel 源码](scripts/README.md#导出编译产物)，查看[固定样例的算子覆盖率](scripts/op_coverage.md)。[性能基准](benchmarks/README.md)对比 Eager、Triton-Ascend、TileLang-Ascend 和 TileLang-PTO，并提供算子耗时和硬件流水线分析。

### 使用限制

当前原型面向单卡、固定输入形状的推理，主要在 Ascend 950PR 上验证，暂未覆盖训练和动态形状场景。算子支持和融合范围受数据类型、形状及内存布局限制，部分计算会调用原生算子，其他未支持的场景可能编译失败。

## 参与开发

开发依赖声明在 `pyproject.toml` 的 `dev` 组中，包含 pytest 和 Ruff。格式化和自动修复：

```bash
ruff check --fix src tests examples benchmarks scripts
ruff format src tests examples benchmarks scripts
```

提交前只检查、不修改文件：

```bash
ruff check src tests examples benchmarks scripts
ruff format --check src tests examples benchmarks scripts
python -m pytest -q -m 'not npu'
```

涉及生成代码或设备行为的修改，还应运行相关 NPU 测试。虚拟环境、`tmp/` 和本地开发记录不纳入版本管理；提交信息使用约定式提交，例如 `fix(codegen): handle pointwise tails`。
