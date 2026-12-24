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
python examples/horizontal_fusion.py --op row-stats --width 129 --target ascend
python examples/rowwise.py --op rmsnorm --target pto --dtype bfloat16
python examples/matmul.py --target ascend
python examples/matmul_fusion.py --op addmm --target pto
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

- 支持固定输入形状的 FP32、FP16、BF16 逐元素推理，包括算术、neg、sqrt、log、ReLU 和 SiLU 等组合表达式。输入须连续存储，且 `storage_offset() == 0`。
- 支持比较、where、isnan、isinf、布尔张量读写和逻辑运算。[SIMD 数学函数](src/tilelang_compile_npu/codegen/simd_math.py) 支持 `erf`、`tanh`、`expm1`、`log1p`，以及通过这些算子分解的 GELU、ELU。`erf` 和默认 GELU 的分段多项式使用显式 FP32 融合乘加（`ops.fma`）。[SIMD 调度器](src/tilelang_compile_npu/codegen/simd_program.py)按各阶段的最后一次使用选择 `vmadd`（写回乘数）或 `vmula`（写回加数）。复用仅限阶段内的向量寄存器。普通乘加和 GELU 的 `approximate="tanh"` 路径保持原有计算顺序。数学函数按浮点误差容差验证。
- 静态连续的 int32、int64 与浮点逐元素运算共享 SIMD 分块和融合规划。支持整数加减乘、取负、绝对值、比较、最值、位运算、标量和逐元素移位、部分广播和单轴仿射 `arange`。整数支持互转、与 FP32 互转以及用整数条件选择浮点结果。int64 使用两个寄存器保存高低字，转 FP32 时两个目标共用原生 `vcvt`。[PTO 补丁模块](src/tilelang_compile_npu/pto_patches.py)在编译期间修正 TileLang 0.1.16 生成的错误掩码，直接调用该版本的 `tilelang.compile` 编译导出的源码时仍可能遇到这个问题。通用混合类型归约仍有限制。
- 整数 `torch.div` 指定 `rounding_mode="trunc"` 时，int32 支持逐元素除数和非零常量除数。`floor` 只在除数为非零常量时走 SIMD。int64 的这两种整除仅支持正二次幂常量。其余这些整除场景保留原生 `aten.div`，普通 `/` 返回浮点结果。
- 常量填充、裁剪和部分 `slice_scatter`、`select_scatter` 按连续行搬运，使用 SIMD 掩码选择结果。单层掩码内可以包含逐元素生产者。静态连续、零偏移、非空的 FP32、FP16、BF16 张量可走该路径。
- `gather` 和部分最近邻缩放将离散读取放在同一 kernel 的 SIMT 阶段，结果经 UB 交给 SIMD 阶段，支持融合后续逐元素计算。`gather` 接受同秩的 int32、int64 索引，收窄前检查边界。逐元素生成的索引可以在 UB 交给 SIMT。[索引生成、末轴 gather、非负末轴填充和 GELU](examples/mixed_type.py) 可以合成一个 kernel。数据源仍需物化，裁剪时先检查原始 gather 的全部索引。嵌套掩码、间接写入、冲突写入和通用原子归约未支持。详见[固定样例覆盖率](scripts/op_coverage.md)。
- 支持 Python 数值常量、零维 Tensor 和末维一维 bias 广播；支持空输出和不足一个 tile 的尾块。
- 支持逐元素计算链融合和多输出。连续 reshape 前后按相同顺序读写的逐元素操作也可以融合。
- 支持连续输入上宽度 2 至 4096 的末轴 FP32 求和、最大值和最小值归约，可融合 RMSNorm、LayerNorm、softmax 和 log_softmax 的同行计算。宽度超过 4096 时，支持单个连续 FP32 输入的末轴求和、最大值、最小值和部分 softmax 计算。
- `var` 和 `var_mean` 支持沿最后一维计算方差，宽度为 2 至 4096。每行有 N 个元素时，先用 FP32 求行均值，再累加每个元素与均值之差的平方。`correction=0` 时除以 N（LayerNorm 使用），`correction=1` 时除以 N−1（PyTorch 默认值）。
- 共享输入的多个同形状逐元素分支或多个同行归约可以融合。部分共享同行数据的逐元素计算与末轴归约也可以一起执行。
- 在 `torch.compile` 的 `options` 中设置 `emulate_precision_casts=True` 可以保留低精度算子间的舍入。此时，连续的 FP16、BF16 LayerNorm 支持每组归一化 1 至 4096 个元素。
- 启用上述选项后，Ascend 950 上的末轴 FP32 `sum` 和 `mean` 在默认推理模式下按 eager 的顺序求和，支持静态连续、存储偏移为零且行宽为 2 至 4096 的输入。分组由形状、向量核数和 UB 容量决定。需要特殊求和顺序但无法确定分组时保留原生调用。
- EmbeddingBag 支持只读取主输出的无加权 `sum` 和 `mean`。FP32、FP16、BF16 表均用 FP32 累加，结果转回表的类型。要求一维索引和 offsets 同为 int32 或同为 int64，支持变长和空袋。相邻且相互独立的 FP32 `sum` 在规格兼容时可将 2 至 4 张表合为一次调用，表的行数可以不同。二维等长输入、`max`、指定 padding 行、逐样本加权和读取辅助输出等情形保留原生调用。
- 支持部分静态 FP16、BF16、FP32 `mm`，左矩阵连续，右矩阵连续或由连续权重转置。`mm` 支持非对齐 M、N、K。`addmm` 支持 M 和 K 尾块，非对齐 N 仅支持能在一个 Vector 块内补齐的情况。模板范围外的矩阵乘由 PyTorch/torch_npu 执行。
- 融合输入缩放等前处理时，完整块可直接搬运，尾块按两个 Vector 子核各自的有效行列处理。若 K 方向有至少两个完整块，最后一个不足整块的 K 步单独累加。部分 BF16 矩阵乘在 M、N 均可整分时使用两级 K 流水。有 K 尾块时，至少有 8 个完整 K 步才启用两级流水。
- `bmm` 支持非对齐 M、N、K 和右矩阵末两维转置。大批量的极小 FP32 矩阵可走 SIMT。要求批次连续、零偏移。
- `mm`、`addmm` 和 `bmm` 的 Cube 路径共用流水深度规划。对部分未融合的 BF16 `A @ W.T`，编译器会联合选择 K 分块、L1 搬运宽度和流水深度。计算 `A @ A.transpose(-2, -1)` 时，若两个输入分块完全重合，可复用同一份 L1 数据。
- FP16 和 BF16 矩阵乘可以融合输入缩放、输出 bias、逐行缩放、残差和 ReLU。符合模板条件的 `addmm` 也支持非默认的 `alpha` 和 `beta`。[矩阵乘融合示例](examples/README.md#cube-与-vector-融合)
- 开启 `emulate_precision_casts` 后，FP16、BF16 行偏置 `addmm`（`alpha=beta=1`）在没有融合时调用原生算子。融合前后处理时，TileLang 先用偏置初始化 FP32 累加器，以保留偏置与矩阵乘的累加顺序。
- 支持在静态推理中使用 [ACLGraph 回放](examples/README.md#aclgraph-和-custom-op)。
- 使用 TileLang 0.1.16 的 `pto` target 时，部分 `mm` 和 `bmm` 在以 FP32 累加并直接输出 FP16 时会编译失败。BF16 输出不受此限制。见 [TileLang #4132](https://github.com/tile-ai/tilelang/issues/4132)。
- 当前范围限于静态推理。任意广播、通用非连续布局、其它 dtype 和更通用的归约在编译时可能报告不支持。
- 真机测试使用单张 NPU 和 `execution_backend="tvm_ffi"`。后端注册和代码生成依赖 PyTorch 与 torch_npu 的内部接口，升级后需复测。

性能数据和测试命令见 [benchmarks/README.md](benchmarks/README.md)。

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
