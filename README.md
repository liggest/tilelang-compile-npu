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

## ACLGraph 回放

在上面的 `options` 中加入 `"npugraph_ex": True` 就能让 Inductor 在生成 TileLang kernel 后尝试捕获和回放。也可以用 `TLCN_NPUGRAPH_EX=1` 启用已有的 TileLang 示例。

```python
tlcn.install()
compiled = torch.compile(
    model,
    backend="inductor",
    dynamic=False,
    fullgraph=True,
    options={"npu_backend": "tilelang", "npugraph_ex": True},
)
```

- 这个布尔选项是 Inductor `triton.cudagraphs` 的别名。torch_npu 走 NPUGraphTree，TileLang 仍负责融合与生成 kernel。独立的 `backend="npugraph_ex"` 由 TorchAir 提供。两条路径都使用 ACLGraph。
- 在默认编译模式下，显式选项优先于 `TLCN_NPUGRAPH_EX`（只接受 `0` 或 `1`）。同时传入别名和原生选项时，二者必须一致。都未设置时沿用 Inductor 的默认行为，当前环境默认关闭。环境变量只影响 TileLang。
- 保留默认的 `graph_partition=True`。可捕获的 custom op 可与前后的 TileLang kernel 一起回放。带 `torch.Tag.cudagraph_unsafe` 的算子留在图外，两侧可分别回放。对于已有的外部算子，也可在 `options` 中用 `"custom_should_partition_ops": ["my_ops::foo"]` 指定分区边界。这与 Dynamo 的 `fullgraph=True` 兼容。设备运行时的捕获错误未必能自动回退，普通控制流子图仍不支持。
- 普通输入可更换地址。如果调用方能复用同一块存储，可先调用 `torch._dynamo.mark_static_address(x, guard=True)`，再原地更新输入，以省去图管理器的额外拷贝。固定地址改变或 Python 标量变化可能触发重编译。参数和 buffer 原地更新可被后续回放读到。
- **跨轮保留输出时，须在下一次调用前，在编译函数外执行 `saved = output.clone()`。** 图可能复用输出对象和存储。首次调用会编译、预热，后续还有录制开销，短图和多分区场景也可能变慢。

[可运行示例](examples/README.md#aclgraph-和-custom-op) 展示混合回放和分区。用 [`python -m benchmarks.run --aclgraph --suite dlrm`](benchmarks/README.md#aclgraph-对照) 对比 Host、端到端延迟和实际回放次数。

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
| [benchmarks/](benchmarks/README.md) | 样例模型、逐元素、残差融合、DLRM 和 Transformer 的常规四组对照、ACLGraph 五组对照与算子分析 |
| [scripts/](scripts/README.md) | 环境准备、依赖与工具链检查、编译产物导出和编译器适配 |

## 实现状态与限制

- 支持固定输入形状的 FP32、FP16、BF16 逐元素推理，包括算术、neg、sqrt、log、ReLU 和 SiLU 等组合表达式。输入须连续存储，且 `storage_offset() == 0`。
- 支持比较、where、isnan、isinf、布尔张量读写和逻辑运算。`&`、`|`、`^`、`~` 仅支持布尔操作数。
- 支持 Python 数值常量、零维 Tensor 和末维一维 bias 广播；支持空输出和不足一个 tile 的尾块。
- 支持逐元素计算链融合和多输出。连续 reshape 前后按相同顺序读写的逐元素操作也可以融合。
- 支持连续输入上宽度 2 至 4096 的末轴 FP32 求和、最大值和最小值归约，可融合 RMSNorm、LayerNorm、softmax 和 log_softmax 的同行计算。宽度超过 4096 时，支持单个连续 FP32 输入的末轴求和、最大值、最小值和部分 softmax 计算。
- `var` 和 `var_mean` 支持沿最后一维计算方差，宽度为 2 至 4096。每行有 N 个元素时，先用 FP32 求行均值，再累加每个元素与均值之差的平方。`correction=0` 时除以 N（LayerNorm 使用），`correction=1` 时除以 N−1（PyTorch 默认值）。
- 共享输入的多个同形状逐元素分支或多个同行归约可以融合。部分共享同行数据的逐元素计算与末轴归约也可以一起执行。
- 在 `torch.compile` 的 `options` 中设置 `emulate_precision_casts=True` 可以保留低精度算子间的舍入。此时，连续的 FP16、BF16 LayerNorm 支持每组归一化 1 至 4096 个元素。
- 启用上述选项后，Ascend 950 上的末轴 FP32 `sum` 和 `mean` 在默认推理模式下按 eager 的顺序求和，支持静态连续、存储偏移为零且行宽为 2 至 4096 的输入。分组由形状、向量核数和 UB 容量决定。需要特殊求和顺序但无法确定分组时保留原生调用。
- EmbeddingBag 支持只读取主输出的无加权 `sum` 和 `mean`。FP32、FP16、BF16 表均用 FP32 累加，结果转回表的类型。要求一维索引和 offsets 同为 int32 或同为 int64，支持变长和空袋。二维等长输入、`max`、指定 padding 行、逐样本加权和读取辅助输出等情形保留原生调用。
- 支持部分静态 FP16、BF16、FP32 `mm`，左矩阵连续，右矩阵连续或由连续权重转置。`mm` 和 `addmm` 均支持非对齐 K。输入缩放等序幕融合仍要求 K 为 32 的倍数，其他 K 可分开计算。模板范围外的矩阵乘由 PyTorch/torch_npu 执行。
- `bmm` 支持非对齐 K 和右矩阵末两维转置。常规矩阵使用 Cube，大批量的极小 FP32 矩阵可走 SIMT。要求批次连续、零偏移，M 和 N 满足模板分块条件。
- FP16 和 BF16 矩阵乘可以融合输入缩放、输出 bias、逐行缩放、残差和 ReLU。符合模板条件的 `addmm` 也支持非默认的 `alpha` 和 `beta`。[矩阵乘融合示例](examples/README.md#cube-与-vector-融合)
- 使用 TileLang 0.1.16 的 `pto` target 时，部分 `mm` 和 `bmm` 在以 FP32 累加并直接输出 FP16 时会编译失败。BF16 输出不受此限制。见 [TileLang #4132](https://github.com/tile-ai/tilelang/issues/4132)。
- 当前范围限于静态推理。任意广播、通用非连续布局、其它 dtype 和更通用的归约在编译时可能报告不支持。
- 仅验证了静态推理的 ACLGraph 回放。在 Ascend 950PR 上，图模式下无 dropout 的原生 `npu_fusion_attention` 使用 `sync=True`，避免捕获结束时子流未汇合。跨设备输入和其它 TileLang 调用方式尚未验证。接入使用了 PyTorch/torch_npu 的内部接口，升级这些依赖后需要重新验证。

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
