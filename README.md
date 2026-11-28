# tilelang-compile-npu

将 TileLang 接入 PyTorch 的 TorchInductor，让 `torch.compile` 能在昇腾 NPU 上生成并运行 TileLang kernel。目前是一个静态推理原型，支持逐元素计算及其融合，可选择 TileLang 的 `ascend` 或 `pto` target。

## 安装

当前验证环境为 Linux x86_64、Python 3.12、Ascend 950PR 和 CANN 9.2.0。PTOAS 的固定 wheel 要求 glibc 2.34 或更新版本。

在已激活的 Python 3.12 虚拟环境中，先安装 PyTorch 和 torch_npu：

```bash
python -m pip install torch==2.14.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install torch-npu==2.14.0 --extra-index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/
```

然后在同一环境中安装本地构建的 TileLang，需要支持 `ascend` 和 `pto` target。

安装本项目：

```bash
git clone https://github.com/liggest/tilelang-compile-npu.git
cd tilelang-compile-npu
python -m pip install -e .
```

PTOAS 依赖固定为 PyPI 的 `ptoas==0.76`。

Triton-Ascend 是可选依赖，只有运行对照测试时才需要。安装和编译器适配方法见 [scripts/README.md](scripts/README.md)。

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

TileLang 的编译参数统一放在 `tilelang_options` 中，例如 `target`、`execution_backend`、`pass_configs` 和 `compile_flags`。默认使用 `target="ascend"`、`execution_backend="tvm_ffi"`；目前只验证了 `tvm_ffi` 调用方式。

首次调用包含编译，后续调用复用编译结果。默认由 PyTorch 自动加载 torch_npu；若关闭了设备后端自动加载，请显式 `import torch_npu`。

## 运行样例与测试

以下命令均从仓库根目录执行：

```bash
python examples/minimal_add.py --target ascend
python examples/pointwise.py --target pto --width 65
```

更多样例及参数见 [examples/README.md](examples/README.md)。含 Triton 的环境还需注意 [C++20 启动方式](scripts/README.md#triton-对照环境)。

安装测试与开发工具（需要 uv）：

```bash
uv pip install --group dev
```

```bash
# 不执行 NPU 计算的测试
python -m pytest -q -m 'not npu'

# NPU 测试
TLCN_RUN_NPU=1 python -m pytest -q -m npu
```

设备测试覆盖数值结果、生成代码、尾块、融合、多输出、缓存和流之间的数据交接。性能结果及测量命令见 [benchmarks/README.md](benchmarks/README.md)。

## 项目地图

| 目录 | 用途 |
| --- | --- |
| [src/tilelang_compile_npu/](src/tilelang_compile_npu/) | 后端注册、Inductor 调度、TileLang 代码生成和调用代码生成 |
| [examples/](examples/README.md) | 最小 add、组合计算和独立 kernel 检查 |
| [tests/](tests/) | 代码生成、后端集成和 NPU 测试 |
| [benchmarks/](benchmarks/README.md) | 与 Triton 的性能比较、分层计时和 profiler 诊断 |
| [scripts/](scripts/README.md) | 环境准备、依赖检查和编译器适配 |

## 实现状态与限制

- 支持固定输入形状的 FP32 推理，包括 add、sub、mul、ReLU 及组合表达式；输入须连续存储，且 `storage_offset() == 0`。
- 支持 Python 数值常量、零维 Tensor 和末维一维 bias 广播；支持空输出和不足一个 tile 的尾块。
- 支持同形状逐元素计算链的融合、多输出，并可消除不再需要的中间 buffer。
- `aten.mm.default` 交给 PyTorch/torch_npu 的现有算子执行，可与逐元素计算组成混合图；本项目尚不生成 TileLang 矩阵乘 kernel。
- 训练、动态形状、其它 dtype、非连续布局、任意广播、sum 等归约计算尚不支持。未支持的计算通常在编译时报告错误，不会自动改为直接执行原函数。
- NPU 图捕获（NPUGraph）、跨设备输入和其它 TileLang 调用方式尚未验证。接入使用了 PyTorch/torch_npu 的内部接口，升级这些依赖后需要重新验证。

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
