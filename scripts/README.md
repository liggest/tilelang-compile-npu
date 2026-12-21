# 环境与辅助脚本

以下命令从仓库根目录执行，使用已配置的 CANN 9.2.0 环境。Python 依赖由 `pyproject.toml` 和 `uv.lock` 管理，默认安装 PyPI TileLang。

## 默认环境

```bash
uv sync --locked
source scripts/env.sh
python scripts/check_env.py
```

`uv sync` 创建标准的 `.venv`，自动安装运行依赖、pytest 和 Ruff。`env.sh` 激活该环境，优先使用虚拟环境里的 Python 包，同时保留 CANN 的搜索路径。

更新 TileLang 的锁定版本：

```bash
uv lock --upgrade-package tilelang
uv sync --locked
```

## 文件用途与用法

| 文件 | 用途 | 用法 |
| --- | --- | --- |
| [bootstrap.sh](bootstrap.sh) | 按锁文件准备环境并检查包来源 | `bash scripts/bootstrap.sh`，或指定 `both` |
| [env.sh](env.sh) | 激活项目环境，保留 CANN 配置 | `source scripts/env.sh`，或指定 `both` |
| [check_env.py](check_env.py) | 检查 Python、包来源和 Triton 编译器文件 | `python scripts/check_env.py` 或 `--profile both` |
| [check_kernels.py](check_kernels.py) | 在 NPU 上编译并运行手写 add kernel | 见[检查编译工具链](#检查编译工具链) |
| [capture_manifest.py](capture_manifest.py) | 保存 Python、依赖、工具链和环境信息 | `python scripts/capture_manifest.py --output tmp/environment.json` |
| [dump_graphs.py](dump_graphs.py) | 收集 Dynamo FX 图、Inductor IR 和 TileLang 源码 | 见下方的[导出编译产物](#导出编译产物) |
| [op_coverage.py](op_coverage.py) | 统计 Loop IR 接口和 Core ATen 离线代码生成覆盖率 | 见[项目级算子覆盖率](#项目级算子覆盖率)和[当前报告](op_coverage.md) |
| [with_triton_compiler.sh](with_triton_compiler.sh) | 为一条命令指定支持 C++20 的 Triton 编译器 | `bash scripts/with_triton_compiler.sh python examples/minimal_add.py` |
| [triton-cxx20](triton-cxx20) | 追加 `-std=c++20`，由上一个脚本调用 | 通常无需单独运行 |

`capture_manifest.py --devices` 还会查询 NPU 是否可用及设备数量；省略 `--output` 时将 JSON 打印到终端。

## 独立环境

`bootstrap.sh` 和 `env.sh` 提供两种环境：

| 参数 | 虚拟环境 | 用途 |
| --- | --- | --- |
| 无参数或 `default` | `.venv` | 默认环境，与直接运行 uv 一致 |
| `both` | `.venv-both` | 包含 Triton-Ascend 的对照环境 |

例如：

```bash
bash scripts/bootstrap.sh
source scripts/env.sh
```

uv 参数可追加在环境名后，例如 `bash scripts/bootstrap.sh default --offline`。离线安装需要已有包缓存。

## Triton 对照环境

用以下命令准备和激活独立的对照环境：

```bash
bash scripts/bootstrap.sh both
source scripts/env.sh both
```

脚本自动安装可选的 `triton` 依赖。Triton 和 Triton-Ascend 共用 Python 包目录，脚本会最后重装 Triton-Ascend，确保使用昇腾版编译器。

当前 Triton launcher 使用的 PyTorch 头文件需要 C++20。手动运行样例和测试时，可通过下面的启动脚本指定 C++20 编译器。

```bash
bash scripts/with_triton_compiler.sh python examples/minimal_add.py --target pto
bash scripts/with_triton_compiler.sh python -m pytest -q -m npu
```

默认编译器为 `/usr/bin/clang++`，可用 `TLCN_TRITON_CXX` 指定其它兼容的 C++20 编译器。该设置只作用于当前命令。

## 检查编译工具链

[check_kernels.py](check_kernels.py) 直接调用 TileLang 或 Triton 编译手写的向量加法，在 NPU 上执行并检查结果。它绕过 TorchInductor，适合单独排查工具链问题。要验证 `torch.compile` 到 TileLang 的完整流程，可运行 [minimal_add.py](../examples/minimal_add.py)。

```bash
python scripts/check_kernels.py --target ascend --output-dir tmp/kernels/ascend
python scripts/check_kernels.py --target pto --output-dir tmp/kernels/pto
```

在 [Triton 对照环境](#triton-对照环境)中还可运行以下命令。

```bash
bash scripts/with_triton_compiler.sh python scripts/check_kernels.py \
  --backend triton --output-dir tmp/kernels/triton
```

输出目录中的 `result.json` 记录检查结果和依赖版本。TileLang 模式还会保存前端源码 `frontend.py` 和设备源码 `device_source.txt`。

## 导出编译产物

用 `dump_graphs.py` 包住原来的模型命令。`--` 后面的命令仍在当前工作目录执行，模型沿用原来的 `torch.compile` 配置。脚本会打开 PyTorch 调试跟踪并关闭 Inductor 缓存，让中间产物重新生成。

```bash
python scripts/dump_graphs.py --output-dir tmp/inductor-graphs -- \
  python examples/reductions_and_linear.py --op rms-scaled-linear --target ascend
```

从脚本打印的 `tmp/inductor-graphs/index.md` 开始看。脚本自动收集 TileLang 源码，并把能唯一配对的 wrapper 放进对应的 `graph-NN/codegen/`。显式设置 `TLCN_DUMP_DIR` 或 `options["tilelang_dump_dir"]` 可以将源码单独导出到指定目录。空的 `TLCN_DUMP_DIR` 可以关闭脚本默认开启的源码导出。目标目录已有报告时，换一个 `--output-dir` 即可保留两次结果。

有 PyTorch 的原始调试产物时，用 `--from-dir` 离线整理。它可以指向包含 `torch_compile_debug/` 的父目录，也可以直接指向 `torch_compile_debug/`。脚本读取其中 `tlparse/` 的结构化日志、`run_*/torchinductor/` 的 IR，以及与 `torch_compile_debug/` 同级的已有 `codegen/`。这个入口无需启动模型，已经整理好的 `index.md` 可以直接打开阅读。

```bash
python scripts/dump_graphs.py --from-dir tmp/inductor-raw/torch_compile_debug \
  --output-dir tmp/readable-graphs
```

目录结构和各阶段的读法见 [编译调试说明](../examples/DEBUG.md)。

## 项目级算子覆盖率

用 `op_coverage.py` 离线统计 Loop IR 接口和 Core ATen 代码生成覆盖率。可直接查看[当前报告](op_coverage.md)，或在本地重新生成。

```bash
python scripts/op_coverage.py --output-dir tmp/coverage/current
```

默认使用 `ascend`，也可指定 `--target pto`。运行后打开 `tmp/coverage/current/report.md` 查看结果。复测时换一个输出目录，即可用 `diff` 对比两次的 `summary.json`、`loop.tsv` 和 `core.tsv`。
