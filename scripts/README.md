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
| [capture_manifest.py](capture_manifest.py) | 保存 Python、依赖、工具链和环境信息 | `python scripts/capture_manifest.py --output tmp/environment.json` |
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

当前 Triton launcher 使用的 PyTorch 头文件需要 C++20。运行样例、测试或 benchmark 时使用：

```bash
bash scripts/with_triton_compiler.sh python examples/minimal_add.py --target pto
TLCN_RUN_NPU=1 bash scripts/with_triton_compiler.sh \
  python -m pytest -q -m npu
```

默认编译器为 `/usr/bin/clang++`，可用 `TLCN_TRITON_CXX` 指定其它兼容的 C++20 编译器。该设置只作用于当前命令。
