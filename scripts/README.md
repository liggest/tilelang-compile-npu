# 环境与辅助脚本

以下命令从仓库根目录执行。主要安装方式见[项目 README](../README.md#安装)，使用 CANN 9.2.0 和本地构建安装的 TileLang。

## 文件用途与用法

| 文件 | 用途 | 用法 |
| --- | --- | --- |
| [bootstrap.sh](bootstrap.sh) | 用 uv 创建或同步项目虚拟环境，并检查依赖 | `bash scripts/bootstrap.sh tilelang` 或 `bash scripts/bootstrap.sh both` |
| [env.sh](env.sh) | 激活对应的项目虚拟环境 | `source scripts/env.sh tilelang` 或 `source scripts/env.sh both` |
| [check_env.py](check_env.py) | 检查 Python 版本、虚拟环境隔离、包来源及 Triton 文件是否被覆盖，不执行 NPU 计算 | `python scripts/check_env.py --profile tilelang` 或 `--profile both` |
| [capture_manifest.py](capture_manifest.py) | 保存 Python、依赖、工具链和环境变量信息，便于对照实验环境 | `python scripts/capture_manifest.py --output tmp/environment.json` |
| [with_triton_compiler.sh](with_triton_compiler.sh) | 为一条命令临时指定支持 C++20 的 Triton 编译器 | `bash scripts/with_triton_compiler.sh python examples/minimal_add.py` |
| [triton-cxx20](triton-cxx20) | 在编译参数末尾追加 `-std=c++20`，由上一个脚本调用 | 通常无需单独运行 |

`capture_manifest.py` 加上 `--devices` 会查询 NPU 是否可用及设备数量；不指定 `--output` 时将 JSON 打印到终端。

## 使用 uv 环境脚本

这组脚本提供两个互相独立的虚拟环境：

| 参数 | 虚拟环境 | 包含 Triton-Ascend |
| --- | --- | --- |
| `tilelang` | `.venv-tilelang` | 否 |
| `both` | `.venv-both` | 是，用于后端对照 |

`bootstrap.sh` 根据 `pyproject.toml` 和 `uv.lock` 安装，复用已有的 TileLang C++ 构建，不负责首次构建 TileLang。使用前，请把 `tool.uv.sources.tilelang` 配置为自己的本地源码位置；配置变更后运行 `uv lock` 更新锁文件。

```bash
bash scripts/bootstrap.sh tilelang
source scripts/env.sh tilelang
python scripts/check_env.py --profile tilelang
```

`both` 环境将上述参数替换为 `both`。额外的 uv 参数可追加在 profile 后，例如 `bash scripts/bootstrap.sh both --offline`，但离线运行需要完整的包缓存。

`env.sh` 用 `source` 加载，沿用当前 shell 的 CANN 环境。使用 pip 安装时，也可以继续使用自己的虚拟环境。

## Triton 对照环境

可以用 `bootstrap.sh both` 准备，也可以在已有环境中安装可选依赖：

```bash
python -m pip install -e '.[triton]' \
  --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi
python -m pip install --force-reinstall --no-deps triton-ascend==3.6.0.post2 \
  --index-url https://mirrors.huaweicloud.com/ascend/repos/pypi
python scripts/check_env.py --profile both
```

Triton 和 Triton-Ascend 会安装到相同的 Python 包目录，最后重装 Triton-Ascend 是为了保留昇腾版编译器。`bootstrap.sh both` 已包含这一步。

当前 Triton launcher 使用的 PyTorch 头文件需要 C++20。使用以下方式运行样例、测试或 benchmark：

```bash
bash scripts/with_triton_compiler.sh python examples/minimal_add.py --target pto
TLCN_RUN_NPU=1 bash scripts/with_triton_compiler.sh \
  python -m pytest -q -m npu
```

适配只作用于该子进程，不改 TileLang 的设备编译器。默认使用 `/usr/bin/clang++`，如需更换，可通过 `TLCN_TRITON_CXX` 指定兼容的 C++20 编译器。
