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

[当前覆盖率报告](op_coverage.md) 由 [op_coverage.py](op_coverage.py) 生成。每次使用单独的输出目录，已有目录中的同名报告会被覆盖。

```bash
python scripts/op_coverage.py --target ascend --output-dir tmp/coverage/baseline
# 更新后端后，用相同的环境、target 和样例复测
python scripts/op_coverage.py --target ascend --output-dir tmp/coverage/current
diff -u tmp/coverage/{baseline,current}/summary.json
diff -u tmp/coverage/{baseline,current}/core.tsv
diff -u tmp/coverage/{baseline,current}/loop.tsv
```

也可用 `--target pto`。脚本用 FakeTensor 和模拟的 NPU 属性，经过 make_fx 分解、随机算子改写、post-grad、GraphLowering 和 wrapper 源码生成。设备编译和数值正确性由实机测试验证。

- `report.md` 汇总覆盖率、接口实现、各状态下的重载和失败原因。更新仓库快照时，检查结果后执行 `cp tmp/coverage/current/report.md scripts/op_coverage.md`。
- `summary.json` 记录 PyTorch 版本、target、padding 配置、归约类型和计数。比较时先核对这些设置和两个分母。
- `loop.tsv` 按当前 PyTorch 的 `OP_NAMES` 枚举接口。分子是 TileLangOpsHandler 或 RowPhase 显式定义的方法数，同名只计一次。归约种类共用 reduction 接口。
- `core.tsv` 按 `torch.Tag.core` 枚举 ATen 重载，每项使用一组固定参数。sample 中的 meta 张量在跟踪时作为独立的 NPU FakeTensor 输入。分子只计 `tilelang`，分母包含所有枚举到的重载。该比例衡量固定样例上的源码生成能力，取决于形状、类型和参数，例如 pow 的标量指数为 2。

| core.tsv 状态 | 含义 |
| --- | --- |
| tilelang | wrapper 调用 TileLang kernel，未检测到外部算子调用 |
| external / mixed | 调用 torch.ops、aten 或 extern_kernels，mixed 还调用了 TileLang |
| wrapper_only | 未检测到上述两类调用，常见于视图、分配和静态形状查询 |
| not_implemented | 本样例触发 NotImplementedError |
| error | 跟踪、lowering 或代码生成发生其他异常，原因见 detail |
| unprobed | 缺少样例参数 |
