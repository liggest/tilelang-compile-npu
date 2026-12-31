# 调试样例

这份说明以仓库中的样例为例，介绍如何查看编译器做了什么、哪些运算被合并，以及生成的 TileLang kernel 源码。

## 用 `dump_graphs.py` 输出编译图和生成源码

按[安装说明](../README.md#安装)准备环境后，在仓库根目录运行样例。

```bash
python scripts/dump_graphs.py --output-dir debug/matmul-bias-relu -- \
  python examples/matmul_fusion.py --op bias-relu --target ascend
```

把 `--` 后面的命令换成要调试的[样例命令](../examples/README.md)，保留能复现问题的参数。也可通过 `--output-dir` 指定其他路径，不需要预先创建，脚本会自动创建它。

样例命令执行结束后，脚本会打印输出的 `index.md` 路径。

同一个输出目录可以重复使用。再次运行时，脚本会刷新之前生成的 `index.md`、`graph-*`、`scheduler-*` 和 `codegen/`，目录中的其他文件会保留。

### 输出目录的结构

一个典型输出的结构如下。部分文件只在对应的编译阶段生成，`scheduler-*` 可能出现多组。

```text
debug/matmul-bias-relu/
├── index.md
└── graph-01/
    ├── operators.md
    ├── dynamo.py
    ├── aot_inference.py
    ├── inductor_before_post_grad.py
    ├── inductor_post_grad.py
    ├── scheduler-01/
    │   ├── ir_pre_fusion.txt
    │   └── ir_post_fusion.txt
    └── codegen/
        ├── wrapper.py
        ├── tl_<...>_kernel.py
        └── tl_<...>_kernel_device.<asc|ptodsl.py>
```

`index.md` 中列出了输出中找到的每次编译记录和文件链接。`graph-01`、`graph-02` 按脚本发现编译记录的顺序编号。一个样例可能因为 graph break、重新编译或多次调用 `torch.compile` 产生多条记录。

| 文件 | 用途 |
| --- | --- |
| `operators.md` | 用简短列表对照 Dynamo 捕获的运算和 Inductor 改写后的运算。 |
| `dynamo.py` | 查看样例代码对应的 FX 图。运算附近的 `# File:` 注释包含源文件和行号。 |
| `aot_*.py`、`inductor_*.py` | 查看 AOTDispatcher 和 Inductor 各阶段的图。 |
| `scheduler-*/ir_*.txt` | 查看调度和融合前后的 Inductor IR。 |
| `codegen/wrapper.py` | 查看实际发起的 TileLang kernel 调用，以及每次调用包含哪些运算。 |
| `codegen/tl_...` | 查看生成的 TileLang 前端代码和设备端代码。 |

没有 `codegen/` 时，说明这条编译记录没有导出 TileLang kernel。没有 `scheduler-*` 时，说明没有收集到对应的调度 IR。

### 从运算找到 kernel 源码

先在目标 `graph-*/operators.md` 中确认运算，再查看同一目录下的文件。

1. 在 `dynamo.py` 搜索运算名，向上找 `# File:` 注释，确认它在样例中的位置。
2. 在 `codegen/wrapper.py` 搜索 `TileLang compute`。例如 `bias-relu` 样例会看到 `mm, add, relu`，表示这几步由同一个 kernel 完成。
3. 复制注释下一行的 `tl_..._kernel` 函数名，在同一个 `codegen/` 目录查找同名文件。

以 `.py` 结尾的是生成的 TileLang 代码。设备端代码的后缀取决于 `--target`，`ascend` 使用 `_device.asc`，`pto` 使用 `_device.ptodsl.py`。

## 用 `benchmarks.run --op-table` 查看算子融合和流水性能

如果想比较 Eager（单算子）、TileLang 等多后端如何划分融合组，以及每组算子融合前后的耗时和流水性能表现，可以对 [benchmarks/examples](../benchmarks/examples) 中对应的 `matmul-bias-relu` 样例运行：

```bash
python -m benchmarks.run \
  --suite examples --case matmul-bias-relu \
  --op-table --output-dir debug/matmul-bias-relu-op-table
```

`--op-table` 会在输出目录生成 `op_table.md`。运行环境和其他参数见[运行性能测例](../benchmarks/README.md#运行基准)。

- `op_table.md` 先给出整体 kernel 数量、kernel 总耗时和相对 Eager 的加速比，再列出模型被分成的各个融合组。
- 对于一个融合组，可以看到 Eager 行中未融合的 NPU 原生算子，以及 TorchInductor 的 Triton-Ascend、TileLang Ascend 和 TileLang PTO 后端各自的融合情况。TileLang 生成的融合 kernel 以 `tl_..._kernel` 表示。
- 融合组内还能比较未融合的 NPU 算子与融合后算子的 kernel 耗时、加速比，还能查看流水粒度的耗时变化，便于判断性能差异主要来自哪一类流水。

仓库中已有的 [DLRM 模型算子分析表格](../benchmarks/dlrm/op_table.md)可以作为实际参考。

## 用 `TLCN_DUMP_DIR` 只导出 TileLang 源码

`TLCN_DUMP_DIR` 适合想直接查看 wrapper 和 kernel 源码的情况。它不生成 `index.md`，也不需要使用固定的目录名，可以选择一个便于记忆的路径。

```bash
dump_dir=debug/matmul-bias-relu-sources
TLCN_DUMP_DIR="$dump_dir" \
  python examples/matmul_fusion.py --op bias-relu --target ascend
```

输出目录通常包含一个带随机后缀的 `graph-*` 子目录，用来避免多个进程互相覆盖。

也可以在某次 `torch.compile` 的 `options` 中指定目录。这个选项优先于 `TLCN_DUMP_DIR`，传空字符串可以关闭当前编译的导出。

```python
compiled = torch.compile(
    model,
    backend="inductor",
    options={
        "npu_backend": "tilelang",
        "tilelang_options": {"target": "ascend"},
        "tilelang_dump_dir": "debug/matmul-bias-relu-sources",
    },
)
```

## 用 `TORCH_COMPILE_DEBUG=1` 调试

这个后端经过 TorchInductor 编译，因此也支持 PyTorch 的 `TORCH_COMPILE_DEBUG=1`。直接运行样例时，可以把原始调试文件保存到容易找到的目录。

```bash
raw_dir=debug/matmul-bias-relu-raw
TORCH_COMPILE_DEBUG=1 \
TORCH_COMPILE_DEBUG_DIR="$raw_dir" \
TORCH_TRACE="$raw_dir/torch_compile_debug/tlparse" \
TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 \
  python examples/matmul_fusion.py --op bias-relu --target ascend
```

PyTorch 会在 `$raw_dir/torch_compile_debug/` 下保存原始图、IR 和 `output_code.py`。`TORCH_TRACE` 让 `dump_graphs.py` 能读取结构化编译记录。需要整理成上面的可读报告时，可以离线运行：

```bash
python scripts/dump_graphs.py \
  --from-dir "$raw_dir" \
  --output-dir debug/matmul-bias-relu-report
```

`dump_graphs.py` 在包住样例命令时会自动打开 `TORCH_COMPILE_DEBUG`、`TORCH_TRACE` 并关闭 Inductor 缓存，所以通常不需要手动设置这些变量。更细的日志选项见 [PyTorch 编译器调试说明](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_faq.html)。

这条原生命令主要用于查看 PyTorch 的原始图和 IR。要保存 TileLang 前端与设备端源码，请使用上一节的 `TLCN_DUMP_DIR` 或 `tilelang_dump_dir`。

## 样例跑不起来

先尝试运行下面的命令检查 Python 环境和依赖，再单独测试 NPU 能否编译并运行简单的加法。

```bash
python scripts/check_env.py
python scripts/check_kernels.py --target ascend --output-dir debug/kernel-smoke
```
