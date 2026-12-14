# 编译调试

## 整理后的编译产物

用 `dump_graphs.py` 运行模型，可以一起保存 Dynamo FX 图、Inductor 调度 IR 和生成的源码。已有 PyTorch 原始调试文件也可以离线整理。两种入口的命令见 [导出编译产物](../scripts/README.md#导出编译产物)。

以 `rms-scaled-linear --target ascend` 为例，默认输出结构如下。

```text
<output-dir>/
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
        ├── tl_cast_mul_sum_4c24234c_kernel.py
        ├── tl_cast_mul_sum_4c24234c_kernel_device.asc
        ├── tl_div_add_rsqrt_mul_4585a04c_kernel.py
        └── tl_div_add_rsqrt_mul_4585a04c_kernel_device.asc
```

从 `index.md` 打开 `operators.md`，可以对照 Dynamo 捕获的算子和 Inductor lowering 前的算子。脚本按捕获到的编译记录依次编号为 `graph-01`、`graph-02` 等。一个脚本可以执行多个 `torch.compile`，同一个编译入口也可能因 graph break 或重编译产生多条记录。

脚本用 Inductor trace 里的 wrapper 源码匹配导出的 `wrapper.py`，匹配唯一时把 IR 和源码放到对应的图目录。上例的一张图有一份 wrapper，wrapper 调用两个 TileLang kernel。一条编译记录也可能有多份 wrapper，例如前向和反向各一份。这时源码放在该图的 `codegen/wrapper-01/`、`codegen/wrapper-02/` 下。无法唯一配对的 wrapper 保存在输出根目录的 `codegen/`，并在索引里列出。

## 单独导出 wrapper 和 kernel 源码

给已有的 TileLang 模型命令设置 `TLCN_DUMP_DIR`。例如在仓库根目录运行以下命令。

```bash
TLCN_DUMP_DIR=tmp/codegen python examples/minimal_add.py --target pto
```

也可以给某次 `torch.compile` 的顶层 `options` 指定导出目录。

```python
compiled = torch.compile(
    model,
    backend="inductor",
    options={
        "npu_backend": "tilelang",
        "tilelang_options": {"target": "pto"},
        "tilelang_dump_dir": "tmp/codegen",
    },
)
```

导出默认关闭。`options["tilelang_dump_dir"]` 覆盖环境变量，传空字符串可以关闭当前编译的导出。

### 从 wrapper 找到对应的 kernel

单独导出源码时，每次加载启用了导出的 wrapper 模块，都会写一个新的 `graph-*` 目录。随机后缀让多个进程可以共用一个导出根目录。后续调用会复用已加载的模块。

打开 `wrapper.py`，按顺序查看 `tl_..._kernel(...)` 调用及其输入、输出缓冲区。比如 `tl_cast_mul_sum_4c24234c_kernel(...)` 对应同目录下的 `tl_cast_mul_sum_4c24234c_kernel.py` 和 `tl_cast_mul_sum_4c24234c_kernel_device.asc`。PTO 设备源码的后缀是 `_device.ptodsl.py`。名字由简短算子描述和根据源码及编译选项生成的哈希组成。

调用上方的 `TileLang compute` 列出当前 kernel 的计算运算。名字较长时会截短，可以读这条注释查看其余运算。`TileLang FX origins` 列出可在 `inductor_post_grad.py` 中查找的来源节点，其中也可能包括上游 kernel 或布局变换的节点。遇到 `view=aten.reshape` 这样的写法，左边是 FX 节点名，右边是对应的算子。

可以用以下命令列出所有已导出的 TileLang 调用位置。

```bash
rg -n -g wrapper.py '^\s*tl_\w+_kernel\(' tmp/codegen
```

如果同一次调试涉及多个模型或用例，可以分别指定导出根目录，例如 `tmp/codegen/add` 和 `tmp/codegen/rms-linear`，再在各自目录内对照 wrapper 和 kernel。

## 查看 PyTorch 原始日志

要查看 PyTorch 自己的日志和文件，可以从仓库根目录运行以下命令。目录树中的 `<raw-output-dir>` 代表 `raw_output_dir`。

```bash
raw_output_dir="$PWD/tmp/inductor-raw"
mkdir -p "$raw_output_dir"

TORCH_LOGS="graph_code,aot_graphs,post_grad_graphs" \
TORCH_COMPILE_DEBUG=1 \
TORCH_COMPILE_DEBUG_DIR="$raw_output_dir" \
TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 \
python examples/reductions_and_linear.py --op rms-scaled-linear --target ascend \
  > "$raw_output_dir/graphs.log" 2>&1
```

```text
<raw-output-dir>/
├── graphs.log
└── torch_compile_debug/
    ├── tlparse/
    │   └── dedicated_log_torch_trace_*.log
    └── run_*/
        └── torchinductor/
            └── model_*/
                ├── fx_graph_readable.py
                ├── fx_graph_transformed.py
                ├── ir_pre_fusion.txt
                ├── ir_post_fusion.txt
                └── output_code.py
```

`graphs.log` 包含普通文本日志，`tlparse/` 保存机器可读的编译事件。要把这份原始输出整理成前面的报告，见 [脚本的 `--from-dir` 用法](../scripts/README.md#导出编译产物)。 [PyTorch 日志选项](https://docs.pytorch.org/docs/2.14/generated/torch._logging.set_logs.html)

## 对照各阶段的 FX 图

| 阶段 | 整理后的文件 | PyTorch 原始输出 |
| --- | --- | --- |
| Dynamo 捕获 | `dynamo.py` | `graphs.log` 中的 `[__graph_code]` 和 `tlparse/` 中的结构化事件 |
| AOTDispatcher 分解和分区 | `aot_inference.py` 或 `aot_forward.py`、`aot_backward.py` | `graphs.log` 中的 `[__aot_graphs]` |
| Inductor 的 post-grad passes 前 | `inductor_before_post_grad.py` | `tlparse/` 中的 `before_post_grad_graph` |
| Inductor 的 post-grad passes 后 | `inductor_post_grad.py` | `fx_graph_transformed.py` 或 `graphs.log` 中的 `[__post_grad_graphs]` |

`aot_*.py` 取决于这一段图的编译是否需要 autograd。示例用了 `torch.inference_mode()`，因此生成 `aot_inference.py`。需要梯度的编译会由 AOTDispatcher 将联合图分为前向图和反向图，对应 `aot_forward.py` 和 `aot_backward.py`。同一个模型换一种运行方式也可能走不同分支。 [PyTorch 编译产物说明](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/programming_model.observability.html)

`fx_graph_readable.py` 是进入 Inductor 时的 FX 图，此时已经做过 AOT 分解。比如 `linear` 已经展开成转置、`mm` 和形状变换。Inductor 接着把 `view` 改写成 `reshape` 并补做 FakeTensor 推断，然后保存 `before_post_grad_graph`。运行 post-grad passes 后得到 `fx_graph_transformed.py`。`[__post_grad_graphs]` 是同一阶段的日志版本，附带 stride 和 device。

## 阅读融合前后的 IR

Inductor lowering 按 FX 节点调用 lowering 规则，把算子变成缓冲区、索引表达式、循环体和外部调用。看 `ir_pre_fusion.txt` 时，先从各个 `opN` 的 `writes` 和 `met_dependencies` / `unmet_dependencies` 理清缓冲区依赖，再读 `LoopBody` 的迭代范围和 `ops.load`、`ops.store`、`ops.reduction` 等操作。这个示例里的均值在 IR 中表现为求和归约和除以 `256`。

在 `ir_post_fusion.txt` 中找 `FusedSchedulerNode`，再用 `snodes` 对照组内的原始节点。例如 `op0_op2` 把前面的 `op0` 和 `op2` 放在同一个调度组里。实际派发的 kernel 可在 `wrapper.py` 中核对。
