# NPU 性能基准

先加载 CANN 环境，再从仓库根目录激活包含 Triton-Ascend 的虚拟环境。首次安装见 [Triton 对照环境](../scripts/README.md#triton-对照环境)。

```bash
source scripts/env.sh both
python -m benchmarks.run --list
python -m benchmarks.run --case add-1m --seed 123 --trace
python -m benchmarks.run --suite pointwise --suite residual --device 0
```

默认运行 `examples` 套件。`--suite` 和 `--case` 可重复指定，`--suite all` 选择所有自动发现的套件，也可用 `--case pointwise/add_n1024` 指定所选套件中的完整测例名。`--list` 默认列出所有自动发现的套件。`--device` 使用当前进程可见的 NPU 序号，默认为 0。

在其他目录下，可通过绝对路径调用 `python /path/to/repo/benchmarks/run.py`。默认在当前工作目录创建 `run_*/`。使用 `--output-dir results/exp1` 时，报告和采集产物直接写入 `results/exp1/`。可指定现有目录，脚本会检查报告和产物路径是否已经被占用。

`python -m benchmarks.run` 会自动通过 `scripts/with_triton_compiler.sh` 为 Triton 子进程配置 C++20 编译器。

## 测例和套件

| 套件 | 测例 | 最新实测 |
| --- | --- | --- |
| [examples](examples/README.md) | 39 个测例，复用 [examples/](../examples/README.md) 的模型函数 | [报告](examples/report.md) |
| [pointwise](pointwise/README.md) | 20 个逐元素、广播和融合测例 | [报告](pointwise/report.md) |
| [residual](residual/README.md) | 六步融合模型 | [报告](residual/report.md) · [算子分析](residual/op_analysis.md) |
| [dlrm](dlrm/README.md) | 预测用户是否会点击推荐内容的深度学习模型 | [报告](dlrm/report.md) · [算子分析](dlrm/op_analysis.md) |
| [transformer](transformer/README.md) | CLIP ViT-B/32 编码器层和 Qwen3-0.6B 解码器层 | [报告](transformer/report.md) |

## ACLGraph 对照

```bash
python -m benchmarks.run --aclgraph --suite dlrm --output-dir tmp/dlrm-graphs
```

`--aclgraph` 切换到五组独立进程，仍支持原有的套件、测例、输入种子、设备和计时参数。新建输出目录以保留常规对照的报告。

| 比较项 | `torch.compile` 配置 |
| --- | --- |
| Eager | `backend="eager"` |
| TorchAir | `backend="npugraph_ex"` |
| Triton-Ascend + ACLGraph | Inductor 的 `npu_backend="default"` 和 `triton.cudagraphs=True` |
| TileLang Ascend / PTO + ACLGraph | Inductor 的 `npu_backend="tilelang"`、相应 target 和 `npugraph_ex=True` |

TileLang 的开关启用 Inductor 的 NPUGraphTree，保留 TileLang 代码生成。TorchAir 行使用独立的编译后端。运行器会从子进程环境中移除 `TLCN_NPUGRAPH_EX` 和 `TORCHINDUCTOR_NPU_BACKEND`，避免交互环境的默认配置改变对照组。

预热后，脚本先用输入工厂生成下一批数据，再切回原始输入，两次都与 NPU eager 比较输出。它在计时窗口外记录这两次调用中的 `NPUGraph.replay`。图模式后端没有回放或两次回放的图实例序列不同，测例会报错。分区后一次 forward 可以回放多个图，`Replays/call` 显示每次执行的回放次数。这个计数不能证明所有算子都已入图。排查跳过捕获的原因时可设置 `TORCH_LOGS=cudagraphs`，正式计时请关闭日志。

报告给出每次调用开始至返回的 Host 时间，以及从同一起点到 `torch.npu.synchronize()` 完成的端到端时间。Host 时间包括调用期间可能发生的等待。JSON 保留两组原始样本。每次图回放可能对应多个设备任务，因此该模式跳过常规 kernel 计数和 profiler，不需要 `msprof`，也不接受 `--trace`、`--profile-calls` 和 `--op-analysis`。

## 常规测量口径

脚本在同一张 NPU 上串行运行四个独立进程，对应 `torch.compile(backend="eager")`、Inductor/Triton-Ascend、Inductor/TileLang Ascend 和 Inductor/TileLang PTO。锁定的 PyTorch/TorchNPU 2.14.0 环境还需要在 Triton 子进程内适配 `strict_sum=False`，报告 JSON 会记录是否启用。

每个后端先完成编译和数值校验，再复用同一批输入预热。默认预热至少调用 20 次，且持续至少 200 ms。常规计时和 profiler 采集分别执行。

各后端每个测例都会从相同的 seed 初始化输入生成器。`--seed` 默认是 42，报告会记录实际值。

**端到端耗时（µs/次）。** 每个样本都是一次完整的调用。开表，执行一次 `compiled(*inputs)`，再调用 `torch.npu.synchronize()` 等到设备完成，然后停表。默认重复这套动作 30 次，取这 30 个独立样本的中位数。编译、预热、输入准备、结果校验和 profiler 采集都在计时窗口之外。预热或测量期间遇到 Dynamo 重编译会报错。

**Kernel 耗时总和（µs/次）。** 再预热 3 次，然后打开 profiler，默认记录 10 次模型调用。`kernel_details.csv` 中每条计算任务都贡献一次自己的 `Duration(us)`。同名 kernel 发射多次时，每条记录都会加进去。比如一次 forward 运行两次 A、一次 B，采集 10 次 forward 就会统计 20 次 A 和 10 次 B 的设备耗时，最后把总和除以 10，得到单次 forward 的平均 kernel 耗时总和。统计覆盖 AI Core、Vector Core、AI CPU 和 MIX 计算任务。时间上发生重叠的任务也分别计入。端到端耗时另行反映 Host 开销、同步等待和设备空档。

脚本校验 trace 中的模型调用次数，并在有 CANN Runtime kernel 提交事件时核对设备任务数。采集不完整会单独重采 profiler，最多重采两次。端到端的原始样本始终保留。

可用 `--warmup-ms`、`--samples` 和 `--profile-calls` 调整测量参数。同一组性能对比使用同一张卡和相同的参数。

## 报告和 trace

- `report.md` 列出各后端耗时和相对 eager 的倍数。测例失败时仍会生成报告，命令返回非零退出码。
- `report.json` 保存原始端到端样本、按 kernel 名和核类型汇总的设备时间、输入规格和环境版本。各后端日志在 `workers/`。
- `artifacts/<suite>/<case>/<backend>/kernel_details.csv` 保存原始设备任务记录。开启 `--trace` 后，同目录会保留 `trace_view.json`，可用 MindStudio Insight 或 Perfetto 打开。

查找 TileLang 源码时，从 CSV 的 `Name` 列复制 `tl_..._kernel`，在对应测例和后端的 dump 中搜索同名 wrapper 调用和源码文件。 [导出和查看编译产物](../examples/DEBUG.md#从-wrapper-找到对应的-kernel)

在 trace 里搜索 `benchmark.forward` 可以定位一次模型调用，这是 benchmark 加在 CPU 时间线上的标记。Host→Device 箭头从 CPU 提交 kernel 的事件指向 NPU 执行该 kernel 的事件。TileLang 直接派发时，CANN 有时缺少画箭头所需的配对信息。设备执行记录仍可在 NPU 轨道和 `kernel_details.csv` 查看。

[Stage 1 历史结果和专项诊断工具](archive/stage1/README.md)

## 算子组和流水线分析

使用 `--op-analysis` 可在常规测量后自动生成算子分析报告。以下命令用内置测例检查各后端是否将加法和 ReLU 融合为一个 kernel。

```bash
python -m benchmarks.run --suite pointwise --case add_relu_n1024 \
    --op-analysis --output-dir tmp/results/add-relu
```

脚本先测量模型的整体性能，生成 `report.md`，再单独采集算子级数据，生成 `op_analysis.md`。两份报告都在 `tmp/results/add-relu/` 下。

先检查 `op_analysis.md` 对照表中的“任务序列”。如果显示“不一致”，请换一个 `--output-dir` 重新运行上面的命令。若复测后仍不一致，先排查报告标出的第一处 kernel 差异，暂不对比该后端的两份结果。

任务序列一致后，可按算子组比较各后端的 kernel、设备耗时和加速比（Eager 耗时 / 后端耗时）。Cube 和 Vector 的各流水线可并行，耗时不能直接相加。

如需离线分析，保留完整运行目录，执行 `python -m benchmarks.op_analysis tmp/results/add-relu`。该命令只用已有数据重新生成 `op_analysis.md` 和 `op_analysis.json`，不会重新测量。

## 新增测例和套件

运行器会扫描 `benchmarks/` 的一级子目录。脚本用一个顶层 `SUITE = Suite(...)` 声明同时提供套件名和测例。发现时读取声明里的字符串字面量名称，选中套件后才加载脚本。套件名和测例名可用英文字母、数字、下划线和连字符，从字母或数字开头。`all` 是命令行保留的套件名。

例如，将以下脚本保存为 `benchmarks/custom/cases.py`，就可以用 `python -m benchmarks.run --suite custom` 运行。

```python
from benchmarks.cases import Case, Suite, normal_inputs

SUITE = Suite(
    name="custom",
    cases={
        "add-64k": Case("examples.minimal_add:add", normal_inputs((65536,), (65536,))),
    },
)
```

也可以把脚本放在任意目录，显式传入文件路径。相对路径从调用目录解析，报告记录实际使用的脚本。同目录的辅助模块可通过相对导入使用，例如 `from .helpers import model`。

```bash
python -m benchmarks.run --list --suite ./experiments/my_cases.py
python -m benchmarks.run --suite ./experiments/my_cases.py --case add-64k
```

[Case](cases.py) 接收模型、输入工厂，以及可选的正确性容差和 Inductor 配置。

- 模型可以是本地函数、已初始化的 `nn.Module`，或示例中的函数引用。运行器将 `nn.Module` 放到目标设备并设为 eval 模式。若模块含随机初始化的参数，构造时统一其参数值。
- 输入工厂 `make_inputs(*, generator, device)` 接收 CPU 生成器和目标设备，返回模型的参数元组。用传入的生成器构造随机输入，即可在四个后端复现同一批输入。一个模型可以配多个工厂，分别测试不同形状、dtype 或数据分布。
- 正确性容差可指定为 `(rtol, atol)`。省略时使用 PyTorch 的 dtype 默认容差。
- `compile_options` 为当前测例补充 Inductor 编译选项。例如 [Qwen3 BF16](transformer/cases.py) 用 `{"emulate_precision_casts": True}` 保留低精度舍入。常规测量和算子诊断使用相同的选项，后端与 target 由运行器指定。eager 不使用这些选项。
