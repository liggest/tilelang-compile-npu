# NPU 性能基准

本目录提供 Eager、Triton-Ascend、TileLang-Ascend 和 TileLang-PTO 的统一测量、报告和算子分析工具。示例命令默认从仓库根目录执行。

## 运行基准

四后端对比需要加载 CANN，并激活包含 Triton-Ascend 的环境。首次安装见 [Triton 对照环境](../scripts/README.md#triton-对照环境)。

```bash
source scripts/env.sh both
python -m benchmarks.run --list
python -m benchmarks.run --case add-1m --seed 123 --trace
python -m benchmarks.run --suite pointwise --suite residual --device 0
```

运行器默认执行 `examples` 套件。常用参数如下。

| 参数 | 作用 |
| --- | --- |
| `--suite NAME` | 选择套件，可重复指定。`--suite all` 选择全部套件。 |
| `--case SUITE/CASE` | 选择测例，可重复指定。省略套件名时按当前选择的套件匹配，名称重复时使用完整路径。 |
| `--list` | 列出自动发现的套件和测例。 |
| `--device N` | 选择当前进程可见的 NPU，默认为 `0`。 |
| `--output-dir DIR` | 将报告和采集产物写入指定目录。 |

默认在当前工作目录创建 `run_*/`。指定 `--output-dir results/exp1` 后，报告和采集产物直接写入该目录，脚本会检查已有目录中的路径是否已被占用。

`python -m benchmarks.run` 会通过 `scripts/with_triton_compiler.sh` 自动为 Triton 子进程配置 C++20 编译器。

在其他目录运行时，可用绝对路径调用 `python /path/to/repo/benchmarks/run.py`。

## 测例和套件

| 套件 | 测例 | 最新实测 |
| --- | --- | --- |
| [examples](examples/README.md) | 46 个测例，复用 [examples/](../examples/README.md) 的 37 个模型函数 | [报告](examples/report.md) |
| [pointwise](pointwise/README.md) | 20 个逐元素、广播和融合测例 | [报告](pointwise/report.md) |
| [residual](residual/README.md) | 六步融合模型 | [报告](residual/report.md) · [算子分析](residual/op_analysis.md) |
| [classification](classification/README.md) | 三层 FP32 分类器，每批 256 个样本 | [报告](classification/report.md) · [算子表格](classification/op_table.md) · [算子分析](classification/op_analysis.md) |
| [dlrm](dlrm/README.md) | 预测用户是否会点击推荐内容的深度学习模型 | [报告](dlrm/report.md) · [算子表格](dlrm/op_table.md) · [算子分析](dlrm/op_analysis.md) |
| [transformer](transformer/README.md) | CLIP ViT-B/32 编码器层和 Qwen3-0.6B 解码器层 | [报告](transformer/report.md) · [算子表格](transformer/op_table.md) · [算子分析](transformer/op_analysis.md) |

## 测量口径

### 后端和共同设置

每个测例在同一张 NPU 上串行运行四个独立进程，对应 `torch.compile(backend="eager")`、Inductor/Triton-Ascend、Inductor/TileLang Ascend 和 Inductor/TileLang PTO。锁定的 PyTorch/TorchNPU 2.14.0 环境在 Triton 子进程中适配 `strict_sum=False`，是否启用会记录在报告 JSON 中。

每个后端先完成编译和数值校验，再复用同一批输入预热。默认预热至少 20 次且持续至少 200 ms。各后端使用相同的输入 seed，`--seed` 默认为 `42`。常规计时和 profiler 采集分别执行。

可用 `--warmup-ms`、`--samples` 和 `--profile-calls` 调整测量参数。同一组性能对比应使用同一张卡和相同的参数。

### 端到端耗时

每个样本执行一次完整调用。脚本开始计时后调用 `compiled(*inputs)`，再调用 `torch.npu.synchronize()` 等待设备完成，最后停止计时。默认重复 30 次并取中位数。编译、预热、输入准备、结果校验和 profiler 采集均不计入窗口。预热或测量期间发生 Dynamo 重编译会报错。

### Kernel 耗时总和

脚本额外预热 3 次，然后打开 profiler，默认记录 10 次模型调用。`kernel_details.csv` 中每条计算任务贡献一次自己的 `Duration(us)`，最后按模型调用次数求平均。比如一次 forward 发射两次 A 和一次 B，记录 10 次 forward 后就统计 20 条 A 和 10 条 B。

统计覆盖 AI Core、Vector Core、AI CPU 和 MIX 计算任务。时间上发生重叠的任务也分别计入。Kernel 耗时总和只反映设备任务，Host 开销、同步等待和设备空档由端到端耗时反映。

### 采集校验

脚本会校验 trace 中的模型调用次数。常规模式核对 CANN Runtime 的 kernel 提交数和设备任务数，图回放核对回放次数和计算任务。采集不完整时会重新采集 profiler，最多两次，端到端原始样本始终保留。

## 报告和 trace

### 报告文件

- `report.md` 列出各后端耗时和相对 Eager 的倍数。测例失败时仍生成报告，但命令返回非零退出码。
- `report.json` 保存端到端原始样本、按 kernel 名和核类型汇总的设备时间、输入规格和环境版本。各后端日志位于 `workers/`。
- `artifacts/<suite>/<case>/<backend>/kernel_details.csv` 保存原始设备任务记录。开启 `--trace` 后，同目录还会保存 `trace_view.json`，可用 MindStudio Insight 或 Perfetto 打开。

### 从报告定位 kernel

从 CSV 的 `Name` 列复制 `tl_..._kernel`，在对应测例和后端导出的 `wrapper.py` 中搜索该名称，即可[找到对应的 kernel 源码](../docs/DEBUG.md#从运算找到-kernel-源码)。

trace 中的 `benchmark.forward` 标记一次模型调用。Host→Device 箭头表示 CPU 提交 kernel 到 NPU 执行的关联。TileLang 直接派发时，CANN 有时缺少绘制箭头所需的配对信息，此时仍可在 NPU 轨道和 `kernel_details.csv` 查看设备执行记录。

### 历史结果

[Stage 1 历史结果和专项诊断工具](archive/stage1/README.md)

## 算子组和流水线分析

使用 `--op-table`（或 `--op-analysis`）查看各后端的算子融合情况和性能差异。

```bash
python -m benchmarks.run --suite pointwise --case add_relu_n1024 \
    --op-table --output-dir tmp/results/add-relu
```

- `op_table.md` 按测例和融合组对比各后端的 kernel 耗时、流水线耗时和相对 Eager 的加速比。
- `op_analysis.md` 提供算子来源、任务序列和流水线明细。

两份报告来自单独的诊断采集。流水线分析会启用硬件性能计数器，因此 kernel 总耗时可能高于 `report.md` 的常规测量值，即使任务序列一致，两次采集的加速比也可能不同。比较整体性能时，以 `report.md` 为准。各流水线可以并行，耗时不能直接相加。

若 `op_analysis.md` 显示任务序列不一致，请换一个输出目录复测。保留完整运行目录后，可用以下命令离线重新生成报告。

```bash
python -m benchmarks.op_analysis tmp/results/add-relu
```

## ACLGraph 对照

使用 `--aclgraph`（别名 `--npugraph_ex`）比较 eager、独立的 `npugraph_ex` 后端，以及开启回放的 Triton-Ascend、TileLang Ascend 和 TileLang PTO。

```bash
python -m benchmarks.run --npugraph_ex --case custom-op --op-analysis
```

除端到端耗时和 Kernel 耗时总和外，报告还列出调用返回前的 Host 耗时和每次调用的回放次数。该模式支持 `--profile-calls`、`--trace` 和 `--op-analysis`。图输入拷贝占用的计算核计入总耗时，并在算子分析中单列。

## 新增测例和套件

### 放置位置和命名

运行器扫描 `benchmarks/` 的一级子目录。每个套件脚本用一个顶层 `SUITE = Suite(...)` 声明套件名和测例。发现阶段只读取声明中的字符串字面量，选中套件后才加载脚本。套件名和测例名可使用英文字母、数字、下划线和连字符，并以字母或数字开头。`all` 是命令行保留的套件名。

### 定义套件

将下面的脚本保存为 `benchmarks/custom/cases.py`，即可用 `python -m benchmarks.run --suite custom` 运行。

```python
from benchmarks.cases import Case, Suite, normal_inputs

SUITE = Suite(
    name="custom",
    cases={
        "add-64k": Case("examples.minimal_add:add", normal_inputs((65536,), (65536,))),
    },
)
```

### 从外部脚本运行

也可以将脚本放在任意目录，并显式传入文件路径。相对路径从调用目录解析，报告会记录实际使用的脚本。同目录的辅助模块可以通过相对导入使用。

```bash
python -m benchmarks.run --list --suite ./experiments/my_cases.py
python -m benchmarks.run --suite ./experiments/my_cases.py --case add-64k
```

### Case 参数

[Case](cases.py) 接收模型、输入工厂，以及可选的正确性容差和 Inductor 配置。

- 模型可以是本地函数、已初始化的 `nn.Module` 或示例中的函数引用。运行器会将 `nn.Module` 放到目标设备并设为 eval 模式。若模块含随机初始化参数，构造时应统一参数值。
- 输入工厂 `make_inputs(*, generator, device)` 接收 CPU 生成器和目标设备，返回模型的参数元组。使用传入的生成器构造随机输入，可以让四个后端复用同一批输入。一个模型可以配置多个工厂，分别测试不同形状、dtype 或数据分布。
- 正确性容差可指定为 `(rtol, atol)`。省略时使用 PyTorch 的 dtype 默认容差。
- `compile_options` 为当前测例补充 Inductor 编译选项。例如 [Qwen3 BF16](transformer/cases.py) 使用 `{"emulate_precision_casts": True}` 保留低精度舍入。常规测量和算子诊断使用相同选项，后端与 target 由运行器指定，eager 不使用这些选项。
