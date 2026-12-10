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
| [examples](examples/README.md) | 复用样例模型，输入由 benchmark 定义 | [报告](examples/report.md) |
| [pointwise](pointwise/README.md) | 19 个逐元素、广播和融合测例 | [报告](pointwise/report.md) |
| [residual](residual/README.md) | 六步融合模型 | [报告](residual/report.md) |

## 测量口径

脚本在同一张 NPU 上串行运行四个独立进程，对应 `torch.compile(backend="eager")`、Inductor/Triton-Ascend、Inductor/TileLang Ascend 和 Inductor/TileLang PTO。锁定的 PyTorch/TorchNPU 2.14.0 环境还需要在 Triton 子进程内适配 `strict_sum=False`，报告 JSON 会记录是否启用。

每个后端先完成编译和数值校验，再复用同一批输入预热。默认预热至少调用 20 次，且持续至少 200 ms。常规计时和 profiler 采集分别执行。

各后端每个测例都会从相同的 seed 初始化输入生成器。`--seed` 默认是 42，报告会记录实际值。

**端到端耗时（µs/次）。** 每个样本都是一次完整的调用。开表，执行一次 `compiled(*inputs)`，再调用 `torch.npu.synchronize()` 等到设备完成，然后停表。默认重复这套动作 30 次，取这 30 个独立样本的中位数。编译、预热、输入准备、结果校验和 profiler 采集都在计时窗口之外。预热或测量期间遇到 Dynamo 重编译会报错。

**Kernel 耗时总和（µs/次）。** 再预热 3 次，然后打开 profiler，默认记录 10 次模型调用。`kernel_details.csv` 中每条计算任务都贡献一次自己的 `Duration(us)`。同名 kernel 发射多次时，每条记录都会加进去。比如一次 forward 运行两次 A、一次 B，采集 10 次 forward 就会统计 20 次 A 和 10 次 B 的设备耗时，最后把总和除以 10，得到单次 forward 的平均 kernel 耗时总和。统计覆盖 AI Core、Vector Core、AI CPU 和 MIX 计算任务。时间上发生重叠的任务也分别计入。端到端耗时另行反映 Host 开销、同步等待和设备空档。

脚本校验 trace 中的模型调用次数，并在有 CANN Runtime kernel 提交事件时核对设备任务数。采集不完整会单独重采 profiler，最多重采两次。端到端的原始样本始终保留。

可用 `--warmup-ms`、`--samples` 和 `--profile-calls` 调整测量参数。同一组性能对比使用同一张卡和相同的参数。

## 报告和 trace

- `report.md` 列出每个测例的四后端耗时和相对 eager 的倍数。运行终端也打印此表。任一测例失败时，脚本仍会生成报告并返回非零退出码。
- `report.json` 保存原始端到端样本、按 kernel 名和核类型汇总的设备时间、输入规格和环境版本。输入规格保留嵌套列表或字典结构，并记录每个张量的形状和 dtype。各后端日志在 `workers/`。
- `artifacts/<suite>/<case>/<backend>/kernel_details.csv` 保存原始设备任务记录。开启 `--trace` 后，同目录会保留 `trace_view.json`，可用 MindStudio Insight 或 Perfetto 打开。

**Host→Device 连线**是查看器里从 Host 的 Runtime 提交事件指向设备 kernel 的箭头，用来标明两条事件的关联。通过 TileLang 直接派发时，CANN 有时只导出两条轨道上的事件，缺少箭头。可以先搜索 `benchmark.forward` 定位模型调用，再对照 Runtime 提交和 NPU kernel 轨道上的时间。kernel 耗时取自 CSV 的设备记录，统计时不依赖这类箭头。

[Stage 1 历史结果和专项诊断工具](archive/stage1/README.md)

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

[Case](cases.py) 接收模型、输入工厂和可选的正确性容差。

- 模型可以是本地函数、已初始化的 `nn.Module`，或示例中的函数引用。运行器将 `nn.Module` 放到目标设备并设为 eval 模式。若模块含随机初始化的参数，构造时统一其参数值。
- 输入工厂 `make_inputs(*, generator, device)` 接收 CPU 生成器和目标设备，返回模型的参数元组。用传入的生成器构造随机输入，即可在四个后端复现同一批输入。一个模型可以配多个工厂，分别测试不同形状、dtype 或数据分布。
- 正确性容差可指定为 `(rtol, atol)`。省略时使用 PyTorch 的 dtype 默认容差。
