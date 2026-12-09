# Stage 1 性能基准与专项诊断

比较 Triton-Ascend、TileLang/Ascend 和 TileLang/PTO，测试前需在同一环境中[安装这三个后端](../../../scripts/README.md#triton-对照环境)。以下命令从仓库根目录运行。

以下记录使用 Ascend 950PR、CANN 9.2.0、PyTorch/torch_npu 2.14.0、Triton-Ascend 3.6.0.post2、TileLang 0.1.16 和 PTOAS 0.76。耗时单位为 µs，越小越好；整体耗时包括一次调用及同步等待完成。

## 逐元素计算与融合

[paired.py](paired.py) 在同一进程中比较三个后端，[cases.json](cases.json) 定义了 19 个用例，包括 add、sub、mul、ReLU、组合表达式、bias 广播和多输出融合：

```bash
bash scripts/with_triton_compiler.sh python benchmarks/archive/stage1/paired.py \
  --suite pointwise --output tmp/pointwise.json
```

脚本先编译和预热，再交错执行三个后端，每个用例记录 30 个单次调用样本。结果如下：

| 用例 | Triton | TileLang/Ascend | TileLang/PTO |
| --- | ---: | ---: | ---: |
| add_n1024 | 26.80 | 23.35 | 23.26 |
| add_n1025 | 26.09 | 23.68 | 23.37 |
| add_n1048576 | 30.50 | 24.54 | 24.32 |
| sub_n1024 | 26.21 | 23.39 | 23.32 |
| sub_n1025 | 26.31 | 23.45 | 23.07 |
| sub_n1048576 | 29.18 | 23.10 | 23.73 |
| mul_n1024 | 27.04 | 23.17 | 23.46 |
| mul_n1025 | 27.51 | 23.32 | 23.55 |
| mul_n1048576 | 29.67 | 23.03 | 23.29 |
| relu_n1024 | 25.27 | 22.75 | 23.06 |
| relu_n1025 | 26.88 | 23.83 | 23.66 |
| relu_n1048576 | 27.96 | 22.77 | 23.21 |
| chain_n1024 | 28.07 | 23.13 | 23.26 |
| chain_n1025 | 25.97 | 23.52 | 23.77 |
| chain_n1048576 | 29.17 | 23.17 | 23.23 |
| bias_chain_2x3x65 | 25.70 | 22.94 | 23.13 |
| fusion_bias_2x3x65 | 26.13 | 23.88 | 23.73 |
| fusion_n1048576 | 29.98 | 23.59 | 23.63 |
| fusion_outputs_n1025 | 28.48 | 25.04 | 25.08 |

`n` 后的数字为输入长度。`chain` 计算 `relu((a + b) * 0.5)`；`fusion` 计算 `relu((a + bias) * multiplier)`，`fusion_outputs` 还返回中间的加法结果。带 `2x3x65` 的用例使用该形状的输入和长度为 65 的 bias。

## 六步融合

模型使用 `[4096, 1024]` 的 `x`、`residual`，长度为 1024 的 bias，以及零维 scale：

```python
def residual_epilogue(x, residual, bias, scale):
    y = x + residual
    y = y + bias
    y = y * scale
    y = y.relu()
    return y * 0.5 + residual
```

运行同一脚本的 residual 测试组，可比较 PyTorch 直接执行（eager）和三个编译后端：

```bash
bash scripts/with_triton_compiler.sh python benchmarks/archive/stage1/paired.py \
  --suite residual --output tmp/residual.json
```

该组使用 `torch.utils.benchmark.Timer`，每段十次调用，交错测量 15 轮。下表取每段平均耗时的中位数：

| 执行方式 | 整体耗时 |
| --- | ---: |
| eager | 62.20 |
| Triton | 37.71 |
| TileLang/Ascend | 31.62 |
| TileLang/PTO | 31.22 |

两组测试都复用输入，保留所有样本，不主动清理 L2。JSON 中包含原始耗时和统计结果；对应的 `.artifacts/` 目录保存生成的调用代码、kernel 源码和融合记录。

## 其它测量工具

[compare.py](compare.py) 每次只运行一个后端，并按 [protocol.json](protocol.json) 记录首次调用、预热后的整体耗时和 NPU Event 时间。例如单独测量 PTO 的 add：

```bash
bash scripts/with_triton_compiler.sh python benchmarks/archive/stage1/compare.py \
  --backend pto --case add_n1024 --output tmp/compare-pto.json
```

[diagnose.py](diagnose.py) 进一步拆开完整调用、生成的调用代码、预分配输出后的 kernel 派发，并用 profiler 采集设备 kernel 耗时：

```bash
bash scripts/with_triton_compiler.sh python benchmarks/archive/stage1/diagnose.py \
  --backend pto --case add_n1024 --output tmp/diagnose-pto.json
```

运行 benchmark 时尽量保持设备空闲。整体调用、Event 和 profiler 的设备耗时分别保存在结果中，方便观察时间花在哪个环节。
