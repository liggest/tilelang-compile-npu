# 性能测试

比较 Triton-Ascend、TileLang/Ascend 和 TileLang/PTO，测试前需在同一环境中[安装这三个后端](../scripts/README.md#triton-对照环境)。以下命令从仓库根目录运行。

测试环境使用 Ascend 950PR、CANN 9.2.0、PyTorch/torch_npu 2.14.0、Triton-Ascend 3.6.0.post2、TileLang `7536ea47` 和 PTOAS 0.76。耗时单位为 µs，越小越好；整体耗时包括一次调用及同步等待完成。

## 逐元素计算与融合

[paired.py](paired.py) 在同一进程中比较三个后端，[cases.json](cases.json) 定义了 19 个用例，包括 add、sub、mul、ReLU、组合表达式、bias 广播和多输出融合：

```bash
bash scripts/with_triton_compiler.sh python benchmarks/paired.py \
  --suite pointwise --output tmp/pointwise.json
```

脚本先编译和预热，再交错执行三个后端，每个用例记录 30 个单次调用样本。结果如下：

| 用例 | Triton | TileLang/Ascend | TileLang/PTO |
| --- | ---: | ---: | ---: |
| add_n1024 | 26.09 | 25.21 | 24.77 |
| add_n1025 | 28.77 | 26.34 | 26.25 |
| add_n1048576 | 30.19 | 25.76 | 25.89 |
| sub_n1024 | 27.05 | 25.30 | 24.99 |
| sub_n1025 | 27.05 | 24.74 | 25.01 |
| sub_n1048576 | 29.12 | 23.52 | 23.51 |
| mul_n1024 | 27.59 | 24.58 | 25.08 |
| mul_n1025 | 30.85 | 29.78 | 29.66 |
| mul_n1048576 | 28.82 | 23.45 | 23.52 |
| relu_n1024 | 26.34 | 24.96 | 24.63 |
| relu_n1025 | 26.57 | 24.14 | 23.92 |
| relu_n1048576 | 26.14 | 23.81 | 23.83 |
| chain_n1024 | 26.57 | 25.70 | 25.42 |
| chain_n1025 | 27.58 | 26.02 | 26.38 |
| chain_n1048576 | 28.38 | 24.65 | 24.39 |
| bias_chain_2x3x65 | 24.98 | 24.30 | 24.50 |
| fusion_bias_2x3x65 | 26.80 | 26.15 | 25.74 |
| fusion_n1048576 | 29.76 | 25.17 | 25.56 |
| fusion_outputs_n1025 | 28.03 | 26.18 | 26.11 |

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
bash scripts/with_triton_compiler.sh python benchmarks/paired.py \
  --suite residual --output tmp/residual.json
```

该组使用 `torch.utils.benchmark.Timer`，每段十次调用，交错测量 15 轮。下表取每段平均耗时的中位数：

| 执行方式 | 整体耗时 |
| --- | ---: |
| eager | 60.86 |
| Triton | 42.32 |
| TileLang/Ascend | 35.48 |
| TileLang/PTO | 35.17 |

两组测试都复用输入，保留所有样本，不主动清理 L2。JSON 中包含原始耗时和统计结果；对应的 `.artifacts/` 目录保存生成的调用代码、kernel 源码和融合记录。

## 其它测量工具

[compare.py](compare.py) 每次只运行一个后端，并按 [protocol.json](protocol.json) 记录首次调用、预热后的整体耗时和 NPU Event 时间。例如单独测量 PTO 的 add：

```bash
bash scripts/with_triton_compiler.sh python benchmarks/compare.py \
  --backend pto --case add_n1024 --output tmp/compare-pto.json
```

[diagnose.py](diagnose.py) 进一步拆开完整调用、生成的调用代码、预分配输出后的 kernel 派发，并用 profiler 采集设备 kernel 耗时：

```bash
bash scripts/with_triton_compiler.sh python benchmarks/diagnose.py \
  --backend pto --case add_n1024 --output tmp/diagnose-pto.json
```

运行 benchmark 时尽量保持设备空闲。整体调用、Event 和 profiler 的设备耗时分别保存在结果中，方便观察时间花在哪个环节。
