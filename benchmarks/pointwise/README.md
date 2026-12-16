# 逐元素计算与融合

[cases.py](cases.py) 定义 20 个 FP32 模型测例。add、sub、mul、ReLU 和 `relu((a + b) * 0.5)` 各测 1024、1025 和 1,048,576 个元素。另有用于核对算子组的 1024 元素 `relu(a + b)`、bias 广播、带标量 Tensor 的融合以及返回中间结果的多输出用例。

输入形状和模型表达式沿用 [Stage 1](../archive/stage1/README.md)。这次按四后端的统一口径测量，由各后端的正常编译流程决定如何融合。Stage 1 的调度节点检查仍可用于专项诊断。

从仓库根目录加载 [环境](../README.md) 后运行。

```bash
python -m benchmarks.run --suite pointwise
python -m benchmarks.run --suite pointwise --case fusion_outputs_n1025 --trace
```

[四后端实测报告](report.md)
