# 六步融合

[cases.py](cases.py) 定义六步 residual epilogue，计算 `relu((x + residual + bias) * scale) * 0.5 + residual`。输入和残差是 FP32 `[4096, 1024]`，bias 为 `[1024]`，scale 是值为 0.7 的零维 Tensor。

从仓库根目录加载 [环境](../README.md) 后运行。

```bash
python -m benchmarks.run --suite residual --trace
python -m benchmarks.run --suite residual --op-analysis
```

[四后端实测报告](report.md) · [算子组和流水线分析](op_analysis.md)
