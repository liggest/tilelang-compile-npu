# 三层 MLP 分类器

[cases.py](cases.py) 定义三层全连接网络 `64 → 128 → 64 → 16`，前两层后接 ReLU。模型在 CPU 上用合成数据训练，基准只测 FP32 前向推理，输入为 `[256, 64]`，输出为 `[256, 16]`。

从仓库根目录加载[环境](../README.md)后运行。

```bash
python -m benchmarks.run --suite classification
python -m benchmarks.run --suite classification --op-table
```

[四后端实测报告](report.md) · [算子分析表格](op_table.md) · [算子组和流水线分析](op_analysis.md)

## 参考

- [torch-tilelang 分类示例](https://github.com/easy-tilelang/torch-tilelang/blob/82c9ac709a8d675782f4780c15e9cf58533b30bc/examples/ascend/end_to_end/classification.py)
