# 样例模型基准

此套件在 [cases.py](cases.py) 中复用仓库 [examples/](../../examples/README.md) 里的模型函数，输入由基准套件维护。向量 add 覆盖 1024、1025 和 1,048,576 个元素。RMSNorm 分别测 13 和 1024 行，宽度均为 129。其余用例覆盖广播、按行归约、softmax、Cube 矩阵乘、Cube–Vector 融合和线性层。

从仓库根目录加载 [环境](../README.md) 后运行。

```bash
python -m benchmarks.run --suite examples
python -m benchmarks.run --suite examples --case add-1m --case rmsnorm-many-rows --trace
```

[四后端实测报告](report.md)
