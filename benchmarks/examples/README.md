# 样例模型基准

[cases.py](cases.py) 复用仓库 [examples/](../../examples/README.md) 中的模型函数，为四个后端生成相同的输入。套件共 29 个测例。

| 样例 | 测量内容 |
| --- | --- |
| [minimal_add](../../examples/minimal_add.py) | 1024、1025 和 1,048,576 个元素的向量加法 |
| [pointwise](../../examples/pointwise.py) | 广播与 ReLU、SiLU、带布尔掩码和非有限值的平方根 |
| [rowwise](../../examples/rowwise.py) | 按行求和、最小值、RMSNorm、softmax 和 log_softmax |
| [embedding_bag](../../examples/embedding_bag.py) | sum 和 mean 各测 FP32、FP16（宽 13）和 BF16（宽 65），含重复索引和空袋 |
| [matmul](../../examples/matmul.py) | BF16 矩阵乘（K 为 64 或 257）、BF16 和 FP32 批量矩阵乘（K 为 63） |
| [matmul_fusion](../../examples/matmul_fusion.py) | 矩阵乘与偏置、缩放、残差和激活的融合，含 addmm |
| [reductions_and_linear](../../examples/reductions_and_linear.py) | 分组绝对值最大值、RMS 缩放线性层和 FP8 权重线性层 |

从仓库根目录加载 [环境](../README.md) 后运行。

```bash
python -m benchmarks.run --suite examples
python -m benchmarks.run --suite examples --case bmm --case embedding-bag-mean-fp16 --trace
```

[四后端实测报告](report.md)
