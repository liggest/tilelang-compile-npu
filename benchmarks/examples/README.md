# 样例模型基准

[cases.py](cases.py) 复用 [examples/](../../examples/README.md) 中的 37 个模型函数，共 46 个测例。每个测例在各后端使用相同的输入。

| 样例 | 测量内容 |
| --- | --- |
| [minimal_add](../../examples/minimal_add.py) | 1024、1025 和 1,048,576 个元素的向量加法 |
| [pointwise](../../examples/pointwise.py) | 广播与 ReLU、SiLU、QuickGELU、对称伪量化、角度取余、掩码平方根，以及展平后缩放的单输出和双输出版本 |
| [mixed_type](../../examples/mixed_type.py) | int32 移位和整除后用掩码选择 expm1 结果，以及 int64 索引生成、gather、常量填充与 GELU 的组合 |
| [rowwise](../../examples/rowwise.py) | 按行求和、最小值、最大值及索引、异常值检测、分组绝对值最大值、RMSNorm、LayerNorm、softmax、log_softmax，以及同时返回最大值和分母的 32,769 列 softmax |
| [transpose](../../examples/transpose.py) | BF16 三维张量转置、转置后合并注意力头 |
| [horizontal_fusion](../../examples/horizontal_fusion.py) | 共享输入的逐元素分支、多路行归约、逐元素与行归约混合分支 |
| [embedding_bag](../../examples/embedding_bag.py) | sum 和 mean 各测 FP32、FP16（宽 13）和 BF16（宽 65），含重复索引和空袋 |
| [matmul](../../examples/matmul.py) | BF16 矩阵乘（K 为 64 或 257）、BF16 和 FP32 批量矩阵乘（K 为 63） |
| [matmul_fusion](../../examples/matmul_fusion.py) | 矩阵乘与偏置、缩放、残差和激活的融合，含 addmm |
| [linear](../../examples/linear.py) | RMS 缩放线性层和 FP8 权重线性层 |
| [aclgraph](../../examples/aclgraph.py) | `custom-op` 在逐元素计算中调用自定义正弦算子 |

从仓库根目录加载 [环境](../README.md) 后运行。

```bash
python -m benchmarks.run --suite examples
python -m benchmarks.run --suite examples --case bmm --case embedding-bag-mean-fp16 --trace
```

[四后端实测报告](report.md)
