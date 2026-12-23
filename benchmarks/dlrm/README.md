# DLRM 推荐模型基准

[模型](dlrm_model.py) 根据 [facebookresearch/dlrm](https://github.com/facebookresearch/dlrm) 的 [DLRM_Net](https://github.com/facebookresearch/dlrm/blob/9bc1bc3602aea22afad3206910cec50f2dbe7364/dlrm_s_pytorch.py) 简化而来，保留单设备的前向和反向计算，省去分布式训练、数据加载、量化和稀疏表压缩。性能基准使用合成输入，只测 FP32 前向推理，无需下载数据集或原仓库。

从仓库根目录加载 [环境](../README.md) 后运行。

```bash
python -m benchmarks.run --suite dlrm
python -m benchmarks.run --suite dlrm --case dot-b256 --trace
python -m benchmarks.run --suite dlrm --op-analysis
```

[四后端实测报告](report.md) · [算子分析表格](op_table.md) · [算子组和流水线分析](op_analysis.md)

## 模型和输入

[两个测例](cases.py) 都使用 batch 256。底层 MLP 将 13 个稠密特征映射为 16 维向量。4 张 EmbeddingBag 表分别有 1000、1200、800、2000 行，每行 16 维，每个样本在每张表中查 5 个索引并求和。顶层 MLP 接收特征交互结果，输出点击概率。

| 测例 | 特征交互 | 顶层 MLP 输入维度 |
| --- | --- | ---: |
| `dot-b256` | 对 5 个向量两两求内积，取不含对角线的下三角，与稠密向量拼接 | 16 + 10 = 26 |
| `cat-b256` | 直接拼接 5 个向量 | 5 × 16 = 80 |

底层 MLP 的层宽为 `13 → 64 → 64 → 16`，顶层为 `26 或 80 → 64 → 32 → 1`。各层使用 ReLU，最后一层使用 Sigmoid。模型初始化种子固定为 0，`--seed` 控制输入。每个后端使用相同的权重和输入。

`DLRM.forward(dense_x, lS_o, lS_i)` 接收一个 `[256, 13]` 的 FP32 张量和两个列表。每张表对应一组 int64 起始偏移 `[256]` 和展平的索引 `[1280]`。`make_random_batch` 可生成相同格式的固定形状输入。

## 可选检查

**检查 NPU 编译结果。** [check_compile.py](check_compile.py) 使用与基准相同的后端配置，检查首次和后续两次推理的输出是否与 eager 一致。重复推理时如触发重新编译，检查会失败。可用 `--component bottom-mlp` 或 `--component dot-gather` 单独检查底层 MLP 或内积结果的下三角索引。

```bash
python -m benchmarks.dlrm.check_compile --backend pto --interaction-op dot
```

**与原始模型核对。** 将 `--original-dir` 指向含有 `dlrm_s_pytorch.py` 的原仓库目录。[verify_equivalence.py](verify_equivalence.py) 使用相同权重和输入，在 CPU 上比较 `dot`、包含自身内积的 `dot` 和 `cat` 的前向输出及参数梯度。

```bash
python -m benchmarks.dlrm.verify_equivalence --original-dir /path/to/facebookresearch/dlrm
```

## 参考

- [facebookresearch/dlrm](https://github.com/facebookresearch/dlrm) · [原始 MIT 许可证](LICENSE)
- Maxim Naumov 等，[Deep Learning Recommendation Model for Personalization and Recommendation Systems](https://arxiv.org/abs/1906.00091)，2019。
