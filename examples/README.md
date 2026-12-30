# 样例

按[项目安装说明](../README.md#安装)准备环境后，从仓库根目录运行以下命令。这些样例都使用 `torch.compile` 编译模型，与 PyTorch 参考结果对照，成功时打印 `PASS`。排查报错或查看生成的代码，见[调试样例](../docs/DEBUG.md)。

## 最小 add

[minimal_add.py](minimal_add.py) 展示后端注册、`torch.compile` 调用和结果检查。

```bash
python examples/minimal_add.py --target ascend --numel 1024
python examples/minimal_add.py --target pto --numel 1025
```

`--target` 默认为 `ascend`，也可选 `pto`。`--numel` 是输入长度，也支持不足一个 tile 的尾块。

## 逐元素计算、广播和掩码

[pointwise.py](pointwise.py) 的 `affine` 用例计算 `relu((a - b) * scale + bias + 0.125)`，将标量 `scale` 和长度为 `width` 的偏置广播到形状为 `[2, 3, width]` 的输入上。`silu` 演示 SiLU 激活函数，`quick-gelu` 计算 `x * sigmoid(1.702 * x)`，`masked-sqrt` 对掩码选中的非负有限值求平方根，并返回有效位置的掩码。

`fake-quant` 模拟步长为 1/32 的对称 int8 量化和反量化，按最近偶数舍入并裁剪到 [-127, 127]，输出仍为浮点数。`wrap-phase` 同时计算角度的 `fmod` 和 `remainder`。例如对 −45° 除以 360 求余，前者得到 −45°，后者得到 315°。

`flatten` 和 `flatten-only` 都给二维输入加上列偏置，展平后再与一维缩放向量逐元素相乘。`flatten` 同时返回加偏置后的二维张量和最终的一维结果，`flatten-only` 只返回一维结果。

```bash
python examples/pointwise.py --op affine --target ascend --width 65
python examples/pointwise.py --op silu --target pto --width 1024
python examples/pointwise.py --op quick-gelu --target pto --dtype bfloat16 --width 3072
python examples/pointwise.py --op masked-sqrt --target ascend
python examples/pointwise.py --op fake-quant --width 1025 --dtype float16 --target ascend
python examples/pointwise.py --op wrap-phase --width 65 --target pto
python examples/pointwise.py --op flatten --width 129 --target ascend
python examples/pointwise.py --op flatten-only --width 129 --target ascend
```

`--width` 为正整数。所有逐元素示例均可通过 `--dtype float32|float16|bfloat16` 指定浮点输入类型，布尔掩码保持不变。低精度时保留逐算子舍入，与 NPU eager 对照。

## 整数、掩码与间接读取

[mixed_type.py](mixed_type.py) 包含两个示例。`unpack_scores` 从 int32 数据中移位提取字段，整除得到分组，再用布尔条件选择浮点 `expm1` 结果。`gather_gelu` 用 int64 列号和输入生成索引，按行读取并填充两侧，最后执行默认 GELU。两个示例都使用非对齐的行宽，便于检查尾块。

```bash
python examples/mixed_type.py --target ascend
python examples/mixed_type.py --target pto
```

## 按行计算

[rowwise.py](rowwise.py) 将输入的最后一维视为一行，各行独立计算。`sum` 和 `amin` 分别求每行的和与最小值，`rmsnorm`、`layer-norm`、`softmax` 和 `log-softmax` 保留每行的长度。`softmax-stats` 还会返回每行的最大值和归一化分母。

`top1` 模拟从每行 logits 选取最高分及对应的 int64 索引。示例在首列和尾列设置并列最大值，检查是否返回最早的索引。`has-outlier` 检查每行是否出现绝对值超过 6 的激活，交替包含无越界值和仅尾列越界的行。

`group-amax` 的输入形状为 `[rows, 2, width]`。每个 token 的两组数据共用一个缩放值，每组独立加权、缩放，再求绝对值的最大值。

```bash
python examples/rowwise.py --op sum --width 129 --target ascend
python examples/rowwise.py --op amin --width 3 --target ascend
python examples/rowwise.py --op top1 --rows 96 --width 4097 --target ascend
python examples/rowwise.py --op has-outlier --width 129 --dtype bfloat16 --target pto
python examples/rowwise.py --op group-amax --width 32 --target ascend
python examples/rowwise.py --op rmsnorm --rows 2048 --width 128 --dtype bfloat16 --target pto
python examples/rowwise.py --op layer-norm --width 768 --dtype bfloat16 --target ascend
python examples/rowwise.py --op softmax --rows 1 --dtype float16 --target ascend
python examples/rowwise.py --op softmax-stats --width 32769 --target ascend
python examples/rowwise.py --op log-softmax --target pto
```

`--rows` 指定行数，在 `group-amax` 中指定 token 数。`--width` 指定行宽，通常为 2 至 4096。输入类型可选 `float32`、`float16` 和 `bfloat16`，其中 `group-amax` 仅支持 `float32`。FP32 的 `sum`、`amin`、`top1`、`has-outlier`、`softmax` 和 `softmax-stats` 还支持更宽的行。超宽或跨核分区的 `top1` 可能调用原生算子以保留零的符号。

## 转置与合并注意力头

[transpose.py](transpose.py) 的 `transpose` 交换三维张量的前两维，将 `[8, 128, 64]` 转为 `[128, 8, 64]`。`merge-heads` 先交换注意力头和 token 所在的维度，再合并最后两维，将 `[2, 8, 128, 64]` 转为 `[2, 128, 512]`。两者都返回连续的 BF16 张量，`--head-dim` 指定输入的末维长度，默认值为 64。

```bash
python examples/transpose.py --op transpose --target ascend
python examples/transpose.py --op merge-heads --head-dim 64 --target pto
```

## Cube 矩阵乘

[matmul.py](matmul.py) 默认编译 `torch.mm(x, weight.t())`，输入与权重分别为 `[8, K]` 和 `[32, K]`。`--op bmm` 增加大小为 3 的批次维，相乘前转置权重的末两维。两者均可用 `--k` 指定非对齐的 K，默认值分别为 64 和 63。

```bash
python examples/matmul.py --target ascend
python examples/matmul.py --target pto --dtype bfloat16 --k 257
python examples/matmul.py --op bmm --target ascend
python examples/matmul.py --op bmm --target pto --dtype float32
```

使用 TileLang 0.1.16 时，`matmul.py` 的 FP16 用例请选择 `ascend`。该版本的 `pto` 在编译 FP32 累加器到 FP16 输出的 L0C→GM 直接写回时失败。见 [TileLang #4132](https://github.com/tile-ai/tilelang/issues/4132)。

## Cube 与 Vector 融合

[matmul_fusion.py](matmul_fusion.py) 展示如何把矩阵乘前后的逐元素运算融合成一个 Cube–Vector kernel。

| 用例 | `M × N × K` | 融合内容 |
| --- | --- | --- |
| `bias-relu` | `32 × 32 × 96` | 先做矩阵乘，再加 `[32]` bias 并做 ReLU |
| `scaled` | `48 × 48 × 96` | 用两个 `[96]` 向量分别缩放激活和权重，再做矩阵乘 |
| `scaled-residual-relu` | `64 × 64 × 96` | 缩放右侧权重，做矩阵乘，再乘 `[64, 1]` 行缩放、加 `[64, 64]` 残差并做 ReLU |
| `addmm` | `13 × 64 × 64` | 用 `torch.addmm` 计算 `0.3 * (x @ weight.T) + 0.7 * bias`，bias 形状为 `[64]` |

```bash
python examples/matmul_fusion.py --op bias-relu --target ascend
python examples/matmul_fusion.py --op scaled --target pto
python examples/matmul_fusion.py --op scaled-residual-relu --target pto
python examples/matmul_fusion.py --op addmm --target pto
```

默认运行 `bias-relu`，使用 BF16。四个用例都可切换 target。TileLang 0.1.16 上，`scaled` 的 FP16 用例请选择 `ascend`，原因同上文的矩阵乘写回。

## 水平融合

[horizontal_fusion.py](horizontal_fusion.py) 展示如何将共享同一输入、彼此独立的计算分支融合到一个 kernel 中。

- `affine` 一路加偏置后做 ReLU，另一路乘权重后求平方，同时返回两路的中间值和最终结果。
- `row-stats` 对方阵的每一行计算三个值，分别是加偏置后的和、缩放后的最大值和原始数据的最小值。
- `weighted-stats` 一路计算 `relu(x * weight)`，另一路计算 `(x + bias).sum(-1)`。

```bash
python examples/horizontal_fusion.py --op affine --target ascend
python examples/horizontal_fusion.py --op row-stats --width 129 --target pto
python examples/horizontal_fusion.py --op weighted-stats --width 128 --target ascend
```

## EmbeddingBag

[embedding_bag.py](embedding_bag.py) 默认用 FP32 表做无加权 `sum`，也可选择 `mean` 和 FP16、BF16 表。两个模式都用 FP32 累加，空袋返回零。示例覆盖重复索引，第二次调用改变 `indices` 和 `offsets` 的值并禁止重新编译。两次都与 NPU eager 结果对照。

```bash
python examples/embedding_bag.py --target ascend
python examples/embedding_bag.py --target ascend --mode mean --dtype float16 --width 13
python examples/embedding_bag.py --target pto --mode sum --dtype bfloat16 --width 65
```

## 线性层与缩放

[linear.py](linear.py) 展示 [deepseek-v41-mini-repro](https://github.com/erhsh/deepseek-v41-mini-repro) 中的两个线性层子图。

- `rms-scaled-linear` 先用二维权重把每行从 256 维投影到 24 维，再除以对应输入行的 RMS。
- `fp8-linear` 将非均匀 E8M0 scale 应用到 FP8 权重的各个 `32×32` 块。解码后的权重用于 FP32 矩阵乘，输出为 BF16。

```bash
python examples/linear.py --op rms-scaled-linear --target pto
python examples/linear.py --op fp8-linear --target pto
```

## ACLGraph 和 custom op

在 `torch.compile` 的 `options` 中加入 `"tilelang_npugraph_ex": True`，或设置 `TLCN_NPUGRAPH_EX=1`，即可为 TileLang 后端开启 ACLGraph 回放。

[aclgraph.py](aclgraph.py) 默认将自定义正弦算子与前后的计算一起回放。加上 `--split` 后，正弦算子在图外执行，前后两段分别回放。

```bash
python examples/aclgraph.py --target ascend
python examples/aclgraph.py --target pto --split
```

回放可能复用输出存储。如需保留上一轮结果，请在下次调用前执行 `saved = output.clone()`。
