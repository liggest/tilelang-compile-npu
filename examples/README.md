# 样例

准备环境后，从仓库根目录运行以下命令。通过 `torch.compile` 运行的样例都会比较 PyTorch 参考结果，成功时打印 `PASS`。[项目安装说明](../README.md#安装)

## 最小 add

[minimal_add.py](minimal_add.py) 展示后端注册、`torch.compile` 调用和结果检查。

```bash
python examples/minimal_add.py --target ascend --numel 1024
python examples/minimal_add.py --target pto --numel 1025
```

`--target` 默认为 `ascend`，也可选 `pto`。`--numel` 是输入长度，也支持不足一个 tile 的尾块。

## 组合计算与广播

[pointwise.py](pointwise.py) 计算 `relu((a - b) * scale + bias + 0.125)`。输入形状为 `[2, 3, width]`，bias 为 `[width]`，scale 是零维 Tensor。

```bash
python examples/pointwise.py --target ascend --width 65
python examples/pointwise.py --target pto --width 1024
```

`--width` 为正整数。

## 末轴求和、RMSNorm 和稳定 softmax

[rowwise.py](rowwise.py) 对连续二维 Tensor 按行计算。RMSNorm 把输入按行归一化，再逐列乘一维权重，整段由一个 Vector kernel 完成。求和返回 FP32，RMSNorm 和 softmax 用 FP32 做中间计算并转回输入 dtype。

```bash
python examples/rowwise.py --op sum --target ascend --width 129
python examples/rowwise.py --op rmsnorm --target pto --dtype bfloat16
python examples/rowwise.py --op softmax --target ascend --dtype float16 --rows 1
```

三个用例都可切换 target，输入 dtype 可选 `float32`、`float16` 和 `bfloat16`。`--width` 支持 2 至 256。

## Cube 矩阵乘

[matmul.py](matmul.py) 编译 `torch.mm(x, weight.t())`。输入与权重的形状分别为 `[8, 64]` 和 `[32, 64]`。

```bash
python examples/matmul.py --target ascend
python examples/matmul.py --target pto --dtype bfloat16
python examples/matmul.py --target pto --dtype float32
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

## 分组归约与线性层

[reductions_and_linear.py](reductions_and_linear.py) 提供几个来自 [deepseek-v41-mini-repro](https://github.com/erhsh/deepseek-v41-mini-repro) 模型的例子。

- `group-amax` 对 `[13, 2, 32]` 的 FP32 激活乘非均匀权重 `[2, 32]` 和逐 token 缩放 `[13, 1, 1]`。每个 token 的两组共用一个缩放值，各自归约 32 个元素的绝对值最大值，得到 `[13, 2, 1]`。整段是一个 Vector kernel。
- `rms-scaled-linear` 用二维权重把每行从 256 维投影到 24 维，再除以对应输入行的 RMS。输入转换和行平方和由一个 Vector kernel 执行，中间调用 FP32 矩阵乘，最后由另一个 Vector kernel 缩放。
- `fp8-linear` 将非均匀 E8M0 scale 应用到 FP8 权重的各个 `32×32` 块。解码后的权重用于 FP32 矩阵乘，输出为 BF16。

```bash
python examples/reductions_and_linear.py --op group-amax --target ascend
python examples/reductions_and_linear.py --op rms-scaled-linear --target pto
python examples/reductions_and_linear.py --op fp8-linear --target pto
```

三个用例都可切换 target。给上述命令加上 `TORCH_LOGS=output_code` 可以查看生成的代码，矩阵乘融合例子的 TileLang 源码中会出现 `T.MixedKernel`。

## 检查编译工具链

[check_kernels.py](check_kernels.py) 直接编译并调用手写 add kernel，适合单独检查 TileLang 或 Triton 的安装。

```bash
python examples/check_kernels.py \
  --backend tilelang --target ascend --output-dir tmp/kernels/ascend
python examples/check_kernels.py \
  --backend tilelang --target pto --output-dir tmp/kernels/pto
```

结果保存在 `--output-dir`，TileLang 模式还会保存前端和设备源码。

安装 Triton-Ascend 后，可以运行：

```bash
bash scripts/with_triton_compiler.sh python examples/check_kernels.py \
  --backend triton --output-dir tmp/kernels/triton
```

同时安装 Triton 的环境需要使用 [C++20 启动脚本](../scripts/README.md#triton-对照环境)；运行前面的 TileLang 样例时也可加上相同前缀。
