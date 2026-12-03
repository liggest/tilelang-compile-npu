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

[rowwise.py](rowwise.py) 对连续二维 Tensor 按行计算。求和返回 FP32，RMSNorm 和 softmax 用 FP32 做中间计算并转回输入 dtype。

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
```

使用 TileLang 0.1.16 时，FP16 示例请选择 `ascend`。该版本的 `pto` 在编译 FP32 累加器到 FP16 输出的 L0C→GM 直接写回时失败。见 [TileLang #4132](https://github.com/tile-ai/tilelang/issues/4132)。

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
