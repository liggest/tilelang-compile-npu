# 样例

按[项目安装说明](../README.md#安装)准备环境后，从仓库根目录运行以下命令。

## 最小 add

[minimal_add.py](minimal_add.py) 展示后端注册、`torch.compile` 调用和结果检查：

```bash
python examples/minimal_add.py --target ascend --numel 1024
python examples/minimal_add.py --target pto --numel 1025
```

`--target` 默认为 `ascend`，可改为 `pto`；`--numel` 是输入长度，也支持不足一个 tile 的尾块。

## 组合计算与广播

[pointwise.py](pointwise.py) 计算 `relu((a - b) * scale + bias + 0.125)`。输入形状为 `[2, 3, width]`，bias 为 `[width]`，scale 是零维 Tensor：

```bash
python examples/pointwise.py --target ascend --width 65
python examples/pointwise.py --target pto --width 1024
```

`--width` 为正整数。两个样例都会与 PyTorch 直接执行的结果比较，成功时打印 `PASS`。

## 检查编译工具链

[check_kernels.py](check_kernels.py) 直接编译并调用手写 add kernel，适合单独检查 TileLang 或 Triton 的安装：

```bash
python examples/check_kernels.py \
  --backend tilelang --target ascend --output-dir tmp/kernels/ascend
python examples/check_kernels.py \
  --backend tilelang --target pto --output-dir tmp/kernels/pto
```

结果保存在 `--output-dir`，TileLang 模式还会保存前端和设备源码。这个检查直接调用 kernel；前两个样例则经过完整的 `torch.compile` 流程。

安装 Triton-Ascend 后，可以运行：

```bash
bash scripts/with_triton_compiler.sh python examples/check_kernels.py \
  --backend triton --output-dir tmp/kernels/triton
```

同时安装 Triton 的环境需要使用 [C++20 启动脚本](../scripts/README.md#triton-对照环境)；运行前面的 TileLang 样例时也可加上相同前缀。
