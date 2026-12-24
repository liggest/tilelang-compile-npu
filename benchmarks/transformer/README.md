# Transformer 模块基准

[三个测例](cases.py) 覆盖 CLIP 视觉编码器层（FP32）和 Qwen3 解码器层（FP32、BF16）。使用随机权重和合成输入，无需下载权重或安装 Transformers。权重种子固定为 0，`--seed` 控制输入。每个后端先对照 NPU eager，再测量性能。

从仓库根目录加载[四后端环境](../README.md)后运行。

```bash
python -m benchmarks.run --suite transformer
python -m benchmarks.run --suite transformer --case qwen3-0_6b-prefill --trace
python -m benchmarks.run --suite transformer --case qwen3-0_6b-prefill-bf16
```

[四后端实测报告](report.md) · [算子分析表格](op_table.md) · [算子组和流水线分析](op_analysis.md)

当前环境下，Triton-Ascend 的 BF16 结果未通过零容差检查，最大绝对误差为 0.03125。包含该测例的命令会返回非零状态，其他后端的结果仍会写入报告。

## 模型来源和计算范围

### Qwen3-0.6B

[qwen3.py](qwen3.py) 按 [Qwen 官方配置](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json) 和 [Transformers 4.57.1 的 Qwen3DecoderLayer](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3/modeling_qwen3.py#L230) 实现。昇腾算子选用参考 [CANN Recipes Infer 的 Qwen](https://github.com/hicann/cann-recipes-infer/blob/master/models/qwen/models/modeling_qwen.py#L424)。

`qwen3-0_6b-prefill` 使用 FP32。`qwen3-0_6b-prefill-bf16` 将同一组权重、隐藏状态和旋转位置编码的正余弦表转为 BF16，掩码保持布尔类型。RMSNorm 内部仍以 FP32 归一化，转回 BF16 后乘权重。BF16 测例自动启用 `emulate_precision_casts`，要求输出与 NPU eager 逐元素一致。

两者输入均为 `[1, 128, 1024]` 的隐藏状态。每个 token 经过两次 RMSNorm、带 Q/K 归一化和 RoPE 的分组查询注意力、SwiGLU 前馈网络及两次残差相加。Q 有 16 个头，K/V 各 8 个头，每头 128 维，前馈层中间宽度为 3072。

按整段 prefill 计算因果注意力。预先生成各层可复用的正余弦表和下三角掩码，计时包含对 Q、K 施加旋转和注意力计算。NPU 使用 `npu_rotary_mul` 和 PyTorch SDPA，CPU 对照按头维的前后两半直接旋转。测例不包含词嵌入、KV cache 更新、单步解码或输出词表投影。

#### TileLang 的 RMSNorm + RoPE 融合

Ascend 950 推理时，[匹配规则](../../src/tilelang_compile_npu/lowering/rmsnorm_rope.py)识别直接交给默认 half 旋转的单消费者 RMSNorm。Q、K 分别生成[一个向量 kernel](../../src/tilelang_compile_npu/codegen/rmsnorm_rope.py)，投影和原生 FlashAttention 保持独立。归约、乘权重和前后半段旋转都在寄存器内完成，同一 token 的各个 head 共用正余弦表。BF16 在归一化后、乘权重后各舍入一次，旋转用两个 FP32 乘积再加减，最后转回 BF16。

支持静态连续、零偏移的输入 `[B,S,H,D]`、权重 `[D]` 和两张表 `[B,S,1,D]`，其中 `1 ≤ H ≤ 64`，`D` 为 64 或 128。四个参数均为 FP32，或均为开启 `emulate_precision_casts` 的 BF16。要求能确认 eager 对完整 head 做一次归约。交错旋转、部分旋转、额外消费者、跨投影或布局无法确认时保留原路径。可运行 `python -m pytest -q tests/test_rmsnorm_rope.py tests/test_transformer.py -k 'rmsnorm_rope or qwen3_prefill'` 验证。

**Qwen3 prefill 实测**（2026-12-24，Ascend 950PR 0 号卡，CANN 9.2.0，TileLang 0.1.16，torch / torch_npu 2.14.0）。以 `6fbba46` 为开发基线，同一进程分别关闭和开启此匹配规则。每格为融合前 → 融合后，单位 µs。独立 Q、K 使用非全一随机权重，整层使用原始测例。设备列为 20 次常规 profiler 前向的平均任务耗时之和。主机提交和同步前向单独计时，按 ABBA 顺序交替两轮，每组预热 200 ms 后采 200 次，取各组中位数的中位数。

| 后端与精度 | Q 设备 | K 设备 | 整层设备 | 整层主机提交 | 整层同步前向 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ascend FP32 | 6.63 → 3.53 | 5.81 → 2.46 | 254.36 → 246.67 | 158.12 → 134.42 | 289.82 → 277.36 |
| PTO FP32 | 6.71 → 3.46 | 5.84 → 2.48 | 254.32 → 248.37 | 163.65 → 133.12 | 292.98 → 275.64 |
| Ascend BF16 | 6.76 → 3.75 | 5.90 → 2.75 | 84.68 → 78.44 | 155.97 → 131.76 | 168.94 → 143.70 |
| PTO BF16 | 6.58 → 3.76 | 5.87 → 2.72 | 85.69 → 79.97 | 187.39 → 146.04 | 199.21 → 157.77 |

四组整层均由 17 个任务降至 15 个，未增加复制任务。Q、K 各省去一次中间写回和重读，合计减少 FP32 3 MiB、BF16 1.5 MiB 的逻辑读写。两组输入的完整输出对照 NPU eager，FP32 最大绝对误差为 `1.67e-6`，BF16 逐元素一致。第二组输入禁止重编译。

ACLGraph 回放单独测量，包含原有的两次输入复制，任务数从 19 降至 17。主机提交耗时波动较大，独立进程的同步前向有快有慢。在同一进程交替测量 24 对、每组 100 次，FP32 的配对同步耗时差中位数为 Ascend −6.85 µs、PTO −7.65 µs，BF16 为 −0.79 µs、+0.10 µs。BF16 回放未观察到稳定加速。

### CLIP ViT-B/32

[clip.py](clip.py) 按 [OpenAI CLIP ViT-B/32 配置](https://huggingface.co/openai/clip-vit-base-patch32/blob/main/config.json) 和 [Transformers 4.57.1 的 CLIPEncoderLayer](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/clip/modeling_clip.py#L375) 实现。

`clip-vit-b32` 输入为 `[1, 50, 768]` 的隐藏状态，对应 49 个图像块和一个分类 token。每层包含两次 LayerNorm、12 头自注意力、3072 维 QuickGELU 前馈网络和两次残差相加。单层计时不包含图像分块和池化。

## 可选检查

[check_compile.py](check_compile.py) 在同一张 NPU 上对照 eager 和编译结果。低精度要求逐元素一致。CLIP 默认检查 12 层，可用 `--layers 1` 改为单层。

```bash
python -m benchmarks.transformer.check_compile --model qwen3 --target ascend --dtype bfloat16
python -m benchmarks.transformer.check_compile --model clip --target pto
```

安装 `transformers==4.57.1` 后，还可用 `--model vision` 检查完整的 CLIP 视觉模型，或运行[上游模型等价性测试](../../tests/test_transformer.py)。PTO 的 FP16 矩阵乘有[已知限制](https://github.com/tile-ai/tilelang/issues/4132)，Qwen3 建议用 FP32 或 BF16。
