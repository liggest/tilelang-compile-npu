# Transformer 模块基准

[三个测例](cases.py) 覆盖 CLIP 视觉编码器层（FP32）和 Qwen3 解码器层（FP32、BF16）。使用随机权重和合成输入，无需下载权重或安装 Transformers。权重种子固定为 0，`--seed` 控制输入。每个后端先对照 NPU eager，再测量性能。

从仓库根目录加载[四后端环境](../README.md)后运行。

```bash
python -m benchmarks.run --suite transformer
python -m benchmarks.run --suite transformer --op-analysis
python -m benchmarks.run --suite transformer --aclgraph --op-analysis
python -m benchmarks.run --suite transformer --case qwen3-0_6b-prefill --trace
python -m benchmarks.run --suite transformer --case qwen3-0_6b-prefill-bf16
```

- 常规模式的[性能报告](report.md)、[算子表格](op_table.md)和[算子组与流水线分析](op_analysis.md)
- ACLGraph 的[性能报告](report_npugraph.md)、[算子表格](op_table_npugraph.md)和[算子组与流水线分析](op_analysis_npugraph.md)

如果某个后端录图或精度校验失败，命令会返回非零状态，报告仍会保留其他后端的结果。

## 模型来源和计算范围

### Qwen3-0.6B

[qwen3.py](qwen3.py) 按 [Qwen 官方配置](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json) 和 [Transformers 4.57.1 的 Qwen3DecoderLayer](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3/modeling_qwen3.py#L230) 实现。昇腾算子选用参考 [CANN Recipes Infer 的 Qwen](https://github.com/hicann/cann-recipes-infer/blob/master/models/qwen/models/modeling_qwen.py#L424)。

`qwen3-0_6b-prefill` 使用 FP32。`qwen3-0_6b-prefill-bf16` 将同一组权重、隐藏状态和旋转位置编码的正余弦表转为 BF16，掩码保持布尔类型。RMSNorm 内部仍以 FP32 归一化，转回 BF16 后乘权重。BF16 测例自动启用 `emulate_precision_casts`，要求输出与 NPU eager 逐元素一致。

两者输入均为 `[1, 128, 1024]` 的隐藏状态。每个 token 经过两次 RMSNorm、带 Q/K 归一化和 RoPE 的分组查询注意力、SwiGLU 前馈网络及两次残差相加。Q 有 16 个头，K/V 各 8 个头，每头 128 维，前馈层中间宽度为 3072。

按整段 prefill 计算因果注意力。预先生成各层可复用的正余弦表和下三角掩码，计时包含对 Q、K 施加旋转和注意力计算。NPU 使用 `npu_rotary_mul` 和 PyTorch SDPA，CPU 对照按头维的前后两半直接旋转。测例不包含词嵌入、KV cache 更新、单步解码或输出词表投影。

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
