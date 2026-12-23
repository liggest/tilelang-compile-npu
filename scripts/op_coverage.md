# TileLang NPU 算子覆盖率

PyTorch 2.14.0+cpu · target `ascend` · `comprehensive_padding=True`

| 指标 | 覆盖项 | 总数 | 覆盖率 |
| --- | ---: | ---: | ---: |
| Loop IR 显式实现的接口 | 47 | 155 | 30.3% |
| Core ATen 仅生成 TileLang 调用的重载 | 85 | 193 | 44.0% |

每个 Core ATen 重载使用一组固定参数，以 NPU FakeTensor 离线生成源码。结果仅适用于这些样例，设备编译和数值正确性需另行验证。

## Loop IR 接口

按 Inductor 的 `OP_NAMES` 统计，多个处理器实现的同名方法只计一次。归约类型共用 `reduction` 接口，当前支持 `max`、`min`、`sum`。

| 显式实现 | 数量 | 接口 |
| --- | ---: | --- |
| TileLangOpsHandler | 25 | `abs`、`erf`、`exp`、`expm1`、`gt`、`isinf`、`isnan`、`le`、`log`、`log1p`、`logical_and`、`logical_not`、`logical_or`、`logical_xor`、`maximum`、`minimum`、`ne`、`reciprocal`、`relu`、`rsqrt`、`sigmoid`、`sqrt`、`square`、`tanh`、`truediv` |
| TileLangOpsHandler, IntegerKernel | 8 | `add`、`bitwise_and`、`bitwise_not`、`bitwise_or`、`bitwise_xor`、`mul`、`neg`、`sub` |
| IndexMapKernel | 3 | `and_`、`indirect_indexing`、`masked` |
| TileLangOpsHandler, IntegerKernel, IndexMapKernel | 2 | `constant`、`to_dtype` |
| TileLangOpsHandler, IndexMapKernel | 4 | `eq`、`ge`、`lt`、`where` |
| IntegerKernel, IndexMapKernel | 1 | `index_expr` |
| TileLangOpsHandler, IntegerKernel, IndexMapKernel, RowPhase | 2 | `load`、`store` |
| RowPhase | 2 | `reduction`、`store_reduction` |

<details>
<summary>未显式实现的接口（108）</summary>

- `acos`、`acosh`、`airy_ai`、`asin`、`asinh`、`atan`、`atan2`、`atanh`、`bessel_j0`、`bessel_j1`
- `bessel_y0`、`bessel_y1`、`bitwise_left_shift`、`bitwise_right_shift`、`bucketize`、`ceil`、`ceil_to_int`、`chebyshev_polynomial_t`、`chebyshev_polynomial_u`、`chebyshev_polynomial_v`
- `chebyshev_polynomial_w`、`check_bounds`、`copysign`、`cos`、`cosh`、`device_assert_async`、`digamma`、`div_rn`、`dot`、`erfc`
- `erfcx`、`erfinv`、`exp2`、`floor`、`floor_to_int`、`floordiv`、`fma`、`fmaximum`、`fmod`、`frexp`
- `gammainc`、`gammaincc`、`halide_clamp`、`hermite_polynomial_h`、`hermite_polynomial_he`、`hypot`、`i0`、`i0e`、`i1`、`i1e`
- `identity`、`igamma`、`igammac`、`inline_asm_elementwise`、`int_truediv`、`laguerre_polynomial_l`、`ldexp`、`legendre_polynomial_p`、`lgamma`、`load_seed`
- `log10`、`log2`、`log_ndtr`、`lshift`、`mod`、`modified_bessel_i0`、`modified_bessel_i1`、`modified_bessel_k0`、`modified_bessel_k1`、`mul_rn`
- `ndtr`、`ndtri`、`nextafter`、`or_`、`output`、`partial_accumulate`、`placeholder`、`polygamma`、`pow`、`rand`
- `rand_eager`、`randint64`、`randn`、`remainder`、`round`、`round_to_int`、`rshift`、`scaled_modified_bessel_k0`、`scaled_modified_bessel_k1`、`scan`
- `shifted_chebyshev_polynomial_t`、`shifted_chebyshev_polynomial_u`、`shifted_chebyshev_polynomial_v`、`shifted_chebyshev_polynomial_w`、`sign`、`signbit`、`sin`、`sinh`、`sort`、`spherical_bessel_j0`
- `tan`、`to_dtype_bitcast`、`trunc`、`trunc_to_int`、`truncdiv`、`value_expr`、`xor`、`zeta`

</details>

## Core ATen 重载

分母包含所有带 `torch.Tag.core` 标签的重载。只将 `tilelang` 计入覆盖项。

| 状态 | 数量 | 占比 | 含义 |
| --- | ---: | ---: | --- |
| `tilelang` | 85 | 44.0% | 仅调用 TileLang kernel |
| `external` | 20 | 10.4% | 调用外部算子 |
| `mixed` | 0 | 0.0% | 同时调用 TileLang 和外部算子 |
| `wrapper_only` | 20 | 10.4% | 仅生成 wrapper，如视图或形状查询 |
| `not_implemented` | 68 | 35.2% | 样例触发 NotImplementedError |
| `error` | 0 | 0.0% | 跟踪、lowering 或代码生成异常 |
| `unprobed` | 0 | 0.0% | 缺少样例参数 |

### 仅调用 TileLang kernel（85）

- `aten._log_softmax.default`
- `aten._native_batch_norm_legit.default`
- `aten._native_batch_norm_legit_no_training.default`
- `aten._softmax.default`
- `aten._to_copy.default`
- `aten.abs.default`
- `aten.add.Scalar`
- `aten.add.Tensor`
- `aten.addmm.default`
- `aten.amax.default`
- `aten.amin.default`
- `aten.arange.start_step`
- `aten.bitwise_and.Scalar`
- `aten.bitwise_and.Tensor`
- `aten.bitwise_not.default`
- `aten.bitwise_or.Scalar`
- `aten.bitwise_or.Tensor`
- `aten.bitwise_xor.Scalar`
- `aten.bitwise_xor.Tensor`
- `aten.bmm.default`
- `aten.clamp.default`
- `aten.clamp.Tensor`
- `aten.clone.default`
- `aten.constant_pad_nd.default`
- `aten.copy.default`
- `aten.div.Scalar`
- `aten.div.Tensor`
- `aten.elu.default`
- `aten.eq.Scalar`
- `aten.eq.Tensor`
- `aten.erf.default`
- `aten.exp.default`
- `aten.expm1.default`
- `aten.fill.Scalar`
- `aten.full.default`
- `aten.full_like.default`
- `aten.gather.default`
- `aten.ge.Scalar`
- `aten.ge.Tensor`
- `aten.gelu.default`
- `aten.gt.Scalar`
- `aten.gt.Tensor`
- `aten.hardtanh.default`
- `aten.isinf.default`
- `aten.isnan.default`
- `aten.le.Scalar`
- `aten.le.Tensor`
- `aten.leaky_relu.default`
- `aten.log.default`
- `aten.log1p.default`
- `aten.logical_and.default`
- `aten.logical_not.default`
- `aten.logical_or.default`
- `aten.logical_xor.default`
- `aten.lt.Scalar`
- `aten.lt.Tensor`
- `aten.maximum.default`
- `aten.mean.default`
- `aten.mean.dim`
- `aten.minimum.default`
- `aten.mm.default`
- `aten.mul.Scalar`
- `aten.mul.Tensor`
- `aten.native_layer_norm.default`
- `aten.ne.Scalar`
- `aten.ne.Tensor`
- `aten.neg.default`
- `aten.pow.Tensor_Scalar`
- `aten.reciprocal.default`
- `aten.relu.default`
- `aten.repeat.default`
- `aten.rsqrt.default`
- `aten.scalar_tensor.default`
- `aten.select_scatter.default`
- `aten.sigmoid.default`
- `aten.slice_scatter.default`
- `aten.sqrt.default`
- `aten.sub.Scalar`
- `aten.sub.Tensor`
- `aten.sum.dim_IntList`
- `aten.tanh.default`
- `aten.upsample_nearest2d.vec`
- `aten.var.correction`
- `aten.var.dim`
- `aten.where.self`

### 调用外部算子（20）

| 外部调用 | 数量 | ATen 重载 |
| --- | ---: | --- |
| `torch.ops.aten.index.Tensor` | 2 | `aten.index.Tensor`、`aten.index_select.default` |
| `torch.ops.aten._adaptive_avg_pool2d_backward.default` | 1 | `aten._adaptive_avg_pool2d_backward.default` |
| `torch.ops.aten._adaptive_avg_pool3d.default` | 1 | `aten._adaptive_avg_pool3d.default` |
| `torch.ops.aten._cdist_forward.default` | 1 | `aten._cdist_forward.default` |
| `torch.ops.aten._embedding_bag.default` | 1 | `aten._embedding_bag.default` |
| `torch.ops.aten._fft_c2r.default` | 1 | `aten._fft_c2r.default` |
| `torch.ops.aten._fft_r2c.default` | 1 | `aten._fft_r2c.default` |
| `torch.ops.aten._pdist_forward.default` | 1 | `aten._pdist_forward.default` |
| `torch.ops.aten.cat.default` | 1 | `aten.cat.default` |
| `torch.ops.aten.ceil.default` | 1 | `aten.ceil.default` |
| `torch.ops.aten.cumsum.default` | 1 | `aten.cumsum.default` |
| `torch.ops.aten.embedding.default` | 1 | `aten.embedding.default` |
| `torch.ops.aten.log2.default` | 1 | `aten.log2.default` |
| `torch.ops.aten.masked_scatter.default` | 1 | `aten.masked_scatter.default` |
| `torch.ops.aten.nonzero.default` | 1 | `aten.nonzero.default` |
| `torch.ops.aten.randperm.default` | 1 | `aten.randperm.default` |
| `torch.ops.aten.resize_.default` | 1 | `aten.resize_.default` |
| `torch.ops.aten.sort.stable` | 1 | `aten.sort.default` |
| `torch.ops.aten.topk.default` | 1 | `aten.topk.default` |

### 仅生成 wrapper，如视图或形状查询（20）

- `aten._local_scalar_dense.default`
- `aten.alias.default`
- `aten.as_strided.default`
- `aten.diagonal.default`
- `aten.empty.memory_format`
- `aten.empty_strided.default`
- `aten.expand.default`
- `aten.permute.default`
- `aten.select.int`
- `aten.slice.Tensor`
- `aten.split_with_sizes.default`
- `aten.squeeze.dim`
- `aten.squeeze.dims`
- `aten.sym_is_contiguous.default`
- `aten.sym_numel.default`
- `aten.sym_size.int`
- `aten.sym_storage_offset.default`
- `aten.sym_stride.int`
- `aten.unsqueeze.default`
- `aten.view.default`

### 样例触发 NotImplementedError（68）

| 原因 | 数量 | ATen 重载 |
| --- | ---: | --- |
| `TileLang unsupported index or broadcast` | 13 | `aten._adaptive_avg_pool2d.default`、`aten.adaptive_avg_pool1d.default`、`aten.avg_pool1d.default`、`aten.avg_pool2d.default`、`aten.avg_pool3d.default`、`aten.flip.default`、`aten.max_pool2d_with_indices.default`、`aten.max_pool3d_with_indices.default`、`aten.reflection_pad1d.default`、`aten.reflection_pad2d.default`、`aten.reflection_pad3d.default`、`aten.replication_pad2d.default`、`aten.replication_pad3d.default` |
| `TileLang requires an independent sum, max or min by row` | 10 | `aten.any.default`、`aten.any.dim`、`aten.any.dims`、`aten.argmax.default`、`aten.argmin.default`、`aten.max.dim`、`aten.min.dim`、`aten.native_group_norm.default`、`aten.prod.default`、`aten.prod.dim_int` |
| `TileLang integer SIMT requires functional pointwise maps` | 7 | `aten.embedding_dense_backward.default`、`aten.index_put.default`、`aten.max_pool2d_with_indices_backward.default`、`aten.scatter.src`、`aten.scatter.value`、`aten.scatter_add.default`、`aten.scatter_reduce.two` |
| `TileLang integer SIMT does not implement ops.load_seed` | 3 | `aten.native_dropout.default`、`aten.rand.default`、`aten.randn.default` |
| `TileLang SIMD does not implement ops.atan2` | 2 | `aten.atan2.default`、`aten.atan2.out` |
| `TileLang SIMD does not implement ops.div_rn` | 2 | `aten.div.Scalar_mode`、`aten.div.Tensor_mode` |
| `TileLang SIMD does not implement ops.fmod` | 2 | `aten.fmod.Scalar`、`aten.fmod.Tensor` |
| `TileLang SIMD does not implement ops.remainder` | 2 | `aten.remainder.Scalar`、`aten.remainder.Tensor` |
| `TileLang row kernel requires one reduction axis` | 2 | `aten._native_batch_norm_legit.no_stats`、`aten.convolution_backward.default` |
| `TileLang row kernel requires same-row dense accesses` | 2 | `aten.native_group_norm_backward.default`、`aten.native_layer_norm_backward.default` |
| `TileLang SIMD does not implement ops.acos` | 1 | `aten.acos.default` |
| `TileLang SIMD does not implement ops.acosh` | 1 | `aten.acosh.default` |
| `TileLang SIMD does not implement ops.asin` | 1 | `aten.asin.default` |
| `TileLang SIMD does not implement ops.asinh` | 1 | `aten.asinh.default` |
| `TileLang SIMD does not implement ops.atan` | 1 | `aten.atan.default` |
| `TileLang SIMD does not implement ops.atanh` | 1 | `aten.atanh.default` |
| `TileLang SIMD does not implement ops.check_bounds` | 1 | `aten.col2im.default` |
| `TileLang SIMD does not implement ops.cos` | 1 | `aten.cos.default` |
| `TileLang SIMD does not implement ops.cosh` | 1 | `aten.cosh.default` |
| `TileLang SIMD does not implement ops.exp2` | 1 | `aten.pow.Scalar` |
| `TileLang SIMD does not implement ops.floor` | 1 | `aten.floor.default` |
| `TileLang SIMD does not implement ops.log10` | 1 | `aten.log10.default` |
| `TileLang SIMD does not implement ops.pow` | 1 | `aten.pow.Tensor_Tensor` |
| `TileLang SIMD does not implement ops.round` | 1 | `aten.round.default` |
| `TileLang SIMD does not implement ops.sign` | 1 | `aten.sign.default` |
| `TileLang SIMD does not implement ops.sin` | 1 | `aten.sin.default` |
| `TileLang SIMD does not implement ops.sinh` | 1 | `aten.sinh.default` |
| `TileLang SIMD does not implement ops.tan` | 1 | `aten.tan.default` |
| `TileLang SIMD does not implement ops.trunc` | 1 | `aten.trunc.default` |
| `TileLang integer SIMT does not implement ops.maximum` | 1 | `aten.upsample_bilinear2d.vec` |
| `TileLang requires affine read coordinates` | 1 | `aten.avg_pool2d_backward.default` |
| `TileLang requires contiguous buffers: buf0 (2, 4, 8, 8) (256, 1, 32, 4)` | 1 | `aten.convolution.default` |
| `TileLang unsupported dtype: arg1_1 torch.float32` | 1 | `aten.grid_sampler_2d.default` |
