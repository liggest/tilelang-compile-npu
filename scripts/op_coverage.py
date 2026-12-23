"""Measure Loop IR handlers and per-overload Core ATen source generation."""

import argparse
import ast
import csv
import json
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch._inductor import config
from torch._inductor.debug import DebugContext
from torch._inductor.decomposition import select_decomp_table
from torch._inductor.fx_passes.post_grad import post_grad_passes
from torch._inductor.fx_passes.replace_random import replace_random_passes
from torch._inductor.graph import GraphLowering
from torch._inductor.ops_handler import OP_NAMES
from torch._inductor.runtime.hints import DeviceProperties
from torch._inductor.virtualized import V
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.utils import _pytree as pytree

import tilelang_compile_npu as tlcn
from tilelang_compile_npu.codegen.index_map import IndexMapKernel
from tilelang_compile_npu.codegen.integer import IntegerKernel
from tilelang_compile_npu.codegen.ops import TileLangOpsHandler
from tilelang_compile_npu.codegen.row import REDUCTIONS, RowPhase


def core_ops():
    for key in sorted(torch._C._dispatch_get_all_op_names()):
        if key.startswith("aten::"):
            name, _, overload = key.removeprefix("aten::").partition(".")
            packet = getattr(torch.ops.aten, name, None)
            op = getattr(packet, overload or "default", None)
            if op is not None and torch.Tag.core in op.tags:
                yield op


def samples():
    """One static sample per overload. Tensor leaves become separate graph inputs."""

    def tensor(*shape, dtype=torch.float32):
        return torch.empty(shape, device="meta", dtype=dtype)

    x = tensor(8, 64)
    mask = tensor(8, 64, dtype=torch.bool)
    index = tensor(8, 64, dtype=torch.int64)
    ids = tensor(8, dtype=torch.int64)
    vector = tensor(64)
    image = tensor(2, 4, 8, 8)
    volume = tensor(2, 4, 8, 8, 8)
    line = tensor(2, 4, 8)
    pooled = tensor(2, 4, 4, 4)
    pair = [2, 2]
    ones = [1, 1]
    zeros = [0, 0]
    weight = tensor(4, 4, 3, 3)
    channel = tensor(4)
    conv = (ones, ones, ones, False, zeros, 1)
    eps = 1e-5
    outputs = [True] * 3
    stats = tensor(8, 1)
    group = tensor(2, 2)
    matrix = tensor(32, 64, dtype=torch.bfloat16)
    rhs = tensor(64, 64, dtype=torch.bfloat16)
    args = {
        "_adaptive_avg_pool2d": (image, [4, 4]),
        "_adaptive_avg_pool2d_backward": (pooled, image),
        "_adaptive_avg_pool3d": (volume, [4] * 3),
        "_cdist_forward": (x, x, 2.0, 0),
        "_embedding_bag": (x, ids, tensor(4, dtype=torch.int64)),
        "_fft_c2r": (tensor(8, 33, dtype=torch.complex64), [1], 0, 64),
        "_fft_r2c": (x, [1], 0, True),
        "_local_scalar_dense": (tensor(),),
        "_native_batch_norm_legit": (
            image,
            channel,
            channel,
            channel,
            channel,
            False,
            0.1,
            eps,
        ),
        "_native_batch_norm_legit.no_stats": (image, channel, channel, True, 0.1, eps),
        "_native_batch_norm_legit_no_training": (
            image,
            channel,
            channel,
            channel,
            channel,
            0.1,
            eps,
        ),
        "_softmax": (x, -1, False),
        "_log_softmax": (x, -1, False),
        "adaptive_avg_pool1d": (line, [4]),
        "addmm": (tensor(64, dtype=torch.bfloat16), matrix, rhs),
        "arange.start_step": (0, 64, 1),
        "as_strided": (x, [64, 8], [1, 64]),
        "avg_pool1d": (line, [2]),
        "avg_pool2d": (image, pair),
        "avg_pool2d_backward": (pooled, image, pair, pair, zeros, False, True, None),
        "avg_pool3d": (volume, [2] * 3),
        "bmm": (tensor(2, 8, 64), tensor(2, 64, 32)),
        "cat": ([x, x], 1),
        "clamp": (x, -1.0, 1.0),
        "clamp.Tensor": (x, x, x),
        "col2im": (tensor(2, 16, 16), [8, 8], pair, ones, zeros, pair),
        "constant_pad_nd": (x, ones),
        "convolution": (image, weight, None, *conv),
        "convolution_backward": (image, image, weight, [4], *conv, outputs),
        "embedding": (x, ids),
        "embedding_dense_backward": (x, ids, 8, -1, False),
        "empty.memory_format": ([8, 64],),
        "empty_strided": ([8, 64], [64, 1]),
        "expand": (vector, [8, 64]),
        "flip": (x, [-1]),
        "full": ([8, 64], 2.0),
        "gather": (x, 1, index),
        "grid_sampler_2d": (image, tensor(2, 4, 4, 2), 0, 0, False),
        "index.Tensor": (x, [ids]),
        "index_put": (x, [ids], x),
        "index_select": (x, 0, ids),
        "masked_scatter": (x, mask, x),
        "max_pool2d_with_indices": (image, pair),
        "max_pool2d_with_indices_backward": (
            pooled,
            image,
            pair,
            pair,
            zeros,
            ones,
            False,
            tensor(2, 4, 4, 4, dtype=torch.int64),
        ),
        "max_pool3d_with_indices": (volume, [2] * 3),
        "mm": (matrix, rhs),
        "native_dropout": (x, 0.25, True),
        "native_group_norm": (image, channel, channel, 2, 4, 64, 2, eps),
        "native_group_norm_backward": (
            image,
            image,
            group,
            group,
            channel,
            2,
            4,
            64,
            2,
            outputs,
        ),
        "native_layer_norm": (x, [64], vector, vector, eps),
        "native_layer_norm_backward": (
            x,
            x,
            [64],
            stats,
            stats,
            vector,
            vector,
            outputs,
        ),
        "nonzero": (mask,),
        "permute": (x, [1, 0]),
        "pow.Scalar": (2.0, x),
        "rand": ([8, 64],),
        "randn": ([8, 64],),
        "randperm": (64,),
        "reflection_pad1d": (line, ones),
        "reflection_pad2d": (image, [1] * 4),
        "reflection_pad3d": (volume, [1] * 6),
        "repeat": (x, [2, 1]),
        "replication_pad2d": (image, [1] * 4),
        "replication_pad3d": (volume, [1] * 6),
        "resize_": (x, [4, 128]),
        "scalar_tensor": (2.0,),
        "scatter.src": (x, 1, index, x),
        "scatter.value": (x, 1, index, 2.0),
        "scatter_add": (x, 1, index, x),
        "scatter_reduce.two": (x, 1, index, x, "sum"),
        "select.int": (x, 0, 1),
        "select_scatter": (x, vector, 0, 1),
        "slice.Tensor": (x, 1, 2, 16),
        "slice_scatter": (x, tensor(8, 14), 1, 2, 16),
        "split_with_sizes": (x, [32, 32], 1),
        "squeeze.dim": (tensor(1, 64), 0),
        "squeeze.dims": (tensor(1, 64), [0]),
        "topk": (x, 3),
        "upsample_bilinear2d.vec": (image, [16, 16], False, None),
        "upsample_nearest2d.vec": (image, [16, 16], None),
        "view": (x, [4, 128]),
        "where.self": (mask, x, x),
    }
    list_dims = "amax amin any.dims mean.dim sum.dim_IntList var.correction var.dim"
    for name in list_dims.split():
        args[name] = (x, [-1])
    single_dim = (
        "any.dim argmax argmin cumsum max.dim min.dim prod.dim_int "
        "sym_size.int sym_stride.int unsqueeze"
    )
    for name in single_dim.split():
        args[name] = (x, -1)
    kwargs = {
        "atan2.out": {"out": x},
        "_to_copy": {"dtype": torch.bfloat16},
        "div.Scalar_mode": {"rounding_mode": "floor"},
        "div.Tensor_mode": {"rounding_mode": "floor"},
    }
    for op in core_ops():
        key = str(op).removeprefix("aten.").removesuffix(".default")
        options = kwargs.get(key, {}).copy()
        params = op._schema.arguments
        if any(arg.name == "device" for arg in params):
            options["device"] = torch.device("npu:0")
        if key in args:
            values = args[key]
        else:
            # Remaining scalar and tensor arithmetic overloads.
            operand = index if key.startswith("bitwise_") else x
            inputs = {"Tensor": operand, "number": 2}
            required = [
                arg
                for arg in params
                if not arg.kwarg_only and not arg.has_default_value()
            ]
            if any(str(arg.type) not in inputs for arg in required):
                yield op, None, {}
                continue
            values = tuple(inputs[str(arg.type)] for arg in required)
        yield op, values, options


@contextmanager
def offline(target):
    tlcn.install()
    from torch_npu.npu import _backends
    from torch_npu.utils._dynamo import _NpuBackendScope
    from torch_npu.utils._dynamo_device import NpuInterface

    props = SimpleNamespace(name="Ascend950DT", cube_core_num=28, vector_core_num=56)
    device = DeviceProperties(type="npu", index=0, multi_processor_count=56, cc=260)
    with (
        patch.object(
            torch.npu, "_lazy_init", side_effect=RuntimeError("NPU init requested")
        ),
        patch.object(torch.npu, "current_device", return_value=0),
        patch.object(torch.npu, "get_device_properties", return_value=props),
        patch.object(NpuInterface, "current_device", return_value=0),
        patch.object(NpuInterface.Worker, "get_device_properties", return_value=props),
        patch.object(_backends, "get_soc_version", return_value=260),
        patch.object(DeviceProperties, "create", return_value=device),
        _NpuBackendScope("tilelang"),
        config.patch(tilelang_options={"target": target}, cpp_wrapper=False),
        torch.inference_mode(),
    ):
        yield


def classify(wrapper):
    calls = [
        ast.unparse(node.func)
        for node in ast.walk(ast.parse(wrapper))
        if isinstance(node, ast.Call)
    ]
    external = sorted(
        {
            name
            for name in calls
            if name.startswith(("torch.ops.", "extern_kernels.", "aten."))
        }
    )
    tilelang = any(
        name.startswith("tl_") and name.endswith("_kernel") for name in calls
    )
    if external:
        return ("mixed" if tilelang else "external"), ", ".join(external)
    return ("tilelang" if tilelang else "wrapper_only"), ""


def probe(op, args, kwargs):
    # Static inputs can still produce data-dependent scalars and output sizes.
    shape_env = ShapeEnv(allow_scalar_outputs=True, allow_dynamic_output_shape_ops=True)
    mode = FakeTensorMode(shape_env=shape_env, static_shapes=True)
    leaves, spec = pytree.tree_flatten((args, kwargs))
    tensors = [
        FakeTensor(mode, torch.empty_like(item), torch.device("npu:0"))
        for item in leaves
        if isinstance(item, torch.Tensor)
    ]

    def invoke(*inputs):
        it = iter(inputs)
        values = [
            next(it) if isinstance(item, torch.Tensor) else item for item in leaves
        ]
        positional, options = pytree.tree_unflatten(values, spec)
        return op(*positional, **options)

    with DebugContext(), mode, V.set_fake_mode(mode):
        # Inductor expects functional forms for out= overloads. Preserve direct
        # lowering for in-place ops that can change input metadata.
        has_out = any(arg.is_out for arg in op._schema.arguments)
        fn = torch.func.functionalize(invoke) if has_out else invoke
        gm = make_fx(
            fn, decomposition_table=select_decomp_table(), tracing_mode="fake"
        )(*tensors)
        if not config.fallback_random:
            replace_random_passes(gm)
        post_grad_passes(gm, is_inference=True)
        graph = GraphLowering(gm, tensors, shape_env=shape_env, is_inference=True)
        with V.set_graph_handler(graph):
            graph.run(*tensors)
            wrapper, _ = graph.codegen()
        return classify(wrapper.value)


STATUS_LABELS = {
    "tilelang": "仅调用 TileLang kernel",
    "external": "调用外部算子",
    "mixed": "同时调用 TileLang 和外部算子",
    "wrapper_only": "仅生成 wrapper，如视图或形状查询",
    "not_implemented": "样例触发 NotImplementedError",
    "error": "跟踪、lowering 或代码生成异常",
    "unprobed": "缺少样例参数",
}


def code_list(names):
    return "、".join(f"`{name}`" for name in names)


def render_report(summary, loop, results):
    counts = summary["core_status"]
    total = summary["core_total"]
    native = counts.get("tilelang", 0)
    implemented = summary["loop_implemented"]
    methods = summary["loop_total"]
    lines = [
        "# TileLang NPU 算子覆盖率",
        "",
        f"PyTorch {summary['torch']} · target `{summary['target']}` · "
        f"`comprehensive_padding={summary['comprehensive_padding']}`",
        "",
        "| 指标 | 覆盖项 | 总数 | 覆盖率 |",
        "| --- | ---: | ---: | ---: |",
        f"| Loop IR 显式实现的接口 | {implemented} | {methods} | {implemented / methods:.1%} |",
        f"| Core ATen 仅生成 TileLang 调用的重载 | {native} | {total} | {native / total:.1%} |",
        "",
        "每个 Core ATen 重载使用一组固定参数，以 NPU FakeTensor 离线生成源码。"
        "结果仅适用于这些样例，设备编译和数值正确性需另行验证。",
        "",
        "## Loop IR 接口",
        "",
        "按 Inductor 的 `OP_NAMES` 统计，多个处理器实现的同名方法只计一次。"
        f"归约类型共用 `reduction` 接口，当前支持 {code_list(summary['reduction_types'])}。",
        "",
        "| 显式实现 | 数量 | 接口 |",
        "| --- | ---: | --- |",
    ]
    by_handler = defaultdict(list)
    for name, handler in loop.items():
        by_handler[handler].append(name)
    missing = by_handler.pop("", [])
    for handler, names in by_handler.items():
        lines.append(f"| {handler} | {len(names)} | {code_list(names)} |")
    if missing:
        lines.extend(
            [
                "",
                "<details>",
                f"<summary>未显式实现的接口（{len(missing)}）</summary>",
                "",
            ]
        )
        for start in range(0, len(missing), 10):
            lines.append(f"- {code_list(missing[start : start + 10])}")
        lines.extend(["", "</details>"])

    lines.extend(
        [
            "",
            "## Core ATen 重载",
            "",
            "分母包含所有带 `torch.Tag.core` 标签的重载。只将 `tilelang` 计入覆盖项。",
            "",
            "| 状态 | 数量 | 占比 | 含义 |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    for status, label in STATUS_LABELS.items():
        count = counts.get(status, 0)
        lines.append(f"| `{status}` | {count} | {count / total:.1%} | {label} |")

    for status, label in STATUS_LABELS.items():
        if not counts.get(status):
            continue
        lines.extend(["", f"### {label}（{counts[status]}）", ""])
        groups = defaultdict(list)
        for op, result, detail, _ in results:
            if result != status:
                continue
            # Keep symbolic index expressions and full lowering arguments in core.tsv.
            if detail.startswith("TileLang unsupported index or broadcast:"):
                detail = "TileLang unsupported index or broadcast"
            if status == "error":
                detail = detail.partition(" target: ")[0]
            groups[detail].append(op)
        if not any(groups):
            lines.extend(f"- `{op}`" for op in groups[""])
            continue
        heading = "外部调用" if status in ("external", "mixed") else "原因"
        lines.extend([f"| {heading} | 数量 | ATen 重载 |", "| --- | ---: | --- |"])
        for detail, ops in sorted(
            groups.items(), key=lambda item: (-len(item[1]), item[0])
        ):
            reason = detail.replace("|", r"\|").replace("`", "'")
            lines.append(f"| `{reason}` | {len(ops)} | {code_list(ops)} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=["ascend", "pto"], default="ascend")
    parser.add_argument("--output-dir", type=Path, required=True)
    options = parser.parse_args()
    loop = {}
    for name in sorted(OP_NAMES):
        handlers = [
            cls.__name__
            for cls in (TileLangOpsHandler, IntegerKernel, IndexMapKernel, RowPhase)
            if name in vars(cls)
        ]
        loop[name] = ", ".join(handlers)
    results = []
    with offline(options.target):
        print(
            f"torch={torch.__version__} target={options.target} comprehensive_padding={config.comprehensive_padding}"
        )
        for op, args, kwargs in samples():
            if args is None:
                status, detail = "unprobed", ""
            else:
                try:
                    status, detail = probe(op, args, kwargs)
                except NotImplementedError as exc:
                    status, detail = "not_implemented", str(exc)
                except Exception as exc:
                    status, detail = "error", f"{type(exc).__name__}: {exc}"
            results.append(
                (str(op), status, " ".join(detail.split())[:350], str((args, kwargs)))
            )
    options.output_dir.mkdir(parents=True, exist_ok=True)
    with (options.output_dir / "loop.tsv").open("w") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["method", "explicit_handlers"])
        writer.writerows(loop.items())
    with (options.output_dir / "core.tsv").open("w") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["overload", "status", "detail", "sample"])
        writer.writerows(results)
    counts = Counter(row[1] for row in results)
    implemented = sum(bool(value) for value in loop.values())
    print(
        f"Loop IR handlers {implemented}/{len(loop)} ({implemented / len(loop):.1%}), reductions {sorted(REDUCTIONS)}"
    )
    print(
        f"Core ATen TileLang-only {counts['tilelang']}/{len(results)} ({counts['tilelang'] / len(results):.1%})"
    )
    print(dict(sorted(counts.items())))
    summary = {
        "torch": torch.__version__,
        "target": options.target,
        "comprehensive_padding": config.comprehensive_padding,
        "loop_implemented": implemented,
        "loop_total": len(loop),
        "reduction_types": sorted(REDUCTIONS),
        "core_total": len(results),
        "core_status": dict(sorted(counts.items())),
    }
    (options.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    report = options.output_dir / "report.md"
    report.write_text(render_report(summary, loop, results))
    print(f"Report saved in {report}")


if __name__ == "__main__":
    main()
