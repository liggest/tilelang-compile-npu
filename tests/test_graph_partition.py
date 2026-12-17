"""NPU capture, partition boundaries and replay with changing input storage."""

import pytest
import torch

import tilelang_compile_npu as tlcn

pytestmark = pytest.mark.npu


@pytest.mark.parametrize("target", ["ascend", "pto"])
@pytest.mark.parametrize(
    "unsafe,partition,graphs",
    [
        pytest.param(False, True, 1, id="capture-together"),
        pytest.param(True, True, 2, id="split-around-custom-op"),
        pytest.param(True, False, 0, id="skip-whole-graph"),
    ],
)
def test_graph_partition(target, unsafe, partition, graphs, tmp_path, monkeypatch):
    tlcn.install()
    captures = []
    tags = (torch.Tag.cudagraph_unsafe,) if unsafe else ()

    @torch.library.custom_op(
        f"tlcn_test::sin_{target}_{unsafe}_{partition}",
        mutates_args=(),
        device_types="npu",
        tags=tags,
    )
    def custom_sin(x: torch.Tensor) -> torch.Tensor:
        captures.append(torch.npu.is_current_stream_capturing())
        return x.sin()

    @custom_sin.register_fake
    def _(x):
        return torch.empty_like(x)

    def model(a, b):
        # The two partitions can use the same module-owned kernel.
        return custom_sin(a * 0.5 + b) * 0.5 + b

    compiled = torch.compile(
        model,
        backend="inductor",
        dynamic=False,
        fullgraph=True,
        options={
            "npu_backend": "tilelang",
            "tilelang_options": {"target": target},
            "tilelang_dump_dir": str(tmp_path),
            "triton.cudagraphs": True,
            "graph_partition": partition,
        },
    )

    replays = 0
    replay = torch.npu.NPUGraph.replay

    def count_replay(graph):
        nonlocal replays
        replays += 1
        return replay(graph)

    generator = torch.Generator().manual_seed(1234)
    with torch.inference_mode():
        pairs = [
            (
                torch.randn(4096, generator=generator),
                torch.randn(4096, generator=generator),
            )
            for _ in range(5)
        ]
        inputs = [(a.npu(), b.npu()) for a, b in pairs]
        for i, ((a, b), (x, y)) in enumerate(zip(pairs, inputs, strict=True)):
            if i == 2:  # First call warmed up, second recorded and replayed.
                monkeypatch.setattr(torch.npu.NPUGraph, "replay", count_replay)
            result = compiled(x, y)
            expected = (a * 0.5 + b).sin() * 0.5 + b
            if i == 2:
                saved, reference = result.clone(), expected
            torch.testing.assert_close(result.cpu(), expected, rtol=1e-5, atol=1e-6)
            del result
        torch.testing.assert_close(saved.cpu(), reference, rtol=1e-5, atol=1e-6)

    assert replays == 3 * graphs
    assert captures == ([False] * len(inputs) if unsafe else [False, True])
    (folder,) = tmp_path.glob("graph-*")
    wrapper = (folder / "wrapper.py").read_text()
    assert wrapper.count("def partition_") == graphs
    assert wrapper.count("# TileLang compute:") == 2
    assert wrapper.count(" = _tlcn_compile_kernel(") == 1
    (frontend,) = folder.glob("tl_*_kernel.py")
    assert wrapper.count(f"{frontend.stem}(") == 2
