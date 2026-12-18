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

    # Exercise the public option with the default partition policy. Keep the
    # native, whole-graph path as a control for the unsafe operator.
    graph_options = (
        {"tilelang_npugraph_ex": True}
        if partition
        else {"triton.cudagraphs": True, "graph_partition": False}
    )
    compiled = torch.compile(
        model,
        backend="inductor",
        dynamic=False,
        fullgraph=True,
        options={
            "npu_backend": "tilelang",
            "tilelang_options": {"target": target},
            "tilelang_dump_dir": str(tmp_path),
            **graph_options,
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


def test_graph_static_input_and_parameter_updates(monkeypatch):
    tlcn.install()
    monkeypatch.setenv("TLCN_NPUGRAPH_EX", "1")
    calls = 0
    replay = torch.npu.NPUGraph.replay

    def count_replay(graph):
        nonlocal calls
        calls += 1
        return replay(graph)

    class Scale(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1024, device="npu"))
            self.register_buffer("bias", torch.zeros(1024, device="npu"))

        def forward(self, x):
            return x * self.weight + self.bias

    with torch.inference_mode():
        model = Scale().eval()
        x = torch.ones_like(model.weight)
        torch._dynamo.mark_static_address(x, guard=True)
        compiled = torch.compile(
            model,
            fullgraph=True,
            dynamic=False,
            options={"npu_backend": "tilelang"},
        )
        for _ in range(3):
            compiled(x)
        monkeypatch.setattr(torch.npu.NPUGraph, "replay", count_replay)
        with torch.compiler.set_stance("fail_on_recompile"):
            for i in range(1, 5):
                x.fill_(i)
                model.weight.fill_(i + 1)
                model.bias.fill_(i + 2)
                expected = torch.full((1024,), float(i * (i + 1) + i + 2))
                torch.testing.assert_close(compiled(x).cpu(), expected)
        assert calls == 4


@pytest.mark.parametrize("target", ["ascend", "pto"])
def test_partition_multi_output_custom_op(target, tmp_path):
    tlcn.install()
    name = f"tlcn_test::pair_{target}"
    captures = []

    @torch.library.custom_op(name, mutates_args=(), device_types="npu")
    def pair(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        captures.append(torch.npu.is_current_stream_capturing())
        return x.sin(), x.cos()

    @pair.register_fake
    def _(x):
        return torch.empty_like(x), torch.empty_like(x)

    def model(x):
        a, b = pair(x * 2 + 1)
        return (a + b) * 0.5

    compiled = torch.compile(
        model,
        fullgraph=True,
        dynamic=False,
        options={
            "npu_backend": "tilelang",
            "tilelang_options": {"target": target},
            "tilelang_dump_dir": str(tmp_path),
            "tilelang_npugraph_ex": True,
            "custom_should_partition_ops": [name],
        },
    )
    with torch.inference_mode():
        for _ in range(5):
            x = torch.randn(4096, device="npu")
            y = x * 2 + 1
            torch.testing.assert_close(compiled(x), (y.sin() + y.cos()) * 0.5)
    assert captures == [False] * 5
    (wrapper,) = tmp_path.glob("graph-*/wrapper.py")
    assert wrapper.read_text().count("def partition_") == 2
