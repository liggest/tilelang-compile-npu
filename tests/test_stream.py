"""Stream/lifetime acceptance; the device runner executes these tests serially."""

import json
import os

import pytest
import torch

import tilelang_compile_npu as tlcn

pytestmark = [
    pytest.mark.npu,
    pytest.mark.skipif(os.getenv("TLCN_RUN_NPU") != "1", reason="requires NPU opt-in"),
]
NUMEL = 2**20 + 1
SLEEP_CYCLES = 50_000_000
PRESSURE_ALLOCS = 16


def _inputs():
    return [torch.zeros(NUMEL, device="npu:0", dtype=torch.float32) for _ in range(2)]


def _outputs(value):
    return value if isinstance(value, tuple) else (value,)


def _compile(fn, target):
    return torch.compile(
        fn,
        backend="inductor",
        options={"npu_backend": "tilelang", "tilelang_options": {"target": target}},
        dynamic=False,
        fullgraph=True,
    )


def _record_stream(tensors, stream):
    for tensor in tensors:
        tensor.record_stream(stream)


def _allocator_pressure(shapes):
    # Match the released tensors' allocation sizes on their creation stream.
    return [
        torch.empty(shape, device="npu:0", dtype=torch.float32).fill_(-123.0)
        for _ in range(PRESSURE_ALLOCS)
        for shape in shapes
    ]


def _check_outputs(outputs, references, path, *, rtol=1e-5, atol=1e-6):
    actual = tuple(output.cpu() for output in outputs)  # Final event already waited.
    path.write_text(
        json.dumps(
            [
                {
                    "shape": list(result.shape),
                    "actual_sample": result.flatten()[:8].tolist(),
                    "expected_sample": reference.flatten()[:8].tolist(),
                }
                for result, reference in zip(actual, references, strict=True)
            ],
            indent=2,
        )
    )
    for result, reference in zip(actual, references, strict=True):
        torch.testing.assert_close(result, reference, rtol=rtol, atol=atol)


def _check(result, value, tmp_path):
    _check_outputs(
        (result,),
        (torch.full(result.shape, value, dtype=torch.float32),),
        tmp_path / "result.json",
        rtol=0,
        atol=0,
    )


@pytest.fixture(params=("ascend", "pto"))
def target(request):
    return request.param


@pytest.fixture
def stream_case(target):
    tlcn.install()
    with torch.npu.device(0), torch.inference_mode():
        compiled = _compile(lambda a, b: a + b, target)
        inputs = _inputs()
        warm = compiled(*inputs) * 2 + 1
        torch.npu.synchronize(0)  # Compilation and first execution end before testing.
        del inputs, warm
        streams = [torch.npu.Stream(device=0) for _ in range(2)]
        # Prime each stream's allocator so hot allocations do not serialize launches.
        for stream in streams:
            with torch.npu.stream(stream):
                reserve = [
                    torch.empty(NUMEL, device="npu:0", dtype=torch.float32)
                    for _ in range(24)
                ]
            stream.synchronize()
            del reserve
        yield compiled, streams


def test_nondefault_stream_dependency(stream_case, tmp_path):
    compiled, (stream, _) = stream_case
    for value in (3.0, 11.0, 23.0):
        with torch.npu.stream(stream):
            a, b = _inputs()
            torch.npu._sleep(SLEEP_CYCLES)
            a.fill_(value)
            b.fill_(2.0)
            result = compiled(a, b) * 2 + 1
            done = stream.record_event()
        done.synchronize()
        _check(result, (value + 2) * 2 + 1, tmp_path)


def test_two_stream_event_handoff(stream_case, tmp_path):
    compiled, (producer, compute) = stream_case
    for value in (5.0, 13.0, 29.0):
        with torch.npu.stream(producer):
            a, b = _inputs()
            torch.npu._sleep(SLEEP_CYCLES)
            a.fill_(value)
            b.fill_(2.0)
            ready = producer.record_event()
        with torch.npu.stream(compute):
            compute.wait_event(ready)
            output = compiled(a, b)
            computed = compute.record_event()
        with torch.npu.stream(producer):
            producer.wait_event(computed)
            result = output * 2 + 1
            done = producer.record_event()
        # Cross-stream inputs AND output stay strongly referenced through this wait.
        done.synchronize()
        _check(result, (value + 2) * 2 + 1, tmp_path)


def test_same_stream_temporary_input_lifetime(stream_case, tmp_path):
    compiled, (stream, _) = stream_case
    with torch.npu.stream(stream):
        a, b = _inputs()
        torch.npu._sleep(SLEEP_CYCLES)
        a.fill_(3.0)
        b.fill_(2.0)
        output = compiled(a, b)
        del a, b  # Allocation, use and deletion all belong to this same stream.
        pressure = _allocator_pressure(((NUMEL,),))
        result = output * 2 + 1
        done = stream.record_event()
    done.synchronize()
    _check(result, 11.0, tmp_path)
    del pressure


@pytest.fixture(params=("mm_before", "mm_after"))
def extern_case(request, target, tmp_path):
    from torch._inductor.utils import run_and_get_code

    if request.param == "mm_before":

        def fn(a, weight, bias):
            return torch.relu(torch.mm(a, weight) + bias)

        shapes = ((8, 65), (65, 7), (7,))
    else:

        def fn(a, weight, bias):
            y = a + bias
            return y * 0.5, torch.mm(y, weight)

        shapes = ((8, 65), (65, 7), (65,))

    tlcn.install()
    with torch.npu.device(0), torch.inference_mode():
        compiled = _compile(fn, target)
        warm_inputs = tuple(
            torch.zeros(shape, device="npu:0", dtype=torch.float32) for shape in shapes
        )
        warm, wrappers = run_and_get_code(compiled, *warm_inputs)
        torch.npu.synchronize(0)  # Finish compilation before stream-specific setup.
        assert any(
            "extern_kernels.mm(" in source or "torch.ops.aten.mm.default(" in source
            for source in wrappers
        )
        assert any("_tlcn_compile_kernel" in source for source in wrappers)
        for index, source in enumerate(wrappers):
            (tmp_path / f"wrapper_{index}.py").write_text(source)
        del warm, warm_inputs
        streams = [torch.npu.Stream(device=0) for _ in range(2)]
        for stream in streams:
            # Prime MM workspace, pointwise kernels and same-size allocator blocks.
            with torch.npu.stream(stream):
                inputs = tuple(
                    torch.zeros(shape, device="npu:0", dtype=torch.float32)
                    for shape in shapes
                )
                primed = _outputs(compiled(*inputs))
                consumers = tuple(output * 2 + 1 for output in primed)
                output_shapes = tuple(output.shape for output in primed)
                reserve = _allocator_pressure(shapes + output_shapes)
            stream.synchronize()
            del inputs, primed, consumers, reserve
        yield compiled, fn, shapes, streams


def _extern_inputs(shapes, value):
    return tuple(
        torch.full(shape, fill, device="npu:0", dtype=torch.float32)
        for shape, fill in zip(shapes, (value, 0.25, 0.5), strict=True)
    )


def _extern_reference(fn, shapes, value):
    inputs = tuple(
        torch.full(shape, fill, device="cpu", dtype=torch.float32)
        for shape, fill in zip(shapes, (value, 0.25, 0.5), strict=True)
    )
    return tuple(output * 2 + 1 for output in _outputs(fn(*inputs)))


def test_extern_stream_dependency(extern_case, tmp_path):
    compiled, fn, shapes, (stream, _) = extern_case
    original = torch.npu.current_stream(0)
    for iteration, value in enumerate((1.0, 3.0, 7.0)):
        references = _extern_reference(fn, shapes, value)
        with torch.npu.stream(stream):
            torch.npu._sleep(SLEEP_CYCLES)
            inputs = _extern_inputs(shapes, value)
            outputs = _outputs(compiled(*inputs))
            assert torch.npu.current_stream(0) == stream
            consumers = tuple(output * 2 + 1 for output in outputs)
            done = stream.record_event()
        assert torch.npu.current_stream(0) == original
        # Keep inputs and every returned output alive through the final event.
        done.synchronize()
        _check_outputs(consumers, references, tmp_path / f"result_{iteration}.json")


def test_extern_two_stream_event_handoff(extern_case, tmp_path):
    compiled, fn, shapes, (producer, compute) = extern_case
    for iteration, value in enumerate((1.0, 7.0)):
        references = _extern_reference(fn, shapes, value)
        with torch.npu.stream(producer):
            torch.npu._sleep(SLEEP_CYCLES)
            inputs = _extern_inputs(shapes, value)
            ready = producer.record_event()
        with torch.npu.stream(compute):
            compute.wait_event(ready)
            outputs = _outputs(compiled(*inputs))
            assert torch.npu.current_stream(0) == compute
            computed = compute.record_event()
        with torch.npu.stream(producer):
            producer.wait_event(computed)
            consumers = tuple(output * 2 + 1 for output in outputs)
            done = producer.record_event()
        # Event ordering plus strong references covers every cross-stream use.
        done.synchronize()
        _check_outputs(consumers, references, tmp_path / f"result_{iteration}.json")


def test_extern_two_stream_recorded_lifetime(extern_case, tmp_path):
    compiled, fn, shapes, (producer, compute) = extern_case
    references = _extern_reference(fn, shapes, 3.0)
    with torch.npu.stream(producer):
        torch.npu._sleep(SLEEP_CYCLES)
        inputs = _extern_inputs(shapes, 3.0)
        ready = producer.record_event()
    with torch.npu.stream(compute):
        compute.wait_event(ready)
        outputs = _outputs(compiled(*inputs))
        assert torch.npu.current_stream(0) == compute
        _record_stream(inputs, compute)
        computed = compute.record_event()
    # Inputs were allocated on producer and last used on compute. record_stream
    # protects them after deletion, before any allocator pressure or host wait.
    del inputs
    with torch.npu.stream(producer):
        input_pressure = _allocator_pressure(shapes)
        producer.wait_event(computed)
        # Delay the consumer to expose premature reuse of outputs on compute.
        torch.npu._sleep(SLEEP_CYCLES)
        consumers = tuple(output * 2 + 1 for output in outputs)
        _record_stream(outputs, producer)
        done = producer.record_event()
    output_shapes = tuple(output.shape for output in outputs)
    del outputs  # All cross-stream uses were enqueued and recorded above.
    with torch.npu.stream(compute):
        output_pressure = _allocator_pressure(output_shapes)
        pressure_done = compute.record_event()
    # Wait only after producer -> mixed graph -> consumer has been fully queued.
    done.synchronize()
    pressure_done.synchronize()
    _check_outputs(consumers, references, tmp_path / "recorded_lifetime.json")
    del input_pressure, output_pressure


def test_device_guard_restores_callers_device(target, tmp_path):
    if torch.npu.device_count() < 2:
        pytest.skip("requires two visible devices for device-guard restoration")

    tlcn.install()
    original = torch.npu.current_device()
    try:
        torch.npu.set_device(0)
        with torch.inference_mode():
            compiled = _compile(lambda a, b: a + b, target)
            a = torch.full((65,), 3.0, device="npu:0", dtype=torch.float32)
            b = torch.full((65,), 2.0, device="npu:0", dtype=torch.float32)
            warm = compiled(a, b)
            torch.npu.synchronize(0)  # Compile and prepare all tensors on npu:0.
            del warm
            torch.npu.set_device(1)  # Control state only: no tensors/work on npu:1.
            assert torch.npu.current_device() == 1
            output = compiled(a, b)
            assert torch.npu.current_device() == 1
            assert output.device == torch.device("npu:0")
            torch.npu.set_device(0)
            torch.npu.synchronize(0)  # Final result read, outside the tested call.
            _check(output, 5.0, tmp_path)
    finally:
        torch.npu.set_device(original)
