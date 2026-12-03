# RUN: %PYTHON %s
"""Check histogram output identity, strided destinations and effect ordering."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from test_histogram_runtime import cases, compare, exact
from torch._inductor.decomposition import decompositions


def _out_buffers(value, *, is_list):
    if isinstance(value, (tuple, list)):
        return type(value)(
            _out_buffers(item, is_list=is_list) for item in value
        )
    stride = (2,) if value.ndim == 1 and not is_list else value.stride()
    return torch.empty_strided(value.shape, stride, dtype=value.dtype).fill_(
        -17
    )


def _assert_out_identity(result, out):
    if isinstance(out, (tuple, list)):
        for actual, destination in zip(result, out, strict=True):
            _assert_out_identity(actual, destination)
    else:
        assert result is out


def _output_keywords(names, value):
    return (
        dict(zip(names, value, strict=True))
        if len(names) > 1
        else {names[0]: value}
    )


def _call_for(target, keywords):
    def call(*args, **out):
        return target(*args, **keywords, **out)

    return call


def check_out():
    variants = (
        (
            "histogram.bins_tensor",
            "histogram.bins_tensor_out",
            ("hist", "bin_edges"),
        ),
        ("histogram.bin_ct", "histogram.bin_ct_out", ("hist", "bin_edges")),
        (
            "_histogramdd_bin_edges.default",
            "_histogramdd_bin_edges.out",
            ("out",),
        ),
        (
            "_histogramdd_from_bin_cts.default",
            "_histogramdd_from_bin_cts.out",
            ("out",),
        ),
        (
            "_histogramdd_from_bin_tensors.default",
            "_histogramdd_from_bin_tensors.out",
            ("out",),
        ),
    )
    comparisons = 0
    for dtype in (torch.float32, torch.float64):
        inputs = {}
        for name, args, kwargs in cases(dtype):
            inputs.setdefault(name, (args, kwargs))
        for functional, mutable, names in variants:
            arguments, keywords = inputs[functional]
            reference = exact(functional)
            target = exact(mutable)
            example = reference(*arguments, **keywords)
            list_output = isinstance(example, list)
            torch._dynamo.reset()
            compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)

            call = _call_for(target, keywords)
            compiled = torch.compile(
                call, backend=TorchCompileBackend(compiler), fullgraph=True
            )
            source, *others = arguments
            for values in (source, source * 0.75 + 0.125):
                eager = _out_buffers(example, is_list=list_output)
                native = _out_buffers(example, is_list=list_output)
                expected = call(
                    values, *others, **_output_keywords(names, eager)
                )
                actual = compiled(
                    values, *others, **_output_keywords(names, native)
                )
                compare(native, eager)
                if mutable == "_histogramdd_bin_edges.out":
                    # This overload returns (), with all results in TensorList out.
                    assert actual is None and expected is None
                else:
                    compare(actual, expected)
                    _assert_out_identity(actual, native)
                assert len(compiler.imported_graphs) == 1
                comparisons += 1
    print(
        f"HISTOGRAM_OUT_CONTRACT_PASS kernels=10 calls={comparisons}",
        flush=True,
    )


def check_effect():
    def call(state, values):
        state.add_(2)
        return torch.ops.aten.histogram.bin_ct(values, 3)

    torch._dynamo.reset()
    compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
    compiled = torch.compile(
        call, backend=TorchCompileBackend(compiler), fullgraph=True
    )
    valid = torch.tensor([1.0, 2.0])
    normal_state = torch.zeros(1)
    compare(compiled(normal_state, valid), call(torch.zeros(1), valid))
    torch.testing.assert_close(normal_state, torch.full_like(normal_state, 2.0))

    for invalid in (float("inf"), -float("inf"), float("nan")):
        values = torch.tensor([1.0, invalid])
        for function in (call, compiled):
            state = torch.zeros(1)
            try:
                function(state, values)
            except RuntimeError as error:
                assert "range" in str(error) and "not finite" in str(error)
            else:
                raise AssertionError(
                    "histogram computed from an invalid inferred range"
                )
            torch.testing.assert_close(state, torch.full_like(state, 2.0))
    print("HISTOGRAM_RUNTIME_EFFECT_PASS normal=1 errors=3", flush=True)


if __name__ == "__main__":
    check_out()
    check_effect()
