# RUN: %PYTHON %s
"""Check real AA runtime values, vec APIs, and strided input/out buffers."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from buddy.compiler.ops import tosa


def function_for(operator, arguments, is_out):
    def call(source, *buffers):
        kwargs = {"out": buffers[0]} if is_out else {}
        return (operator(source, *arguments, **kwargs),)

    return call


def check():
    kernels = 0
    calls = 0
    maximum = 0.0
    for family in ("bilinear", "bicubic", "lanczos"):
        packet = getattr(torch.ops.aten, f"_upsample_{family}2d_aa")
        for dtype in (torch.float32, torch.float64):
            base = torch.arange(70, dtype=dtype).reshape(1, 2, 5, 7) / 17 - 2
            cases = [
                (base, packet.vec, ([3, 4], False, None), False),
                (base, packet.vec, (None, True, [0.75, 1.5]), False),
                (
                    base.transpose(2, 3),
                    packet.default,
                    ([3, 4], False, None, None),
                    False,
                ),
                (
                    base.contiguous(memory_format=torch.channels_last),
                    packet.out,
                    ([3, 4], True, None, None),
                    True,
                ),
            ]
            for number, (source, operator, arguments, is_out) in enumerate(
                cases
            ):
                function = function_for(operator, arguments, is_out)
                torch._dynamo.reset()
                compiler = DynamoCompiler(primary_registry=tosa.ops_registry)
                compiled = torch.compile(
                    function,
                    backend=TorchCompileBackend(compiler),
                    fullgraph=True,
                )
                reference_op = packet.default if is_out else operator
                first_reference = reference_op(source, *arguments)
                out = torch.empty_like(
                    first_reference, memory_format=torch.channels_last
                )
                for multiplier, offset in ((1.0, 0.0), (-0.75, 0.125)):
                    values = torch.empty_strided(
                        source.shape, source.stride(), dtype=dtype
                    )
                    values.copy_(source * multiplier + offset)
                    expected = reference_op(values, *arguments)
                    out.fill_(-17)
                    actual = (
                        compiled(values, out)[0]
                        if is_out
                        else compiled(values)[0]
                    )
                    assert len(compiler._imported_graphs) == 1
                    assert any(
                        node.__class__.__name__ == "UpsampleAntialias2dOp"
                        for node in compiler._imported_graphs[0].body
                    )
                    torch.testing.assert_close(actual, expected)
                    if is_out:
                        torch.testing.assert_close(out, expected)
                        assert actual.data_ptr() == out.data_ptr()
                        assert actual.stride() == out.stride()
                    else:
                        assert actual.data_ptr() != values.data_ptr()
                    maximum = max(
                        maximum, (actual - expected).abs().max().item()
                    )
                    calls += 1
                kernels += 1
                print(
                    f"ANTIALIAS_RUNTIME_CASE_PASS family={family} dtype={dtype} case={number}",
                    flush=True,
                )
    print(
        f"ANTIALIAS_RUNTIME_CONTRACT_PASS kernels={kernels} calls={calls} max_abs_error={maximum}",
        flush=True,
    )


if __name__ == "__main__":
    check()
