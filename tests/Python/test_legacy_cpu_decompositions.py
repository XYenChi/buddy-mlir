# RUN: %PYTHON %s
"""Exercise exact CPU ATen convolution and FFT overloads through Buddy JIT."""

import math
import warnings

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend


def comparison(target, operands, **kwargs):
    compiler = DynamoCompiler()

    def operation(*args):
        return target(*args, **kwargs)

    eager = operation(*operands)
    compiled = torch.compile(
        operation, backend=TorchCompileBackend(compiler), fullgraph=True
    )
    actual = compiled(*operands)
    assert len(compiler.imported_graphs) == 1
    torch.testing.assert_close(actual, eager, equal_nan=True)


def make(shape):
    return (
        torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape) % 11
        - 5
    ) / 7


def check_convolution():
    at = torch.ops.aten
    source, weight, bias = make((1, 2, 5, 6)), make((3, 2, 2, 3)), make((3,))
    comparison(
        at._slow_conv2d_forward.default,
        (source, weight, [2, 3], bias, [2, 1], [1, 0]),
    )
    comparison(at.thnn_conv2d.default, (source, weight.reshape(3, -1), [2, 3]))

    source, weight, bias = (
        make((1, 4, 5, 6, 7)),
        make((6, 2, 2, 2, 2)),
        make((6,)),
    )
    params = ([2, 2, 1], [0, 1, 0], [1, 2, 1], False, [0, 0, 0], 2)
    comparison(at.convolution.default, (source, weight, bias, *params))
    comparison(
        at._convolution.default,
        (source, weight, bias, *params, False, True, False, False),
    )

    source, weight, bias = (
        make((1, 2, 3, 4, 5)),
        make((2, 3, 2, 2, 2)),
        make((3,)),
    )
    comparison(
        at.slow_conv_transpose3d.default,
        (
            source,
            weight,
            [2, 2, 2],
            bias,
            [2, 1, 2],
            [1, 0, 1],
            [1, 0, 1],
            [2, 1, 1],
        ),
    )
    source, weight, bias = make((5, 2, 3)), make((2, 3, 4)), make((4,))
    comparison(at.conv_tbc.default, (source, weight, bias, 1))


def check_frequencies():
    for dtype in (torch.float32, torch.float64):
        for target in (
            torch.ops.aten.fft_fftfreq.default,
            torch.ops.aten.fft_rfftfreq.default,
        ):
            for n, spacing in ((0, 1.0), (5, 0.25), (6, -0.5), (7, 0.0)):
                torch._dynamo.reset()
                compiler = DynamoCompiler()

                def operation(
                    anchor, target=target, n=n, spacing=spacing, dtype=dtype
                ):
                    return target(n, spacing, dtype=dtype) + anchor

                anchor = torch.tensor(0.0, dtype=dtype)
                compiled = torch.compile(
                    operation,
                    backend=TorchCompileBackend(compiler),
                    fullgraph=True,
                )
                actual = compiled(anchor)
                assert len(compiler.imported_graphs) == 1
                torch.testing.assert_close(
                    actual, operation(anchor), equal_nan=True
                )


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message=".*convolution.*deprecated.*")
    check_convolution()
    print("LEGACY_CONVOLUTION_JIT_PASS cases=6", flush=True)
    check_frequencies()
    print("FFT_FREQUENCY_JIT_PASS cases=16", flush=True)
