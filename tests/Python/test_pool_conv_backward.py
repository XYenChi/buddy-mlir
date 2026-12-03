# RUN: %PYTHON %s
"""Check exact overlapping average-pooling gradients and real out mutation."""

import os

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from buddy.compiler.ops import tosa


def run_jit(function, inputs):
    torch._dynamo.reset()
    compiler = DynamoCompiler(primary_registry=tosa.ops_registry)
    compiled = torch.compile(
        function, backend=TorchCompileBackend(compiler), fullgraph=True
    )
    actual = compiled(*inputs)
    assert len(compiler._imported_graphs) == 1
    return actual


def compiled_avg_pool(parameters, is_out):
    def function(g, x, *buffers):
        if is_out:
            return (
                torch.ops.aten.avg_pool2d_backward.grad_input(
                    g, x, *parameters, grad_input=buffers[0]
                ),
            )
        return (torch.ops.aten.avg_pool2d_backward.default(g, x, *parameters),)

    return function


def check_avg_pool2d():
    cases = [
        ((2, 2, 5, 7), [3, 2], [1, 1], [1, 0], False, True, None),
        ((2, 2, 5, 7), [3, 2], [1, 1], [1, 0], False, False, None),
        ((1, 1, 4, 5), [3, 3], [2, 2], [1, 1], True, True, None),
        ((1, 1, 4, 5), [3, 3], [2, 2], [1, 1], True, False, None),
        ((2, 4, 6), [2, 3], [], [0, 1], True, True, 7),
        ((1, 2, 5, 6), [2], [3], [1], True, False, 3),
        ((1, 1, 3, 4), [1], [1], [0], False, True, None),
        ((1, 1, 4, 6), [3, 2], [2, 1], [1, 0], True, True, -3),
    ]
    if os.environ.get("BUDDY_POOL_SMOKE"):
        cases = cases[:1]
    count = 0
    maximum_error = 0.0
    for dtype in (torch.float32, torch.float64):
        for number, (
            shape,
            kernel,
            stride,
            padding,
            ceil,
            include,
            divisor,
        ) in enumerate(cases):
            source = (
                torch.arange(
                    torch.tensor(shape).prod().item(), dtype=dtype
                ).reshape(shape)
                / 13
                - 1
            )
            forward = torch.nn.functional.avg_pool2d(
                source, kernel, stride, padding, ceil, include, divisor
            )
            grad = (
                torch.arange(forward.numel(), dtype=dtype).reshape(
                    forward.shape
                )
                % 17
                - 7
            ) / 11
            parameters = (kernel, stride, padding, ceil, include, divisor)
            expected = torch.ops.aten.avg_pool2d_backward.default(
                grad, source, *parameters
            )
            # Autograd is an independent functional oracle for backward's schema.
            autograd_source = source.clone().requires_grad_()
            torch.nn.functional.avg_pool2d(
                autograd_source, kernel, stride, padding, ceil, include, divisor
            ).backward(grad)
            torch.testing.assert_close(expected, autograd_source.grad)
            for is_out in (False, True):
                function = compiled_avg_pool(parameters, is_out)
                out = torch.full_like(source, -17)
                inputs = (grad, source, out) if is_out else (grad, source)
                actual = run_jit(function, inputs)[0]
                assert (
                    actual.shape == expected.shape
                    and actual.dtype == expected.dtype
                )
                torch.testing.assert_close(actual, expected)
                if is_out:
                    torch.testing.assert_close(out, expected)
                    assert actual.data_ptr() == out.data_ptr()
                error = (actual - expected).abs().max().item()
                maximum_error = max(maximum_error, error)
                print(
                    f"AVG_POOL2D_BACKWARD_JIT_PASS dtype={dtype} case={number} out={is_out} max_abs_error={error}",
                    flush=True,
                )
                count += 1
    print(
        f"AVG_POOL2D_BACKWARD_PASS cases={count} max_abs_error={maximum_error}",
        flush=True,
    )


if __name__ == "__main__":
    check_avg_pool2d()
