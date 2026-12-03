# RUN: %PYTHON %s
"""Match original CPU AA gradients, ordered overlap, and real out mutation."""

import argparse

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from buddy.compiler.ops import tosa
from buddy.compiler.ops._antialias_upsample import axis_weights

FAMILIES = ("bilinear", "bicubic", "lanczos")


def target(family, out=False):
    packet = getattr(torch.ops.aten, f"_upsample_{family}2d_aa_backward")
    return packet.grad_input if out else packet.default


def check_weights():
    cases = [
        (5, 9, None),
        (9, 4, None),
        (7, 3, 0.46),
        (3, 1, None),
        (1, 4, None),
        (7, 7, 0.7),
        (11, 17, 1.6),
        (5, 4, 1 / (1 + 2**-30)),
    ]
    count = 0
    maximum = 0.0
    for family in FAMILIES:
        for dtype in (torch.float32, torch.float64):
            for align in (False, True):
                for size, output, scale in cases:
                    starts, sizes, weights = axis_weights(
                        size,
                        output,
                        family,
                        align,
                        scale,
                        "f32" if dtype == torch.float32 else "f64",
                        backward=True,
                    )
                    matrix = torch.zeros(size, output, dtype=dtype)
                    for column in range(output):
                        first, number = int(starts[column]), int(sizes[column])
                        if number:
                            matrix[first : first + number, column] = (
                                torch.from_numpy(weights[column, :number])
                            )
                    basis = torch.eye(output, dtype=dtype).reshape(
                        1, output, 1, output
                    )
                    actual = (
                        target(family)(
                            basis,
                            [1, output],
                            [1, output, 1, size],
                            align,
                            None,
                            scale,
                        )
                        .reshape(output, size)
                        .t()
                    )
                    torch.testing.assert_close(
                        matrix,
                        actual,
                        rtol=0,
                        atol=4e-7 if dtype == torch.float32 else 5e-15,
                        msg=(
                            f"{family=} {dtype=} {align=} {size=} {output=} {scale=}"
                        ),
                    )
                    maximum = max(maximum, (matrix - actual).abs().max().item())
                    count += 1
    print(
        f"ANTIALIAS_BACKWARD_WEIGHTS_PASS cases={count} max_abs_error={maximum}",
        flush=True,
    )


def function_for(operator, size, shape, align, scales, is_out):
    def function(gradient, *destinations):
        kwargs = {"grad_input": destinations[0]} if is_out else {}
        return (
            operator(gradient, size, list(shape), align, *scales, **kwargs),
        )

    return function


def check_jit(smoke=False):
    cases = [
        ((2, 3, 5, 7), [9, 11], (None, None)),
        ((1, 2, 9, 11), [4, 6], (None, None)),
        ((1, 1, 3, 4), [1, 1], (None, None)),
        ((1, 2, 5, 7), [5, 7], (0.7, 1.6)),
        ((1, 2, 6, 7), [6, 3], (None, None)),
        ((1, 2, 5, 6), [8, 6], (None, None)),
        ((1, 2, 5, 7), [3, 4], (0.625, 0.66)),
        ((1, 2, 5, 7), [4, 6], (1 / (1 + 2**-30), 1 / (1 + 2**-30))),
    ]
    if smoke:
        cases = cases[1:2]
    count = 0
    maximum = 0.0
    for family in FAMILIES:
        for dtype in (
            (torch.float32,) if smoke else (torch.float32, torch.float64)
        ):
            for align in (False,) if smoke else (False, True):
                for number, (shape, size, scales) in enumerate(cases):
                    grad_shape = (*shape[:2], *size)
                    length = 1
                    for dim in grad_shape:
                        length *= dim
                    gradient = (
                        torch.arange(length, dtype=dtype).reshape(grad_shape)
                        % 23
                        - 11
                    ) / 9
                    expected = target(family)(
                        gradient, size, list(shape), align, *scales
                    )
                    for is_out in (False, True):
                        if (
                            not smoke
                            and is_out
                            and number not in (1, 2, 3, 6, 7)
                        ):
                            continue
                        function = function_for(
                            target(family, is_out),
                            size,
                            shape,
                            align,
                            scales,
                            is_out,
                        )
                        out = torch.full_like(expected, -17)
                        before = gradient.clone()
                        torch._dynamo.reset()
                        compiler = DynamoCompiler(
                            primary_registry=tosa.ops_registry
                        )
                        compiled = torch.compile(
                            function,
                            backend=TorchCompileBackend(compiler),
                            fullgraph=True,
                        )
                        actual = (
                            compiled(gradient, out)[0]
                            if is_out
                            else compiled(gradient)[0]
                        )
                        assert len(compiler._imported_graphs) == 1
                        assert any(
                            node.__class__.__name__
                            == "UpsampleAntialias2dBackwardOp"
                            for node in compiler._imported_graphs[0].body
                        )
                        torch.testing.assert_close(
                            gradient, before, rtol=0, atol=0
                        )
                        assert (
                            actual.shape == expected.shape
                            and actual.dtype == expected.dtype
                        )
                        torch.testing.assert_close(actual, expected)
                        if is_out:
                            torch.testing.assert_close(out, expected)
                            assert actual.data_ptr() == out.data_ptr()
                        else:
                            assert actual.data_ptr() != gradient.data_ptr()
                        maximum = max(
                            maximum, (actual - expected).abs().max().item()
                        )
                        count += 1
                        print(
                            f"ANTIALIAS_BACKWARD_CASE_PASS family={family} dtype={dtype} align={align} case={number} out={is_out}",
                            flush=True,
                        )
    print(
        f"ANTIALIAS_BACKWARD_JIT_PASS cases={count} max_abs_error={maximum}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    options = parser.parse_args()
    check_weights()
    check_jit(options.smoke)
