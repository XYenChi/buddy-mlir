# RUN: %PYTHON %s
"""Original ATen antialias filters: weights, boundary geometry, and native out."""

import argparse

import numpy as np
import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from buddy.compiler.ops import tosa
from buddy.compiler.ops._antialias_upsample import axis_weights

FAMILIES = ("bilinear", "bicubic", "lanczos")


def target(family, overload="default"):
    return getattr(
        getattr(torch.ops.aten, f"_upsample_{family}2d_aa"), overload
    )


def check_weights():
    cases = [
        (5, 9, None),
        (9, 4, None),
        (7, 3, 0.46),
        (3, 1, None),
        (1, 4, None),
        (7, 7, 0.7),
        (11, 17, 1.6),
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
                    )
                    matrix = torch.zeros(size, output, dtype=dtype)
                    for column in range(output):
                        first, count_taps = (
                            int(starts[column]),
                            int(sizes[column]),
                        )
                        matrix[first : first + count_taps, column] = (
                            torch.from_numpy(weights[column, :count_taps])
                        )
                    basis = torch.eye(size, dtype=dtype).reshape(
                        1, size, 1, size
                    )
                    actual = target(family)(
                        basis, [1, output], align, None, scale
                    ).reshape(size, output)
                    torch.testing.assert_close(
                        matrix,
                        actual,
                        rtol=0,
                        atol=4e-7 if dtype == torch.float32 else 5e-15,
                    )
                    error = (matrix - actual).abs().max().item()
                    maximum = max(maximum, error)
                    count += 1
    print(
        f"ANTIALIAS_WEIGHTS_PASS cases={count} max_abs_error={maximum}",
        flush=True,
    )


def compiled_function(operator, size, align, scales, is_out):
    def function(source, *outputs):
        keywords = {"out": outputs[0]} if is_out else {}
        return (operator(source, size, align, *scales, **keywords),)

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
                    source = (
                        torch.arange(np.prod(shape), dtype=dtype).reshape(shape)
                        % 29
                        - 13
                    ) / 7
                    expected = target(family)(source, size, align, *scales)
                    for is_out in (False, True):
                        if not smoke and is_out and number not in (1, 2, 3, 6):
                            continue
                        operator = target(
                            family, "out" if is_out else "default"
                        )
                        function = compiled_function(
                            operator, size, align, scales, is_out
                        )
                        out = torch.full_like(expected, -17)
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
                            compiled(source, out)[0]
                            if is_out
                            else compiled(source)[0]
                        )
                        assert len(compiler._imported_graphs) == 1
                        assert (
                            actual.shape == expected.shape
                            and actual.dtype == expected.dtype
                        )
                        torch.testing.assert_close(actual, expected)
                        if is_out:
                            torch.testing.assert_close(out, expected)
                            assert actual.data_ptr() == out.data_ptr()
                        else:
                            assert actual.data_ptr() != source.data_ptr()
                        error = (actual - expected).abs().max().item()
                        maximum = max(maximum, error)
                        count += 1
                        print(
                            f"ANTIALIAS_JIT_CASE_PASS family={family} dtype={dtype} align={align} case={number} out={is_out} max_abs_error={error}",
                            flush=True,
                        )
    print(
        f"ANTIALIAS_JIT_PASS cases={count} max_abs_error={maximum}", flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    arguments = parser.parse_args()
    check_weights()
    check_jit(arguments.smoke)
