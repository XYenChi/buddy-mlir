# RUN: %PYTHON %s

"""Compare the original complex ATen overloads with native glibc lowering."""

import itertools
import math
import platform

import torch
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.scalar_runtime import scalar_fx

NAMES = (
    "acos",
    "acosh",
    "asin",
    "asinh",
    "atan",
    "atanh",
    "cos",
    "cosh",
    "exp",
    "log",
    "log10",
    "sin",
    "sinh",
    "sqrt",
    "tan",
    "tanh",
)
PARTS = (
    -5.0,
    -1.0,
    -0.0,
    0.0,
    1.0,
    2.0,
    math.inf,
    -math.inf,
    math.nan,
    -math.nan,
)


def assert_component(actual, expected, *, case):
    if math.isnan(expected):
        assert math.isnan(actual), case
    elif expected == 0.0:
        assert actual == 0 and math.copysign(1.0, actual) == math.copysign(
            1.0, expected
        ), case
    elif math.isinf(expected):
        assert actual == expected, case
    else:
        assert math.isclose(actual, expected, rel_tol=2e-13, abs_tol=1e-200), (
            case
        )


def main():
    if platform.system() != "Linux" or platform.machine() != "riscv64":
        print("SCALAR_COMPLEX_LIBM_SKIP_UNVERIFIED_ABI", flush=True)
        return
    values = [complex(a, b) for a, b in itertools.product(PARTS, repeat=2)]
    values.extend(
        complex(a, b)
        for a, b in (
            (1e-200, 0.5),
            (-0.125, 1e-200),
            (-0.5, 1e-202),
            (0.5, 1e-18),
            (1e200, 2.5),
            (1.25, -1e203),
            (-2.25, 5.125),
            (3.5, -1.25),
        )
    )
    count = 0
    for name in NAMES:
        target = getattr(torch.ops.aten, name).complex
        native = DynamoCompiler().compile_scalar_fx(scalar_fx(target))
        for value in values:
            expected = target(value)
            actual = native(value)
            assert type(expected) is type(actual) is complex, (
                name,
                value,
                actual,
                expected,
            )
            case = (name, value, actual, expected)
            assert_component(actual.real, expected.real, case=case)
            assert_component(actual.imag, expected.imag, case=case)
            count += 1
        assert native.call_count == len(values)
        print("SCALAR_COMPLEX_LIBM_CASE_PASS", name, len(values), flush=True)
    print(
        f"SCALAR_COMPLEX_LIBM_PASS targets={len(NAMES)} calls={count}",
        flush=True,
    )


if __name__ == "__main__":
    main()
