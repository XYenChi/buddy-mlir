# RUN: %PYTHON %s | FileCheck %s
# CHECK: SCALAR_COMPLEX_PREDICATES_PASS targets=9

"""Exercise native bool results for the original typed complex ATen schemas."""

import itertools
import math

import torch
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.scalar_runtime import scalar_fx

PARTS = (-4.0, -0.0, 0.0, 1.5, math.inf, -math.inf, math.nan)
COMPLEX = tuple(
    complex(real, imag) for real, imag in itertools.product(PARTS, repeat=2)
)


def compare(target, args):
    compiled = DynamoCompiler().compile_scalar_fx(scalar_fx(target))
    for values in args:
        expected = target(*values)
        actual = compiled(*values)
        assert type(expected) is type(actual) is bool
        assert actual is expected, (target, values, actual, expected)
    assert compiled.call_count == len(args)
    return len(args)


def main():
    aten = torch.ops.aten
    count = sum(
        compare(getattr(aten, name).complex, [(value,) for value in COMPLEX])
        for name in ("isfinite", "isinf", "isnan")
    )
    for name in ("eq", "ne"):
        packet = getattr(aten, name)
        for overload, args in (
            ("complex", list(itertools.product(COMPLEX, COMPLEX[::7]))),
            ("complex_float", list(itertools.product(COMPLEX, PARTS))),
            ("float_complex", list(itertools.product(PARTS, COMPLEX))),
        ):
            count += compare(getattr(packet, overload), args)
    print(f"SCALAR_COMPLEX_PREDICATES_PASS targets=9 calls={count}", flush=True)


if __name__ == "__main__":
    main()
