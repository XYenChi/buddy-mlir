# RUN: %PYTHON %s | FileCheck %s
# CHECK: SCALAR_REAL_PREDICATES_PASS targets=35

"""Exercise ATen scalar comparison promotion, NaNs, signed zero and real bool ABI."""

import itertools
import math

import torch
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.scalar_runtime import (
    UnsupportedScalarGraph,
    scalar_fx,
    scalar_input_profiles,
)

REAL = (
    -math.inf,
    -float(2**63),
    -float(2**53),
    -3.5,
    -0.0,
    0.0,
    1.25,
    float(2**53),
    float(2**63),
    math.inf,
    math.nan,
)
SIGNED = (-(2**63), -(2**53) - 1, -7, 0, 1, 2**53 + 1, 2**63 - 1)
VALUES = {
    float: REAL,
    int: SIGNED,
    bool: (False, True),
    complex: (
        0j,
        1 + 0j,
        1 - 2j,
        complex(math.nan, 0.0),
        complex(0.0, math.inf),
    ),
}


def compile_and_compare(target):
    calls = 0
    kernels = 0
    for kinds, _ in scalar_input_profiles(target):
        if kinds is None:
            kinds = tuple(
                {"float": float, "int": int, "bool": bool}[str(arg.type)]
                for arg in target._schema.arguments
            )
        compiled = DynamoCompiler().compile_scalar_fx(
            scalar_fx(target, input_types=kinds)
        )
        for values in itertools.product(*(VALUES[kind] for kind in kinds)):
            expected = target(*values)
            actual = compiled(*values)
            assert type(expected) is type(actual) is bool
            assert actual is expected, (target, kinds, values, actual, expected)
            calls += 1
        kernels += 1
    return kernels, calls


def main():
    aten = torch.ops.aten
    targets = [
        getattr(getattr(aten, op), variant)
        for op in ("eq", "ne", "lt", "le", "gt", "ge")
        for variant in ("int", "float", "float_int", "int_float", "default")
    ]
    targets.extend(
        (
            aten.eq.bool,
            aten.ne.bool,
            aten.isfinite.float,
            aten.isinf.float,
            aten.isnan.float,
        )
    )
    kernels = calls = 0
    for target in targets:
        num_kernels, num_calls = compile_and_compare(target)
        kernels += num_kernels
        calls += num_calls
        print(
            "SCALAR_REAL_PREDICATE_CASE",
            str(target),
            num_kernels,
            num_calls,
            flush=True,
        )
    for operation in (aten.eq.default, aten.ne.default):
        for pair in ((1j, 1), (1, 1j)):
            assert operation(*pair) is None
            try:
                scalar_fx(
                    operation, input_types=tuple(type(value) for value in pair)
                )
            except UnsupportedScalarGraph:
                pass
            else:
                raise AssertionError(
                    "A None-producing profile was exposed as a bool kernel"
                )
    print(
        f"SCALAR_REAL_PREDICATES_PASS targets={len(targets)} kernels={kernels} calls={calls}",
        flush=True,
    )


if __name__ == "__main__":
    main()
