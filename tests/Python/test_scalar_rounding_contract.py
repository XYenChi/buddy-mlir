# RUN: %PYTHON %s | FileCheck %s
# CHECK: SCALAR_ROUNDING_NATIVE_PASS kernels=7

"""Verify native primitive ATen rounding and remainder, including error order."""

import math

import torch
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.scalar_runtime import scalar_fx, supported_scalar_overloads


def expected_result(func, *args):
    try:
        return "value", func(*args)
    except RuntimeError as error:
        return "error", str(error)


def require_same(func, compiled, samples):
    values = 0
    failures = 0
    for args in samples:
        expected = expected_result(func, *args)
        actual = expected_result(compiled, *args)
        assert actual == expected, (str(func), args, actual, expected)
        if expected[0] == "value":
            values += 1
            assert type(actual[1]) is type(expected[1])
        else:
            failures += 1
    assert compiled.call_count == values
    return values, failures


def composed(reverse=False):
    aten = torch.ops.aten
    pow_target = aten.pow.float_int
    assert pow_target in supported_scalar_overloads()
    graph = torch.fx.Graph()
    x = graph.placeholder("x", type_expr=float)
    y = graph.placeholder("y", type_expr=float)

    def power():
        return graph.call_function(pow_target, (y, -1))

    def rounded():
        offset = graph.call_function(aten.add.float, (x, 0.5))
        return graph.call_function(aten.ceil.float, (offset,))

    if reverse:
        power_result = power()
        rounded_result = rounded()
    else:
        rounded_result = rounded()
        power_result = power()
    graph.output((rounded_result, power_result))
    return torch.fx.GraphModule({}, graph)


def main():
    endpoint = float(2**63)
    floats = [
        0.0,
        -0.0,
        0.01,
        -0.25,
        3.7,
        -3.7,
        math.nextafter(2.0, 0.0),
        math.nextafter(-2.0, 0.0),
        math.nextafter(endpoint, 0.0),
        math.nextafter(-endpoint, 0.0),
        endpoint,
        -endpoint,
        math.nextafter(endpoint, math.inf),
        math.nextafter(-endpoint, -math.inf),
        math.inf,
        -math.inf,
        math.nan,
        -math.nan,
    ]
    ints = [
        -(2**63),
        -(2**63) + 1,
        -(2**53) - 1,
        -71,
        -1,
        0,
        2,
        43,
        2**53 + 1,
        2**63 - 1,
    ]
    values = failures = 0
    for name in ("ceil", "floor"):
        packet = getattr(torch.ops.aten, name)
        for kind, samples in (("float", floats), ("int", ints)):
            overload = getattr(packet, kind)
            compiled = DynamoCompiler().compile_scalar_fx(scalar_fx(overload))
            v, e = require_same(overload, compiled, [(x,) for x in samples])
            values += v
            failures += e
    remainder = torch.ops.aten.remainder.int
    compiled = DynamoCompiler().compile_scalar_fx(scalar_fx(remainder))
    v, e = require_same(
        remainder,
        compiled,
        [(a, b) for a in ints for b in (-(2**63), -11, -1, 0, 1, 7, 2**63 - 1)],
    )
    values += v
    failures += e
    for reverse in (False, True):
        original = composed(reverse)
        compiled = DynamoCompiler().compile_scalar_fx(original)
        v, e = require_same(
            original,
            compiled,
            [
                (1.25, 2.0),
                (math.inf, 0.0),
                (-math.inf, 2.0),
                (-0.25, 0.0),
                (3.5, -2.0),
            ],
        )
        values += v
        failures += e
    print(
        f"SCALAR_ROUNDING_NATIVE_PASS kernels=7 values={values} errors={failures}",
        flush=True,
    )


if __name__ == "__main__":
    main()
