# RUN: %PYTHON %s
"""Compare original generic remainder and float-list sum with real JIT values."""

import itertools
import math
import platform

import torch
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.ops import tosa
from buddy.compiler.scalar_runtime import FloatListInput, scalar_fx


def compile_target(target, input_types):
    graph = scalar_fx(target, input_types=input_types)
    compiler = DynamoCompiler(primary_registry=tosa.ops_registry)
    kernel = compiler.compile_scalar_fx(graph)
    assert kernel.lowered_targets == (str(target),)
    assert [
        node.target for node in graph.graph.nodes if node.op == "call_function"
    ] == [target]
    return kernel


def exact(actual, expected):
    assert type(actual) is type(expected)
    if type(expected) is float and math.isnan(expected):
        assert math.isnan(actual)
        return
    assert actual == expected, (actual, expected)
    if type(expected) is float and expected == 0.0:
        assert math.copysign(1.0, actual) == math.copysign(1.0, expected)


def check_remainder():
    target = torch.ops.aten.remainder.default
    floats = (-math.inf, -7.5, -0.0, 0.0, 2.5, math.inf, math.nan)
    integers = (-(1 << 63), -(1 << 53) - 1, -5, -1, 0, 1, 7, (1 << 63) - 1)
    values = {float: floats, int: integers}
    calls = 0
    for lhs, rhs in itertools.product(values, repeat=2):
        kernel = compile_target(target, (lhs, rhs))
        assert "llvm.load" in kernel.ir
        if (lhs, rhs) == (int, int):
            assert "llvm.srem" in kernel.ir and "llvm.sitofp" not in kernel.ir
        for left, right in itertools.product(values[lhs], values[rhs]):
            if (
                (lhs, rhs) == (int, int)
                and platform.machine() != "riscv64"
                and (right == 0 or (left == -(1 << 63) and right == -1))
            ):
                # The C++ source leaves these cases platform-specific.
                continue
            exact(kernel(left, right), target(left, right))
            calls += 1
    print(f"SCALAR_REMAINDER_NATIVE_PASS profiles=4 calls={calls}", flush=True)


def check_list_sum():
    target = torch.ops.aten.sum.float
    profiles = {
        0: [[], []],
        1: [[-0.0], [1], [math.nan], [-math.inf]],
        3: [
            [1e16, 1.0, -1e16],
            [1e16, -1e16, 1.0],
            [math.inf, 1.0, -math.inf],
            [-0.0, 0.0, -0.0],
            [3.0, 1.5, 2.0],
        ],
        257: [
            [(index % 7 - 3) / 4 for index in range(257)],
            [math.ldexp((-1.0) ** index, index - 128) for index in range(257)],
        ],
    }
    calls = 0
    for length, samples in profiles.items():
        kernel = compile_target(target, (FloatListInput(length),))
        if length:
            assert "llvm.load" in kernel.ir and "llvm.fadd" in kernel.ir
        for sample in samples:
            exact(kernel(sample), target(sample))
            calls += 1
        for malformed in (
            None,
            [0.0] * (length + 1),
            ["invalid"] * max(1, length),
        ):
            try:
                kernel(malformed)
            except TypeError:
                continue
            raise AssertionError(
                ("malformed input accepted", length, malformed)
            )
    print(f"SCALAR_LIST_SUM_NATIVE_PASS profiles=4 calls={calls}", flush=True)


if __name__ == "__main__":
    check_remainder()
    check_list_sum()
