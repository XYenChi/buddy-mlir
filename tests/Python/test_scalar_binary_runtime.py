# RUN: %PYTHON %s
"""Exact generic binary Scalar targets with four genuine real input domains."""

import hashlib
import math
from contextlib import contextmanager

import torch
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.ops import tosa
from buddy.compiler.scalar_runtime import scalar_fx, scalar_input_profiles

NAMES = (
    "add.default",
    "sub.default",
    "mul.default",
    "atan2.Scalar_Scalar",
    "log.Scalar_Scalar",
)
MATH_NAMES = {"aten::add", "aten::sub", "aten::mul", "aten::atan2", "aten::log"}


@contextmanager
def no_host_math():
    original = torch._ops.OpOverload.__call__

    def checked(target, *args, **kwargs):
        assert target._schema.name not in MATH_NAMES, target
        return original(target, *args, **kwargs)

    torch._ops.OpOverload.__call__ = checked
    try:
        yield
    finally:
        torch._ops.OpOverload.__call__ = original


def equal_number(actual, expected, *, exact=False):
    assert type(actual) is type(expected), (actual, expected)
    if type(expected) is int:
        assert actual == expected, (actual, expected)
    elif math.isnan(expected):
        assert math.isnan(actual), (actual, expected)
    elif expected == 0:
        assert actual == 0 and math.copysign(1.0, actual) == math.copysign(
            1.0, expected
        ), (actual, expected)
    elif exact or math.isinf(expected):
        assert actual == expected, (actual, expected)
    else:
        assert math.isclose(actual, expected, rel_tol=1e-13, abs_tol=0.0), (
            actual,
            expected,
        )


def boundary_samples(kinds):
    minimum, maximum, large = -(1 << 63), (1 << 63) - 1, (1 << 53) + 1
    if kinds == (int, int):
        return [
            (maximum, 1),
            (minimum, -1),
            (maximum, maximum),
            (minimum, minimum),
            (large, 3),
            (-large, -3),
            (0, 0),
            (0, 1),
            (1, 0),
            (-1, 0),
            (5, -2),
            (-5, 2),
        ]
    if kinds == (float, float):
        return [
            (0.1, 0.2),
            (1e-300, -1e-300),
            (0.0, 0.0),
            (-0.0, 0.0),
            (0.0, -0.0),
            (-0.0, -0.0),
            (1.0, 0.0),
            (1.0, -0.0),
            (1.0, 1.0),
            (2.0, -1.0),
            (-1.0, 2.0),
            (float("inf"), 1.0),
            (-float("inf"), 1.0),
            (1.0, float("inf")),
            (float("inf"), float("inf")),
            (-float("inf"), float("inf")),
            (float("nan"), 2.0),
            (1.0, float("nan")),
        ]
    rows = [
        tuple(integer if kind is int else 0.75 for kind in kinds)
        for integer in (minimum, maximum, large, -large, 0, 1, -1)
    ]
    rows += [
        tuple(0 if kind is int else value for kind in kinds)
        for value in (0.0, -0.0, float("inf"), -float("inf"), float("nan"))
    ]
    rows += [tuple(large if kind is int else -float(1 << 53) for kind in kinds)]
    return rows


def check_binary_profiles():
    calls = 0
    for name in NAMES:
        packet, overload = name.split(".")
        target = getattr(getattr(torch.ops.aten, packet), overload)
        profiles = tuple(
            (kinds, samples)
            for kinds, samples in scalar_input_profiles(target)
            if all(kind in (int, float) for kind in kinds)
        )
        assert [kinds for kinds, _ in profiles] == [
            (float, float),
            (float, int),
            (int, float),
            (int, int),
        ]
        for kinds, samples in profiles:
            compiler = DynamoCompiler(primary_registry=tosa.ops_registry)
            operation_map, registry = (
                dict(compiler._ops_map),
                dict(compiler._ops_registry),
            )
            kernel = compiler.compile_scalar_fx(
                scalar_fx(target, input_types=kinds)
            )
            assert kernel.lowered_targets == (str(target),)
            assert (
                operation_map == compiler._ops_map
                and registry == compiler._ops_registry
            )
            digest = hashlib.sha256(kernel.ir.encode()).hexdigest()
            assert "llvm.fptrunc" not in kernel.ir
            native = kernel._executor
            boxed_calls = []

            def checked_executor(
                *boxed, native=native, kinds=kinds, boxed_calls=boxed_calls
            ):
                assert tuple(value.dtype for value in boxed) == tuple(
                    torch.int64 if kind is int else torch.float64
                    for kind in kinds
                )
                boxed_calls.append(tuple(value.item() for value in boxed))
                return native(*boxed)

            kernel._executor = checked_executor
            cases = list(samples) + boundary_samples(kinds)
            references = [target(*values) for values in cases]
            assert references[0] != references[1]
            for values, reference in zip(cases, references):
                with no_host_math():
                    actual = kernel(*values)
                equal_number(
                    actual, reference, exact=packet in ("add", "sub", "mul")
                )
                for index, kind in enumerate(kinds):
                    if kind is int:
                        assert boxed_calls[-1][index] == values[index]
                calls += 1
            assert kernel.call_count == len(cases)
            assert hashlib.sha256(kernel.ir.encode()).hexdigest() == digest
            for index, kind in enumerate(kinds):
                for invalid in (
                    True,
                    complex(0.75, 0.25),
                    3.0 if kind is int else 3,
                ):
                    values = list(samples[0])
                    values[index] = invalid
                    before = kernel.call_count
                    try:
                        kernel(*values)
                    except (TypeError, OverflowError):
                        pass
                    else:
                        raise AssertionError(
                            (
                                target,
                                kinds,
                                invalid,
                                "wrong runtime domain accepted",
                            )
                        )
                    assert kernel.call_count == before
            print(
                f"SCALAR_BINARY_PROFILE_PASS {name} input={'_'.join(kind.__name__ for kind in kinds)} calls={len(cases)}",
                flush=True,
            )
    print(
        f"SCALAR_BINARY_CONTRACT_PASS targets={len(NAMES)} profiles={4 * len(NAMES)} calls={calls}",
        flush=True,
    )


def check_binary_composition():
    graph = torch.fx.Graph()
    a = graph.placeholder("a", type_expr=int)
    b = graph.placeholder("b", type_expr=int)
    c = graph.placeholder("c", type_expr=float)
    integer = graph.call_function(torch.ops.aten.add.default, (a, b))
    product = graph.call_function(torch.ops.aten.mul.default, (integer, c))
    result = graph.call_function(torch.ops.aten.sub.default, (product, a))
    graph.output((integer, product, result))
    module = torch.fx.GraphModule({}, graph)
    kernel = DynamoCompiler(
        primary_registry=tosa.ops_registry
    ).compile_scalar_fx(module)
    for values in (
        ((1 << 53) + 1, 2, -0.75),
        ((1 << 63) - 1, 1, 0.5),
        (-(1 << 63), -1, -0.5),
    ):
        reference = module(*values)
        with no_host_math():
            actual = kernel(*values)
        assert (
            type(actual[0]) is int
            and type(actual[1]) is type(actual[2]) is float
        )
        for value, expected in zip(actual, reference):
            equal_number(value, expected, exact=True)
    print("SCALAR_BINARY_COMPOSITION_PASS calls=3", flush=True)


check_binary_profiles()
check_binary_composition()
