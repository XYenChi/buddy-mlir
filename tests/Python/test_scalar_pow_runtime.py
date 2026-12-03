# RUN: %PYTHON %s
"""Real native Scalar pow values, types, runtime errors and recovery."""

import hashlib
import itertools
import math
from contextlib import contextmanager

import torch
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.ops import tosa
from buddy.compiler.scalar_runtime import (
    UnsupportedScalarGraph,
    scalar_fx,
    scalar_input_profiles,
)

NAMES = (
    "pow.float",
    "pow.float_int",
    "pow.int",
    "pow.int_float",
    "pow.int_to_int",
    "pow.Scalar_Scalar",
)
MESSAGE = "0.0 cannot be raised to a negative power"
FLOAT_VALUES = (
    0.0,
    -0.0,
    1.0,
    -1.0,
    2.0,
    -2.0,
    0.5,
    -0.5,
    3.0,
    -3.0,
    1e308,
    1e-300,
    math.inf,
    -math.inf,
    math.nan,
)
INT_VALUES = (
    0,
    1,
    -1,
    2,
    -2,
    3,
    -3,
    (1 << 53) + 1,
    -(1 << 53) - 1,
    (1 << 63) - 1,
    -(1 << 63),
)


@contextmanager
def no_host_pow():
    original, original_math = torch._ops.OpOverload.__call__, math.pow

    def checked(target, *args, **kwargs):
        assert target._schema.name != "aten::pow", "Host ATen pow fallback"
        return original(target, *args, **kwargs)

    def blocked(*args):
        raise AssertionError("Host math.pow fallback")

    torch._ops.OpOverload.__call__, math.pow = checked, blocked
    try:
        yield
    finally:
        torch._ops.OpOverload.__call__, math.pow = original, original_math


def equal(actual, expected):
    assert type(actual) is type(expected) is float, (
        type(actual),
        type(expected),
    )
    if math.isnan(expected):
        assert math.isnan(actual), (actual, expected)
    elif expected == 0:
        assert actual == 0 and math.copysign(1.0, actual) == math.copysign(
            1.0, expected
        ), (actual, expected)
    else:
        assert actual == expected, (actual, expected)


def typed_types(target):
    return tuple(
        int if str(argument.type) == "int" else float
        for argument in target._schema.arguments
    )


def run_profiles():
    profiles = successful = failures = attempts = 0
    for name in NAMES:
        _, overload = name.split(".")
        target = getattr(torch.ops.aten.pow, overload)
        for kinds, samples in scalar_input_profiles(target):
            kinds = kinds or typed_types(target)
            compiler = DynamoCompiler(primary_registry=tosa.ops_registry)
            graph = scalar_fx(target, input_types=kinds)
            kernel = compiler.compile_scalar_fx(graph)
            assert kernel.lowered_targets == (str(target),)
            assert "llvm.call @pow" in kernel.ir
            guarded = overload != "Scalar_Scalar"
            assert bool(kernel.graph._runtime_assertion_messages) is guarded
            if guarded:
                assert kernel.graph._runtime_assertion_messages == (MESSAGE,)
                assert "llvm.cond_br" in kernel.ir
            digest = hashlib.sha256(kernel.ir.encode()).hexdigest()
            native = kernel._executor
            count = [0]

            def executor(*boxed, native=native, kinds=kinds, count=count):
                assert len(boxed) == len(kinds)
                for value, kind in zip(boxed, kinds):
                    assert value.dtype == (
                        torch.int64 if kind is int else torch.float64
                    )
                    assert tuple(value.shape) == (1,)
                count[0] += 1
                result = native(*boxed)
                assert len(result) == 1 and result[0].dtype == torch.float64
                assert tuple(result[0].shape) == (1,)
                return result

            kernel._executor = executor
            cases = list(samples) + list(
                itertools.product(
                    *(
                        INT_VALUES if kind is int else FLOAT_VALUES
                        for kind in kinds
                    )
                )
            )
            good = bad = 0
            recovery = tuple(2 if kind is int else 2.0 for kind in kinds)
            for values in cases:
                try:
                    expected = target(*values)
                except RuntimeError as error:
                    assert guarded and str(error) == MESSAGE, (
                        target,
                        values,
                        error,
                    )
                    before, before_attempt = kernel.call_count, count[0]
                    try:
                        with no_host_pow():
                            kernel(*values)
                    except RuntimeError as actual_error:
                        assert str(actual_error) == str(error)
                    else:
                        raise AssertionError(
                            (target, values, "missing runtime error")
                        )
                    assert (
                        kernel.call_count == before
                        and count[0] == before_attempt + 1
                    )
                    with no_host_pow():
                        actual = kernel(*recovery)
                    equal(actual, target(*recovery))
                    good += 1
                    bad += 1
                else:
                    with no_host_pow():
                        actual = kernel(*values)
                    equal(actual, expected)
                    good += 1
            assert kernel.call_count == good and count[0] == good + bad
            assert hashlib.sha256(kernel.ir.encode()).hexdigest() == digest
            if overload == "int_to_int":
                # The original 2.15 registration advertises int but pushes the
                # double returned by powWrapper, including fractional results.
                assert str(target._schema.returns[0].type) == "int"
                equal(kernel(2, -2), 0.25)
                good += 1
            profiles += 1
            successful += good
            failures += bad
            attempts += count[0]
            print(
                f"SCALAR_POW_PROFILE_PASS {name} input={'_'.join(kind.__name__ for kind in kinds)} calls={good} errors={bad}",
                flush=True,
            )
            if overload == "Scalar_Scalar":
                for invalid in (bool, complex):
                    try:
                        scalar_fx(target, input_types=(invalid, kinds[1]))
                    except UnsupportedScalarGraph:
                        pass
                    else:
                        raise AssertionError(
                            "Unverified generic pow type enabled"
                        )
    print(
        f"SCALAR_POW_RUNTIME_PASS targets={len(NAMES)} profiles={profiles} calls={successful} errors={failures} native_attempts={attempts}",
        flush=True,
    )


def run_composition():
    graph = torch.fx.Graph()
    a = graph.placeholder("a", type_expr=int)
    b = graph.placeholder("b", type_expr=int)
    c = graph.placeholder("c", type_expr=float)
    d = graph.placeholder("d", type_expr=float)
    first = graph.call_function(torch.ops.aten.pow.int_to_int, (a, b))
    shifted = graph.call_function(torch.ops.aten.add.float, (first, c))
    second = graph.call_function(torch.ops.aten.pow.float, (shifted, d))
    ieee = graph.call_function(torch.ops.aten.pow.Scalar_Scalar, (c, d))
    graph.output((first, shifted, second, ieee))
    module = torch.fx.GraphModule({}, graph)
    compiler = DynamoCompiler(primary_registry=tosa.ops_registry)
    kernel = compiler.compile_scalar_fx(module)
    assert kernel.graph._runtime_assertion_messages == (MESSAGE, MESSAGE)
    outcomes = []
    for values in (
        (2, -2, 0.5, 2.0),
        (0, -1, 0.5, 2.0),
        (2, -2, 0.5, 2.0),
        (2, -2, -0.25, -1.0),
        (2, -2, -0.25, 0.5),
        (-2, 3, -0.5, 3.0),
    ):
        try:
            expected = module(*values)
        except RuntimeError as error:
            before = kernel.call_count
            try:
                with no_host_pow():
                    kernel(*values)
            except RuntimeError as actual_error:
                assert str(actual_error) == str(error) == MESSAGE
            else:
                raise AssertionError("composed pow failed to raise")
            assert kernel.call_count == before
            outcomes.append("error")
        else:
            with no_host_pow():
                actual = kernel(*values)
            assert type(actual) is tuple and len(actual) == 4
            for result, reference in zip(actual, expected):
                equal(result, reference)
            outcomes.append("pass")
    assert outcomes == ["pass", "error", "pass", "error", "pass", "pass"]
    assert len(compiler.imported_graphs) == 1 and kernel.call_count == 4
    print("SCALAR_POW_COMPOSITION_PASS calls=4 errors=2", flush=True)


def run_literal_contracts():
    for overload in ("float", "Scalar_Scalar"):
        for zero in (0.0, -0.0):
            graph = torch.fx.Graph()
            anchor = graph.placeholder("anchor", type_expr=float)
            result = graph.call_function(
                getattr(torch.ops.aten.pow, overload), (zero, -1.0)
            )
            graph.output((result, anchor))
            kernel = DynamoCompiler(
                primary_registry=tosa.ops_registry
            ).compile_scalar_fx(torch.fx.GraphModule({}, graph))
            for value in (1.0, 2.0):
                if overload == "float":
                    try:
                        kernel(value)
                    except RuntimeError as error:
                        assert str(error) == MESSAGE
                    else:
                        raise AssertionError(
                            "literal guarded zero power accepted"
                        )
                else:
                    actual, returned_anchor = kernel(value)
                    equal(
                        actual,
                        getattr(torch.ops.aten.pow, overload)(zero, -1.0),
                    )
                    equal(returned_anchor, value)
    print("SCALAR_POW_LITERAL_PASS kernels=4 calls=4 errors=4", flush=True)


if __name__ == "__main__":
    run_profiles()
    run_composition()
    run_literal_contracts()
