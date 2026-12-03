# RUN: %PYTHON %s
"""C10 complex scalar arithmetic, mixed multiplication and angle contracts."""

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
    tuple(
        f"{name}.{overload}"
        for name in ("add", "sub")
        for overload in (
            "complex",
            "complex_float",
            "complex_int",
            "float_complex",
            "int_complex",
        )
    )
    + (
        "neg.complex",
        "add.default",
        "sub.default",
        "neg.Scalar",
        "angle.Scalar",
    )
    + tuple(
        "mul." + overload
        for overload in (
            "complex_float",
            "complex_int",
            "float_complex",
            "int_complex",
        )
    )
)
VALUES = (
    0.0,
    -0.0,
    1.0,
    -1.0,
    0.1,
    1e308,
    1e-300,
    math.inf,
    -math.inf,
    math.nan,
)
COMPLEX_VALUES = tuple(
    value
    for real in VALUES
    for value in (
        complex(real, -0.0),
        complex(0.75, real),
        complex(real, -real),
    )
)
INTEGER_VALUES = (
    0,
    1,
    -1,
    (1 << 53) + 1,
    -((1 << 53) + 1),
    (1 << 63) - 1,
    -(1 << 63),
)


@contextmanager
def no_host_complex():
    original = torch._ops.OpOverload.__call__
    atan2 = math.atan2

    def checked(target, *args, **kwargs):
        assert target._schema.name not in (
            "aten::add",
            "aten::sub",
            "aten::mul",
            "aten::neg",
            "aten::angle",
        ), target
        return original(target, *args, **kwargs)

    def blocked(*args):
        raise AssertionError("Python complex math fallback executed")

    torch._ops.OpOverload.__call__ = checked
    math.atan2 = blocked
    try:
        yield
    finally:
        torch._ops.OpOverload.__call__ = original
        math.atan2 = atan2


def equal_float(actual, expected):
    assert type(actual) is type(expected) is float
    if math.isnan(expected):
        assert math.isnan(actual), (actual, expected)
    elif expected == 0:
        assert actual == 0 and math.copysign(1.0, actual) == math.copysign(
            1.0, expected
        ), (actual, expected)
    else:
        assert actual == expected, (actual, expected)


def equal_value(actual, expected):
    assert type(actual) is type(expected), (actual, expected)
    if type(expected) is complex:
        equal_float(actual.real, expected.real)
        equal_float(actual.imag, expected.imag)
    elif type(expected) is int:
        assert actual == expected
    else:
        equal_float(actual, expected)


def components(value):
    return (value.real, value.imag) if type(value) is complex else (value,)


def complex_cases(kinds):
    if len(kinds) == 1:
        return [(value,) for value in COMPLEX_VALUES]
    if kinds == (complex, complex):
        return [
            pair
            for a, b in itertools.product(VALUES, repeat=2)
            for pair in (
                (complex(a, b), complex(b, 0.75)),
                (complex(a, b), complex(1.25, a)),
            )
        ]
    index = kinds.index(complex)
    real_values = INTEGER_VALUES if int in kinds else VALUES
    return [
        (value, scalar) if index == 0 else (scalar, value)
        for value in COMPLEX_VALUES
        for scalar in real_values
    ]


def typed_types(target):
    return tuple(
        complex
        if str(argument.type) == "complex"
        else int
        if str(argument.type) == "int"
        else float
        for argument in target._schema.arguments
    )


def check_complex_domains():
    calls = profiles_checked = 0
    representative = None
    for name in NAMES:
        packet, overload = name.split(".")
        target = getattr(getattr(torch.ops.aten, packet), overload)
        for kinds, samples in scalar_input_profiles(target):
            kinds = kinds or typed_types(target)
            if complex not in kinds:
                continue
            profiles_checked += 1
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
                compiler._ops_map == operation_map
                and compiler._ops_registry == registry
            )
            digest = hashlib.sha256(kernel.ir.encode()).hexdigest()
            real_result = packet == "angle"
            native = kernel._executor
            input_records, output_records = [], []

            def checked_executor(
                *boxed,
                native=native,
                kinds=kinds,
                real_result=real_result,
                input_records=input_records,
                output_records=output_records,
            ):
                assert len(boxed) == len(kinds)
                for value, kind in zip(boxed, kinds):
                    assert value.dtype == (
                        torch.int64 if kind is int else torch.float64
                    )
                    assert tuple(value.shape) == (
                        (2,) if kind is complex else (1,)
                    )
                input_records.append(
                    tuple(tuple(value.tolist()) for value in boxed)
                )
                actual = native(*boxed)
                assert len(actual) == 1 and actual[0].dtype == torch.float64
                assert tuple(actual[0].shape) == ((1,) if real_result else (2,))
                output_records.append(tuple(actual[0].tolist()))
                return actual

            kernel._executor = checked_executor
            cases = list(samples) + complex_cases(kinds)
            references = [target(*values) for values in cases]
            assert references[0] != references[1]
            for values, expected in zip(cases, references):
                with no_host_complex():
                    actual = kernel(*values)
                equal_value(actual, expected)
                for boxed, value in zip(input_records[-1], values):
                    for component, original in zip(boxed, components(value)):
                        equal_value(component, original)
                for component, original in zip(
                    output_records[-1], components(expected)
                ):
                    equal_float(component, original)
                calls += 1
            assert kernel.call_count == len(cases)
            assert hashlib.sha256(kernel.ir.encode()).hexdigest() == digest
            for index, kind in enumerate(kinds):
                if (
                    kind is complex
                    or str(target._schema.arguments[index].type) == "number"
                    or kind is int
                ):
                    values = list(samples[0])
                    values[index] = True
                    before = kernel.call_count
                    try:
                        kernel(*values)
                    except TypeError:
                        pass
                    else:
                        raise AssertionError(
                            (target, "unverified bool domain accepted")
                        )
                    assert kernel.call_count == before
            if representative is None and not real_result:
                representative = (kernel, samples[0])
            print(
                f"SCALAR_COMPLEX_PROFILE_PASS {name} input={'_'.join(kind.__name__ for kind in kinds)} calls={len(cases)}",
                flush=True,
            )
    # The public complex result must come from a correctly shaped f64 pair.
    kernel, values = representative
    native = kernel._executor
    for mode in ("dtype", "shape"):

        def wrong_buffer(*boxed, native=native, mode=mode):
            result = list(native(*boxed))
            result[0] = (
                result[0].to(torch.float32)
                if mode == "dtype"
                else result[0].reshape(1, 2)
            )
            return result

        kernel._executor = wrong_buffer
        before = kernel.call_count
        try:
            kernel(*values)
        except RuntimeError:
            pass
        else:
            raise AssertionError(
                ("invalid complex result buffer accepted", mode)
            )
        assert kernel.call_count == before
    kernel._executor = native
    print(
        f"SCALAR_COMPLEX_DOMAINS_PASS targets={len(NAMES)} profiles={profiles_checked} comparisons={calls}",
        flush=True,
    )


def check_complex_composition_and_held_domains():
    graph = torch.fx.Graph()
    a = graph.placeholder("a", type_expr=complex)
    integer = graph.placeholder("integer", type_expr=int)
    real = graph.placeholder("real", type_expr=float)
    summed = graph.call_function(torch.ops.aten.add.default, (a, integer))
    difference = graph.call_function(
        torch.ops.aten.sub.complex_float, (summed, real)
    )
    negated = graph.call_function(torch.ops.aten.neg.Scalar, (difference,))
    angle = graph.call_function(torch.ops.aten.angle.Scalar, (negated,))
    graph.output((a, summed, negated, angle))
    module = torch.fx.GraphModule({}, graph)
    kernel = DynamoCompiler(
        primary_registry=tosa.ops_registry
    ).compile_scalar_fx(module)
    for values in (
        (complex(0.1, -0.2), (1 << 53) + 1, 0.75),
        (complex(-0.0, -0.0), 0, -0.0),
        (complex(math.inf, math.nan), -(1 << 63), 1.25),
    ):
        expected = module(*values)
        with no_host_complex():
            actual = kernel(*values)
        assert type(actual) is tuple and len(actual) == len(expected)
        for result, reference in zip(actual, expected):
            equal_value(result, reference)
    for target, kinds in (
        (torch.ops.aten.mul.default, (complex, complex)),
        (torch.ops.aten.mul.complex, (complex, complex)),
        (torch.ops.aten.cos.Scalar, (complex,)),
    ):
        try:
            scalar_fx(target, input_types=kinds)
        except UnsupportedScalarGraph:
            pass
        else:
            raise AssertionError(
                ("unverified complex arithmetic enabled", target)
            )
    print(
        "SCALAR_COMPLEX_COMPOSITION_PASS calls=3 held_mul_cos=verified",
        flush=True,
    )


check_complex_domains()
check_complex_composition_and_held_domains()
