# RUN: %PYTHON %s
"""Original Scalar overloads, dynamic f64/i64 JIT, and no host/Tensor fallback."""

import hashlib
import math
from contextlib import contextmanager

import torch
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.ops import tosa
from buddy.compiler.scalar_runtime import (
    UnsupportedScalarGraph,
    scalar_fx,
    scalar_input_profiles,
    scalar_samples,
    supported_scalar_overloads,
)
from torch.utils._python_dispatch import TorchDispatchMode

_MATH_NAMES = {target._schema.name for target in supported_scalar_overloads()}


class NoTensorMath(TorchDispatchMode):
    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        assert function._schema.name not in _MATH_NAMES, function
        return function(*args, **(kwargs or {}))


@contextmanager
def no_host_math():
    original = torch._ops.OpOverload.__call__

    def checked(target, *args, **kwargs):
        assert target._schema.name not in _MATH_NAMES, target
        return original(target, *args, **kwargs)

    torch._ops.OpOverload.__call__ = checked
    try:
        with NoTensorMath():
            yield
    finally:
        torch._ops.OpOverload.__call__ = original


def equal_number(actual, expected, exact=False):
    if type(expected) is bool:
        assert type(actual) is bool and actual is expected, (actual, expected)
        return
    if type(expected) is complex:
        assert type(actual) is complex
        equal_number(actual.real, expected.real, exact=exact)
        equal_number(actual.imag, expected.imag, exact=exact)
        return
    if type(expected) is int:
        assert type(actual) is int and actual == expected, (actual, expected)
        return
    assert type(actual) is type(expected) is float
    if math.isnan(expected):
        assert math.isnan(actual)
    elif expected == 0:
        assert actual == 0 and math.copysign(1, actual) == math.copysign(
            1, expected
        )
    elif exact or math.isinf(expected):
        assert actual == expected, (actual, expected)
    else:
        assert math.isclose(actual, expected, rel_tol=1e-13, abs_tol=0.0), (
            actual,
            expected,
        )


def boundary_samples(target):
    """Exercise primitive-number semantics, rather than Python math wrappers."""
    if target._schema.name == "aten::pow":
        # Runtime errors and edge values are checked by the dedicated native
        # pow test, including the observed float result of int_to_int.
        return []
    argument_types = tuple(str(arg.type) for arg in target._schema.arguments)
    if argument_types == ("bool", "bool"):
        # Explicit bool FX placeholders require Python bool values. Numeric
        # binding coercions belong to rejected ABI tests, not this bool kernel.
        return [(False, False), (False, True), (True, False), (True, True)]
    if argument_types == ("List[float]",):
        # A dedicated gate covers lengths and ordered summation.
        return []
    if "complex" in argument_types:
        if str(target) != "aten.angle.complex":
            # New complex-result schemas get dedicated typed-domain stress
            # cases in test_scalar_complex_domains.py below.
            return []
        return [
            (complex(real, imaginary),)
            for real in (0.0, -0.0, 1.0, -1.0, math.inf, -math.inf, math.nan)
            for imaginary in (
                0.0,
                -0.0,
                1.0,
                -1.0,
                math.inf,
                -math.inf,
                math.nan,
            )
        ]
    if "int" in argument_types:
        integers = (
            -(1 << 63),
            (1 << 63) - 1,
            (1 << 53) + 1,
            -((1 << 53) + 1),
            0,
            1,
            -1,
        )
        if len(argument_types) == 1:
            cases = [(value,) for value in integers]
            name = str(target)
            if name == "aten.expm1.int":
                # Every integer exponent between double underflow/overflow;
                # outside this interval the result is exactly -1 or +inf.
                cases += [(value,) for value in range(-746, 711)]
            if name == "aten.log1p.int":
                cases += [(value,) for value in range(-2, 1025)]
                cases += [
                    (value,)
                    for exponent in range(1, 63)
                    for value in (
                        (1 << exponent) - 1,
                        1 << exponent,
                        (1 << exponent) + 1,
                    )
                    if value < (1 << 63)
                ]
            if name == "aten.lgamma.int":
                cases += [
                    (-100,),
                    (-3,),
                    (-2,),
                    (2,),
                    (3,),
                    (4,),
                    (10,),
                    (100,),
                ]
            return cases
        if argument_types == ("int", "int"):
            extra = []
            if str(target._schema.returns[0].type) == "int":
                extra = [
                    ((1 << 63) - 1, 1),
                    (-(1 << 63), -1),
                    ((1 << 63) - 1, (1 << 63) - 1),
                    (-(1 << 63), -(1 << 63)),
                    ((1 << 63) - 1, 2),
                    (-(1 << 63), 0),
                    (-48, 18),
                    (48, -18),
                    (-48, -18),
                ]
            return extra + [
                (-(1 << 63), (1 << 63) - 1),
                ((1 << 63) - 1, -(1 << 63)),
                ((1 << 53) + 1, 3),
                (-((1 << 53) + 1), -3),
                (0, 0),
                (0, 1),
                (0, -1),
                (1, 0),
                (-1, 0),
                (5, 2),
                (-5, 2),
                (5, -2),
                (-5, -2),
            ]
        cases = [
            tuple(value if kind == "int" else 0.75 for kind in argument_types)
            for value in integers
        ]
        cases += [
            tuple(0 if kind == "int" else value for kind in argument_types)
            for value in (0.0, -0.0, float("inf"), -float("inf"), float("nan"))
        ]
        cases += [
            tuple(
                (1 << 53) + 1 if kind == "int" else -float(1 << 53)
                for kind in argument_types
            )
        ]
        return cases
    if len(target._schema.arguments) == 2:
        cases = [
            (0.1, 0.2),
            (1e-300, 0.3),
            (-1e-300, -0.3),
            (0.0, 0.0),
            (-0.0, 0.0),
            (0.0, -0.0),
            (-0.0, -0.0),
            (1.0, 0.0),
            (1.0, -0.0),
            (float("inf"), 1.0),
            (-float("inf"), 1.0),
            (1.0, float("inf")),
            (1.0, -float("inf")),
            (float("nan"), 2.0),
            (-float("nan"), 2.0),
            (1.0, float("nan")),
            (1.0, -float("nan")),
        ]
    else:
        cases = [
            (0.0,),
            (-0.0,),
            (1e-20,),
            (-1e-20,),
            (1e-300,),
            (-1e-300,),
            (float("inf"),),
            (-float("inf"),),
            (float("nan"),),
            (-float("nan"),),
        ]
    additional = {
        "aten.sqrt.float": [(-1.0,), (2.0,)],
        "aten.expm1.float": [
            (5e-324,),
            (-5e-324,),
            (-746.0,),
            (-745.0,),
            (710.0,),
            (1e300,),
        ],
        "aten.log1p.float": [
            (5e-324,),
            (-5e-324,),
            (-1.0,),
            (math.nextafter(-1.0, 0.0),),
            (math.nextafter(-1.0, -math.inf),),
            (1e300,),
        ],
        "aten.lgamma.float": [
            (-100.0,),
            (-3.0,),
            (-1.5,),
            (-0.5,),
            (1.0,),
            (2.0,),
            (3.0,),
            (10.0,),
            (100.0,),
            (1e300,),
        ],
        "aten.sin.float": [(1e20,), (1e300,)],
        "aten.cos.float": [(1e20,), (1e300,)],
        "aten.exp.float": [(-745.0,), (1000.0,)],
        "aten.acos.float": [(-1.0,), (1.0,), (-2.0,), (2.0,)],
        "aten.asin.float": [(-1.0,), (1.0,), (-2.0,), (2.0,)],
        "aten.acosh.float": [(1.0,), (1.0 + 2.0**-52,), (1e300,), (-1.0,)],
        "aten.atanh.float": [(-1.0,), (1.0,), (-2.0,), (2.0,)],
        "aten.atan2.float": [
            (float("inf"), float("inf")),
            (float("inf"), -float("inf")),
            (-float("inf"), float("inf")),
            (-float("inf"), -float("inf")),
        ],
        "aten.cosh.float": [(1000.0,), (-1000.0,)],
        "aten.sinh.float": [(1000.0,), (-1000.0,)],
        "aten.log.float": [(1e-300,), (1e300,), (-1.0,)],
        "aten.log10.float": [(1e-300,), (1e300,), (-1.0,)],
        "aten.log.float_float": [
            (2.5, 1.0),
            (1.0, 1.0),
            (2.0, 0.0),
            (2.0, -1.0),
            (-1.0, 2.0),
            (0.0, 2.0),
        ],
        "aten.fmod.float": [(5.5, 2.0), (-5.5, 2.0), (5.5, -2.0), (-5.5, -2.0)],
        "aten.remainder.float": [
            (5.5, 2.0),
            (-5.5, 2.0),
            (5.5, -2.0),
            (-5.5, -2.0),
        ],
        "aten.round.float": [
            (0.5,),
            (1.5,),
            (2.5,),
            (-0.5,),
            (-1.5,),
            (-2.5,),
            (1e300,),
        ],
    }
    return cases + additional.get(str(target), [])


def check_enabled_contracts():
    # These exact overloads have no Python ZeroDivisionError: the upstream C++
    # typed-number registrations use double division/fmod and return inf/nan.
    assert math.isinf(torch.ops.aten.div.float(1.0, 0.0))
    assert math.isnan(torch.ops.aten.fmod.float(1.0, 0.0))
    assert math.isnan(torch.ops.aten.remainder.float(1.0, 0.0))
    assert math.isinf(torch.ops.aten.log.float_float(2.0, 1.0))
    assert math.isnan(torch.ops.aten.log.float_float(1.0, 1.0))
    enabled = set(supported_scalar_overloads())
    for name, overload in (("pow", "complex"),):
        target = getattr(getattr(torch.ops.aten, name, None), overload, None)
        if target is not None:
            assert target not in enabled, target
            try:
                scalar_fx(target)
            except UnsupportedScalarGraph:
                continue
            raise AssertionError(
                f"Unverified Scalar contract was enabled: {target}"
            )
    print("SCALAR_ENABLED_CONTRACT_PASS")


def check_dynamic():
    calls = 0
    errors = 0
    native_attempts = 0
    for target in supported_scalar_overloads():
        compiler = DynamoCompiler(primary_registry=tosa.ops_registry)
        operation_map = dict(compiler._ops_map)
        lowering_registry = dict(compiler._ops_registry)
        graph = scalar_fx(target)
        original_targets = [
            node.target
            for node in graph.graph.nodes
            if node.op == "call_function"
        ]
        assert original_targets == [target]
        compilations = []
        original_compile = compiler._dynamo_run_for_graph

        def compile_once(
            value, compilations=compilations, original_compile=original_compile
        ):
            compilations.append(value)
            return original_compile(value)

        compiler._dynamo_run_for_graph = compile_once
        kernel = compiler.compile_scalar_fx(graph)
        assert compiler._ops_map == operation_map
        assert compiler._ops_registry == lowering_registry
        assert kernel.lowered_targets == (str(target),)
        assert len(compilations) == 1
        digest = hashlib.sha256(kernel.ir.encode()).hexdigest()
        # Public runtime behavior is authoritative for the known PyTorch
        # pow.int_to_int schema/return discrepancy.
        result_type = type(target(*scalar_samples(target)[0]))
        result_is_int = result_type is int
        argument_types = tuple(
            str(arg.type) for arg in target._schema.arguments
        )
        rounded_integer = str(target) in {
            "aten.ceil.float",
            "aten.ceil.int",
            "aten.floor.float",
            "aten.floor.int",
        }
        assert "llvm.load" in kernel.ir
        if result_is_int:
            assert "i64" in kernel.ir
            if rounded_integer:
                # The original ATen registrations round a C double and then
                # return int64, including the typed int input variants.
                assert "llvm.fptosi" in kernel.ir
                assert ("llvm.sitofp" in kernel.ir) == ("int" in argument_types)
            else:
                # Wrapping integer arithmetic must remain exact i64 IR.
                assert "llvm.sitofp" not in kernel.ir
                assert "llvm.fptosi" not in kernel.ir
        elif result_type is bool:
            assert "i1" in kernel.ir
            assert "llvm.fptosi" not in kernel.ir
            if all(kind in {"int", "bool"} for kind in argument_types):
                assert "llvm.sitofp" not in kernel.ir
            elif "int" in argument_types:
                assert "llvm.sitofp" in kernel.ir
            if all(kind == "bool" for kind in argument_types):
                assert "f64" not in kernel.ir
        else:
            assert "f64" in kernel.ir
        if "int" in argument_types and result_type not in (int, bool):
            assert "llvm.sitofp" in kernel.ir
        for index, kind in enumerate(argument_types):
            expected_dtype = {
                "int": torch.int64,
                "bool": torch.bool,
            }.get(kind, torch.float64)
            assert (
                kernel.graph._runtime_inputs_ref[index].dtype == expected_dtype
            )
            if kind in {"int", "float", "bool"}:
                assert kernel.graph._runtime_inputs_ref[index].numel() == 1
            elif kind == "complex":
                assert kernel.graph._runtime_inputs_ref[index].numel() == 2
        original_executor = kernel._executor
        boxed_calls = []

        def checked_executor(
            *boxed, original_executor=original_executor, boxed_calls=boxed_calls
        ):
            boxed_calls.append(
                tuple(
                    (
                        value.dtype,
                        value.item()
                        if value.numel() == 1
                        else tuple(value.tolist()),
                    )
                    for value in boxed
                )
            )
            return original_executor(*boxed)

        kernel._executor = checked_executor
        cases = list(scalar_samples(target)) + boundary_samples(target)
        expected = []
        successful_values = []
        for values in cases:
            try:
                reference = target(*values)
            except Exception as error:
                expected.append(("error", error))
            else:
                expected.append(("value", reference))
                successful_values.append(reference)
        assert any(
            value != successful_values[0] for value in successful_values[1:]
        )
        target_errors = 0
        successful_calls = 0
        for values, (outcome, reference) in zip(cases, expected):
            if outcome == "error":
                before_calls = kernel.call_count
                before_native = len(boxed_calls)
                try:
                    with no_host_math():
                        kernel(*values)
                except type(reference) as error:
                    assert str(error) == str(reference)
                else:
                    raise AssertionError((target, values, "CPU error accepted"))
                assert len(boxed_calls) == before_native + 1
                assert kernel.call_count == before_calls
                errors += 1
                target_errors += 1
                continue
            with no_host_math():
                actual = kernel(*values)
            for index, kind in enumerate(argument_types):
                if kind in {"int", "bool"}:
                    assert boxed_calls[-1][index] == (
                        torch.int64 if kind == "int" else torch.bool,
                        values[index],
                    )
            equal_number(
                actual,
                reference,
                exact=str(target)
                in ("aten.expm1.float", "aten.log1p.float", "aten.lgamma.float")
                or target._schema.name
                in (
                    "aten::add",
                    "aten::sub",
                    "aten::mul",
                    "aten::neg",
                    "aten::div",
                    "aten::fmod",
                    "aten::remainder",
                    "aten::angle",
                    "aten::copysign",
                    "aten::round",
                    "aten::lgamma",
                ),
            )
            if target._schema.name == "aten::copysign":
                assert math.copysign(1.0, actual) == math.copysign(
                    1.0, reference
                )
            calls += 1
            successful_calls += 1
        native_attempts += len(cases)
        assert len(compilations) == 1
        assert len(boxed_calls) == len(cases)
        assert kernel.call_count == successful_calls
        for index, kind in enumerate(argument_types):
            if kind not in {"int", "bool"}:
                continue
            invalid_values = (
                (True, 3.0, 1 << 63, -(1 << 63) - 1)
                if kind == "int"
                else (0, 1, 0.0, 1.0, complex(0.0, 0.0))
            )
            for invalid in invalid_values:
                inputs = list(cases[0])
                inputs[index] = invalid
                before = len(boxed_calls)
                try:
                    kernel(*inputs)
                except (TypeError, OverflowError):
                    pass
                else:
                    raise AssertionError(
                        (target, invalid, f"invalid {kind} ABI input accepted")
                    )
                assert len(boxed_calls) == before
        assert kernel.call_count == successful_calls
        assert hashlib.sha256(kernel.ir.encode()).hexdigest() == digest
        print(
            f"SCALAR_TARGET_PASS {target} calls={successful_calls} "
            f"errors={target_errors} native_attempts={len(cases)}",
            flush=True,
        )
    print(
        f"SCALAR_RUNTIME_PASS targets={len(supported_scalar_overloads())} calls={calls}"
    )
    print(
        f"SCALAR_RUNTIME_ERROR_CONTRACT_PASS errors={errors} "
        f"native_attempts={native_attempts}"
    )


def check_graph_contract():
    graph = torch.fx.Graph()
    a = graph.placeholder("a", type_expr=float)
    b = graph.placeholder("b", type_expr=float)
    c = graph.placeholder("c", type_expr=float)
    summed = graph.call_function(torch.ops.aten.add.float, (a, b))
    multiplied = graph.call_function(torch.ops.aten.mul.float, (summed, c))
    result = graph.call_function(torch.ops.aten.sub.float, (multiplied, a))
    graph.output((summed, result))
    module = torch.fx.GraphModule({}, graph)
    compiler = DynamoCompiler(primary_registry=tosa.ops_registry)
    kernel = compiler.compile_scalar_fx(module)
    assert kernel.lowered_targets == (
        "aten.add.float",
        "aten.mul.float",
        "aten.sub.float",
    )
    assert [
        node._scalar_runtime_target
        for node in kernel.graph.body
        if hasattr(node, "_scalar_runtime_target")
    ] == list(kernel.lowered_targets)
    for values in ((0.75, 2.5, 1.25), (-1.25, -0.5, 2.0)):
        expected = module(*values)
        with no_host_math():
            actual = kernel(*values)
        assert type(actual) is tuple and len(actual) == 2
        for value, reference in zip(actual, expected):
            equal_number(value, reference, exact=True)

    for output in ((), 3.0):
        invalid = torch.fx.Graph()
        left = invalid.placeholder("left", type_expr=float)
        right = invalid.placeholder("right", type_expr=float)
        invalid.call_function(torch.ops.aten.add.float, (left, right))
        invalid.output(output)
        try:
            compiler.compile_scalar_fx(torch.fx.GraphModule({}, invalid))
        except UnsupportedScalarGraph:
            continue
        raise AssertionError("Host literals/empty Scalar results were accepted")
    invalid = torch.fx.Graph()
    left = invalid.placeholder("left", type_expr=float)
    right = invalid.placeholder("right", type_expr=float)
    result = invalid.call_function(torch.ops.aten.add.Tensor, (left, right))
    invalid.output(result)
    try:
        compiler.compile_scalar_fx(torch.fx.GraphModule({}, invalid))
    except UnsupportedScalarGraph:
        pass
    else:
        raise AssertionError("An unrelated Tensor overload was accepted")
    print("SCALAR_GRAPH_CONTRACT_PASS")


def check_integer_graph_contract():
    graph = torch.fx.Graph()
    a = graph.placeholder("a", type_expr=int)
    b = graph.placeholder("b", type_expr=float)
    c = graph.placeholder("c", type_expr=int)
    summed = graph.call_function(torch.ops.aten.add.int_float, (a, b))
    product = graph.call_function(torch.ops.aten.mul.float_int, (summed, c))
    result = graph.call_function(torch.ops.aten.sub.int_float, (a, product))
    graph.output((summed, product, result))
    module = torch.fx.GraphModule({}, graph)
    compiler = DynamoCompiler(primary_registry=tosa.ops_registry)
    kernel = compiler.compile_scalar_fx(module)
    assert kernel.lowered_targets == (
        "aten.add.int_float",
        "aten.mul.float_int",
        "aten.sub.int_float",
    )
    assert "llvm.sitofp" in kernel.ir
    for values in (((1 << 53) + 1, 0.75, -3), (-(1 << 63), -0.5, 2)):
        expected = module(*values)
        with no_host_math():
            actual = kernel(*values)
        assert type(actual) is tuple and len(actual) == 3
        for value, reference in zip(actual, expected):
            equal_number(value, reference, exact=True)

    # Typed integer literals must stay integer until the native SIToFP; using
    # float(value) while constructing a graph would discard >2**53 bits early.
    graph = torch.fx.Graph()
    a = graph.placeholder("a", type_expr=int)
    summed = graph.call_function(torch.ops.aten.add.int_float, (a, 0.25))
    result = graph.call_function(
        torch.ops.aten.mul.float_int, (summed, (1 << 53) + 1)
    )
    graph.output((summed, result))
    module = torch.fx.GraphModule({}, graph)
    kernel = compiler.compile_scalar_fx(module)
    literals = [
        node for node in kernel.graph.body if hasattr(node, "literal_type")
    ]
    assert [(node.literal_type, node.literal_value) for node in literals] == [
        (float, 0.25),
        (int, (1 << 53) + 1),
    ]
    for values in ((2,), ((1 << 53) + 1,)):
        expected = module(*values)
        with no_host_math():
            actual = kernel(*values)
        for value, reference in zip(actual, expected):
            equal_number(value, reference, exact=True)

    graph = torch.fx.Graph()
    a = graph.placeholder("a", type_expr=float)
    b = graph.placeholder("b", type_expr=float)
    result = graph.call_function(torch.ops.aten.add.int_float, (a, b))
    graph.output(result)
    try:
        compiler.compile_scalar_fx(torch.fx.GraphModule({}, graph))
    except UnsupportedScalarGraph:
        pass
    else:
        raise AssertionError(
            "A float FX value was accepted for an int argument"
        )

    graph = torch.fx.Graph()
    a = graph.placeholder("a", type_expr=int)
    b = graph.placeholder("b", type_expr=float)
    result = graph.call_function(torch.ops.aten.add.int_float, (a, b))
    graph.output((a, result))
    module = torch.fx.GraphModule({}, graph)
    kernel = compiler.compile_scalar_fx(module)
    for values in (((1 << 53) + 1, 0.75), (-(1 << 63), -0.5)):
        expected = module(*values)
        with no_host_math():
            actual = kernel(*values)
        assert type(actual[0]) is int and type(actual[1]) is float
        for value, reference in zip(actual, expected):
            equal_number(value, reference, exact=True)
    print("SCALAR_INTEGER_GRAPH_CONTRACT_PASS")


def check_i64_result_contract():
    graph = torch.fx.Graph()
    a = graph.placeholder("a", type_expr=int)
    b = graph.placeholder("b", type_expr=int)
    c = graph.placeholder("c", type_expr=int)
    summed = graph.call_function(torch.ops.aten.add.int, (a, b))
    product = graph.call_function(torch.ops.aten.mul.int, (summed, c))
    difference = graph.call_function(torch.ops.aten.sub.int, (product, a))
    result = graph.call_function(torch.ops.aten.neg.int, (difference,))
    graph.output((summed, product, result))
    module = torch.fx.GraphModule({}, graph)
    compiler = DynamoCompiler(primary_registry=tosa.ops_registry)
    kernel = compiler.compile_scalar_fx(module)
    assert "llvm.sitofp" not in kernel.ir
    assert "llvm.fptosi" not in kernel.ir
    for values in (
        ((1 << 53) + 1, 2, -3),
        ((1 << 63) - 1, 1, -1),
        (-(1 << 63), -1, 2),
    ):
        expected = module(*values)
        with no_host_math():
            actual = kernel(*values)
        assert type(actual) is tuple and len(actual) == 3
        for value, reference in zip(actual, expected):
            equal_number(value, reference, exact=True)
    # Reuse the actual native callable; a corrupted buffer dtype must not be
    # silently rounded or granted integer-result evidence by the ABI adapter.
    original_executor = kernel._executor

    def wrong_dtype(*values):
        actual = list(original_executor(*values))
        actual[0] = actual[0].to(torch.float64)
        return actual

    kernel._executor = wrong_dtype
    before = kernel.call_count
    try:
        kernel(3, 2, -1)
    except RuntimeError as error:
        assert "invalid typed buffer" in str(error)
    else:
        raise AssertionError("A float buffer was accepted for an i64 result")
    assert kernel.call_count == before
    kernel._executor = original_executor
    print("SCALAR_I64_RESULT_CONTRACT_PASS")


def check_libm_symbol_contract():
    graph = torch.fx.Graph()
    a = graph.placeholder("a", type_expr=int)
    b = graph.placeholder("b", type_expr=int)
    first = graph.call_function(torch.ops.aten.lgamma.int, (a,))
    second = graph.call_function(torch.ops.aten.lgamma.int, (b,))
    graph.output((first, second))
    module = torch.fx.GraphModule({}, graph)
    compiler = DynamoCompiler(primary_registry=tosa.ops_registry)
    kernel = compiler.compile_scalar_fx(module)
    assert kernel.lowered_targets == ("aten.lgamma.int", "aten.lgamma.int")
    assert kernel.ir.count("llvm.func @lgamma(") == 1
    assert "_mlir_ciface_lgamma" not in kernel.ir
    assert "llvm.sitofp" in kernel.ir
    assert all(
        value.dtype == torch.int64 for value in kernel.graph._runtime_inputs_ref
    )
    for values in ((3, 4), ((1 << 53) + 1, (1 << 63) - 1)):
        reference = module(*values)
        with no_host_math():
            actual = kernel(*values)
        assert type(actual) is tuple and len(actual) == 2
        for value, expected in zip(actual, reference):
            equal_number(value, expected, exact=True)
    print("SCALAR_LIBM_SYMBOL_CONTRACT_PASS")


check_enabled_contracts()
check_dynamic()
check_graph_contract()
check_integer_graph_contract()
check_libm_symbol_contract()

check_i64_result_contract()


def check_libm_float_contract():
    compiler = DynamoCompiler(primary_registry=tosa.ops_registry)
    for name in ("expm1", "log1p", "lgamma"):
        target = getattr(torch.ops.aten, name).float
        graph = torch.fx.Graph()
        a = graph.placeholder("a", type_expr=float)
        b = graph.placeholder("b", type_expr=float)
        first = graph.call_function(target, (a,))
        second = graph.call_function(target, (b,))
        graph.output((first, second))
        module = torch.fx.GraphModule({}, graph)
        kernel = compiler.compile_scalar_fx(module)
        assert kernel.ir.count(f"llvm.func @{name}(") == 1
        assert f"_mlir_ciface_{name}" not in kernel.ir
        assert kernel.lowered_targets == (str(target), str(target))
        for values in ((1e-300, -0.0), (0.75, 2.5)):
            reference = module(*values)
            with no_host_math():
                actual = kernel(*values)
            for value, expected in zip(actual, reference):
                equal_number(value, expected, exact=True)
    print("SCALAR_LIBM_FLOAT_CONTRACT_PASS")


check_libm_float_contract()


def check_generic_real_contract():
    targets = [
        target
        for target in supported_scalar_overloads()
        if str(target._schema.returns[0].type) == "number"
        and len(target._schema.arguments) == 1
    ]
    calls = 0
    for target in targets:
        for input_types, samples in scalar_input_profiles(target):
            if input_types[0] not in (int, float):
                continue
            kind = input_types[0]
            graph = scalar_fx(target, input_types=input_types)
            assert [
                node.target
                for node in graph.graph.nodes
                if node.op == "call_function"
            ] == [target]
            kernel = DynamoCompiler(
                primary_registry=tosa.ops_registry
            ).compile_scalar_fx(graph)
            digest = hashlib.sha256(kernel.ir.encode()).hexdigest()
            if kind is int:
                extras = [
                    (value,)
                    for value in (
                        -(1 << 63),
                        (1 << 63) - 1,
                        (1 << 53) + 1,
                        -((1 << 53) + 1),
                        (1 << 40) + 1,
                        -((1 << 40) + 1),
                        -3,
                        -1,
                        0,
                        1,
                        3,
                    )
                ]
            else:
                extras = [
                    (value,)
                    for value in (
                        0.0,
                        -0.0,
                        1e-300,
                        -1e-300,
                        5e-324,
                        -5e-324,
                        float("inf"),
                        -float("inf"),
                        float("nan"),
                        -float("nan"),
                        -3.0,
                        -1.0,
                        -0.75,
                        0.25,
                        0.75,
                        1.0,
                        3.0,
                        1e300,
                    )
                ]
            cases = list(samples) + extras
            for values in cases:
                expected = target(*values)
                with no_host_math():
                    actual = kernel(*values)
                equal_number(actual, expected, exact=True)
                calls += 1
            assert kernel.call_count == len(cases)
            assert hashlib.sha256(kernel.ir.encode()).hexdigest() == digest
            for invalid in (
                True,
                complex(0.75, 0.25),
                2.0 if kind is int else 2,
            ):
                before = kernel.call_count
                try:
                    kernel(invalid)
                except (TypeError, OverflowError):
                    pass
                else:
                    raise AssertionError(
                        (
                            target,
                            kind,
                            invalid,
                            "wrong Scalar input domain accepted",
                        )
                    )
                assert kernel.call_count == before
            print(
                f"SCALAR_REAL_PROFILE_PASS {target} input={kind.__name__} calls={len(cases)}",
                flush=True,
            )
        unverified_types = (
            (bool,)
            if str(target) in ("aten.neg.Scalar", "aten.angle.Scalar")
            else (bool, complex)
        )
        for invalid_type in unverified_types:
            try:
                scalar_fx(target, input_types=(invalid_type,))
            except UnsupportedScalarGraph:
                pass
            else:
                raise AssertionError(
                    (target, "unverified Scalar type accepted", invalid_type)
                )
    # Result type/rounding has to survive composition, not only standalone ops.
    graph = torch.fx.Graph()
    value = graph.placeholder("value", type_expr=int)
    first = graph.call_function(torch.ops.aten.neg.Scalar, (value,))
    second = graph.call_function(torch.ops.aten.round.Scalar, (first,))
    third = graph.call_function(torch.ops.aten.neg.Scalar, (second,))
    graph.output((first, second, third))
    module = torch.fx.GraphModule({}, graph)
    kernel = DynamoCompiler(
        primary_registry=tosa.ops_registry
    ).compile_scalar_fx(module)
    for values in (((1 << 53) + 1,), (-(1 << 63),), ((1 << 63) - 1,)):
        expected = module(*values)
        with no_host_math():
            actual = kernel(*values)
        assert type(actual[0]) is int
        assert type(actual[1]) is type(actual[2]) is float
        for value, reference in zip(actual, expected):
            equal_number(value, reference, exact=True)
        calls += 1
    print(
        f"SCALAR_REAL_CONTRACT_PASS targets={len(targets)} profiles={2 * len(targets)} calls={calls}"
    )


check_generic_real_contract()
