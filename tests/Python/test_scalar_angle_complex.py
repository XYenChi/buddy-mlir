# RUN: %PYTHON %s
"""Original angle.complex through paired-f64 input ABI and actual CPU JIT."""

import cmath
import hashlib
import math
import platform
from contextlib import contextmanager

import torch
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.ops import tosa
from buddy.compiler.scalar_runtime import (
    UnsupportedScalarGraph,
    scalar_fx,
    scalar_samples,
)


@contextmanager
def no_host_angle():
    original_op = torch._ops.OpOverload.__call__
    original_atan2 = math.atan2
    original_cos = cmath.cos

    def checked(target, *args, **kwargs):
        assert target._schema.name not in {
            "aten::angle",
            "aten::atan2",
            "aten::cos",
        }, target
        return original_op(target, *args, **kwargs)

    def blocked_atan2(*args):
        raise AssertionError("Python math.atan2 fallback executed")

    def blocked_cos(*args):
        raise AssertionError("Python cmath.cos fallback executed")

    torch._ops.OpOverload.__call__ = checked
    math.atan2 = blocked_atan2
    cmath.cos = blocked_cos
    try:
        yield
    finally:
        torch._ops.OpOverload.__call__ = original_op
        math.atan2 = original_atan2
        cmath.cos = original_cos


def equal_component(actual, expected):
    assert type(actual) is type(expected) is float
    if math.isnan(expected):
        assert math.isnan(actual)
    elif expected == 0:
        assert actual == 0 and math.copysign(1.0, actual) == math.copysign(
            1.0, expected
        ), (actual, expected)
    else:
        assert actual == expected, (actual, expected)


def check_angle_complex():
    target = torch.ops.aten.angle.complex
    fx = scalar_fx(target)
    assert [
        node.target for node in fx.graph.nodes if node.op == "call_function"
    ] == [target]
    compiler = DynamoCompiler(primary_registry=tosa.ops_registry)
    operation_map, registry = (
        dict(compiler._ops_map),
        dict(compiler._ops_registry),
    )
    kernel = compiler.compile_scalar_fx(fx)
    assert (
        compiler._ops_map == operation_map
        and compiler._ops_registry == registry
    )
    assert kernel.lowered_targets == ("aten.angle.complex",)
    assert len(kernel.graph._runtime_inputs_ref) == 1
    prototype = kernel.graph._runtime_inputs_ref[0]
    assert prototype.dtype == torch.float64 and tuple(prototype.shape) == (2,)
    assert "llvm.load" in kernel.ir and "f64" in kernel.ir
    assert "llvm.fptrunc" not in kernel.ir
    digest = hashlib.sha256(kernel.ir.encode()).hexdigest()
    native = kernel._executor
    boxed_calls = []

    def checked_executor(*boxed):
        assert len(boxed) == 1 and boxed[0].dtype == torch.float64
        assert tuple(boxed[0].shape) == (2,)
        boxed_calls.append(tuple(boxed[0].tolist()))
        return native(*boxed)

    kernel._executor = checked_executor
    values = (0.0, -0.0, 1.0, -1.0, math.inf, -math.inf, math.nan, -math.nan)
    cases = [args[0] for args in scalar_samples(target)]
    cases += [
        complex(real, imaginary) for real in values for imaginary in values
    ]
    cases += [
        complex(real, imaginary)
        for real, imaginary in (
            (1e308, 1e308),
            (-1e308, 1e308),
            (1e-300, -1e-300),
            (-1e-300, 1e-300),
            (5e-324, 5e-324),
            (-5e-324, -5e-324),
            (1e308, 1e-300),
            (1e-300, 1e308),
        )
    ]
    cases += [complex(1.0, 0.0), complex(0.0, 1.0)]
    references = [target(value) for value in cases]
    assert references[0] != references[1]
    for value, reference in zip(cases, references):
        with no_host_angle():
            actual = kernel(value)
        equal_component(actual, reference)
        for component, expected in zip(
            boxed_calls[-1], (value.real, value.imag)
        ):
            equal_component(component, expected)
    assert kernel.call_count == len(cases)
    assert hashlib.sha256(kernel.ir.encode()).hexdigest() == digest
    for invalid in (1.0, 1, True, torch.tensor([1j])):
        before = kernel.call_count
        try:
            kernel(invalid)
        except TypeError:
            pass
        else:
            raise AssertionError(
                ("unsupported complex input domain accepted", type(invalid))
            )
        assert kernel.call_count == before
    print(f"SCALAR_ANGLE_COMPLEX_PASS targets=1 cases={len(cases)}", flush=True)


def check_literal_and_real_only_contract():
    target = torch.ops.aten.angle.complex
    compiler = DynamoCompiler(primary_registry=tosa.ops_registry)
    graph = torch.fx.Graph()
    value = graph.placeholder("value", type_expr=complex)
    dynamic = graph.call_function(target, (value,))
    literal = graph.call_function(target, (complex(-0.0, -0.0),))
    verify_typed_cos = (
        platform.system() == "Linux" and platform.machine() == "riscv64"
    )
    outputs = (dynamic, literal)
    if verify_typed_cos:
        outputs += (graph.call_function(torch.ops.aten.cos.complex, (value,)),)
    graph.output(outputs)
    module = torch.fx.GraphModule({}, graph)
    kernel = compiler.compile_scalar_fx(module)
    assert kernel.ir.count("llvm.func @atan2(") == 1
    if verify_typed_cos:
        assert kernel.ir.count("llvm.func @ccos(") == 1
    for value in (complex(0.75, 0.25), complex(-1.25, -0.5)):
        expected = module(value)
        with no_host_angle():
            actual = kernel(value)
        assert type(actual) is tuple and len(actual) == len(expected)
        for result, reference in zip(actual[:2], expected[:2]):
            equal_component(result, reference)
        if verify_typed_cos:
            result, reference = actual[2], expected[2]
            assert type(result) is type(reference) is complex
            assert math.isclose(result.real, reference.real, rel_tol=2e-13)
            assert math.isclose(result.imag, reference.imag, rel_tol=2e-13)
    assert kernel.call_count == 2
    rejected = (torch.ops.aten.cos.Scalar, torch.ops.aten.angle.float)
    if not verify_typed_cos:
        rejected += (torch.ops.aten.cos.complex,)
    for target in rejected:
        graph = torch.fx.Graph()
        value = graph.placeholder("value", type_expr=complex)
        result = graph.call_function(target, (value,))
        graph.output(result)
        try:
            compiler.compile_scalar_fx(torch.fx.GraphModule({}, graph))
        except UnsupportedScalarGraph:
            pass
        else:
            raise AssertionError(
                ("unsupported complex argument was accepted", target)
            )
    try:
        scalar_fx(torch.ops.aten.cos.Scalar, input_types=(complex,))
    except UnsupportedScalarGraph:
        pass
    else:
        raise AssertionError("Generic complex Scalar profile was enabled")
    print(
        f"SCALAR_ANGLE_COMPLEX_CONTRACT_PASS calls=2 "
        f"typed_cos_calls={2 if verify_typed_cos else 0} rejects={len(rejected)}",
        flush=True,
    )


def check_atan2_literal_callbacks():
    calls = 0
    for overload in ("float", "int", "float_int", "int_float", "Scalar_Scalar"):
        target = getattr(torch.ops.aten.atan2, overload)
        types = [str(argument.type) for argument in target._schema.arguments]
        values = [
            tuple(
                int(value) if kind == "int" else value
                for kind, value in zip(types, pair)
            )
            for pair in ((0.0, 0.0), (-0.0, 0.0), (0.0, -0.0), (-0.0, -0.0))
        ]
        graph = torch.fx.Graph()
        anchor = graph.placeholder("anchor", type_expr=float)
        live = graph.call_function(torch.ops.aten.add.float, (anchor, 1.0))
        constants = [graph.call_function(target, pair) for pair in values]
        graph.output((live, *constants))
        module = torch.fx.GraphModule({}, graph)
        kernel = DynamoCompiler(
            primary_registry=tosa.ops_registry
        ).compile_scalar_fx(module)
        assert kernel.ir.count("llvm.func @atan2(") == 1
        assert "_mlir_ciface_atan2" not in kernel.ir
        for anchor_value in (1.0, 2.0):
            expected = module(anchor_value)
            with no_host_angle():
                actual = kernel(anchor_value)
            for result, reference in zip(actual, expected):
                equal_component(result, reference)
            calls += 1
    print(
        f"SCALAR_ATAN2_LITERAL_CONTRACT_PASS targets=5 zero_pairs=20 calls={calls}",
        flush=True,
    )


check_angle_complex()
check_literal_and_real_only_contract()

check_atan2_literal_callbacks()
