"""Compile explicit Scalar FX graphs through Buddy's runtime ABI.

This entry preserves the original ATen overloads. A logical Python float is
stored in a one-element f64 buffer, typed int inputs/results in i64 buffers,
and verified complex values in paired-f64 buffers, at the existing boundary;
packing/unpacking performs no scalar arithmetic. It does not undo Dynamo's
host-constant specialization or claim that an empty Dynamo graph computes a
Scalar result.

The lowering set follows the double arithmetic in PyTorch v2.15.0:
torch/csrc/jit/runtime/register_prim_ops.cpp (add/sub/mul/neg) and the
DEFINE_GENERIC_OP / DEFINE_UNARY_FLOAT_OP definitions in register_ops_utils.h.
"""

from __future__ import annotations

import math as python_math
import platform
from dataclasses import dataclass
from numbers import Real

import torch

from .graph.graph import DeviceType, Graph, NodeType
from .graph.operation import (
    Op,
    OpType,
    OutputOp,
    PlaceholderOp,
    RuntimeAssertOp,
)


class UnsupportedScalarGraph(NotImplementedError):
    """The explicit FX graph is outside the supported Scalar contract."""


@dataclass(frozen=True)
class ScalarLowering:
    name: str
    kind: str


# Typed float schemas use C++ double arithmetic. Untyped Scalar real branches
# additionally cast to C++ float/int in register_ops_utils.h; they are registered
# separately below. Closed libm calls preserve cancellation-sensitive inputs.
# Typed pow preserves PyTorch's zero/negative-exponent exception through the
# native runtime assertion status ABI, rather than a host-side value test.
_LOWERINGS = {}
for _name, _overload, _kind in (
    ("add", "float", "add"),
    ("sub", "float", "sub"),
    ("mul", "float", "mul"),
    ("neg", "float", "neg"),
    ("sqrt", "float", "sqrt"),
    ("exp", "float", "exp"),
    ("sin", "float", "sin"),
    ("cos", "float", "cos"),
    ("acos", "float", "acos"),
    ("acosh", "float", "acosh"),
    ("angle", "float", "angle"),
    ("asin", "float", "asin"),
    ("asinh", "float", "asinh"),
    ("atan", "float", "atan"),
    ("atan2", "float", "atan2"),
    ("atanh", "float", "atanh"),
    ("copysign", "float", "copysign"),
    ("cosh", "float", "cosh"),
    ("div", "float", "div"),
    ("erf", "float", "erf"),
    ("erfc", "float", "erfc"),
    ("fmod", "float", "fmod"),
    ("log", "float", "log"),
    ("log", "float_float", "log_base"),
    ("log10", "float", "log10"),
    ("remainder", "float", "remainder"),
    ("round", "float", "round"),
    ("ceil", "float", "ceil_to_i64"),
    ("ceil", "int", "ceil_to_i64"),
    ("floor", "float", "floor_to_i64"),
    ("floor", "int", "floor_to_i64"),
    ("remainder", "int", "remainder_i64"),
    ("sinh", "float", "sinh"),
    ("tan", "float", "tan"),
    ("tanh", "float", "tanh"),
    ("add", "float_int", "add"),
    ("add", "int_float", "add"),
    ("sub", "float_int", "sub"),
    ("sub", "int_float", "sub"),
    ("mul", "float_int", "mul"),
    ("mul", "int_float", "mul"),
    ("cos", "int", "cos"),
    ("exp", "int", "exp"),
    ("sin", "int", "sin"),
    ("sqrt", "int", "sqrt"),
    ("acos", "int", "acos"),
    ("acosh", "int", "acosh"),
    ("angle", "int", "angle"),
    ("asin", "int", "asin"),
    ("asinh", "int", "asinh"),
    ("atan", "int", "atan"),
    ("atan2", "float_int", "atan2"),
    ("atan2", "int", "atan2"),
    ("atan2", "int_float", "atan2"),
    ("atanh", "int", "atanh"),
    ("copysign", "float_int", "copysign"),
    ("copysign", "int", "copysign"),
    ("copysign", "int_float", "copysign"),
    ("cosh", "int", "cosh"),
    ("div", "int", "div"),
    ("erf", "int", "erf"),
    ("erfc", "int", "erfc"),
    ("expm1", "int", "expm1"),
    ("fmod", "float_int", "fmod"),
    ("fmod", "int", "fmod"),
    ("fmod", "int_float", "fmod"),
    ("log", "float_int", "log_base"),
    ("log", "int", "log"),
    ("log", "int_float", "log_base"),
    ("log", "int_int", "log_base"),
    ("log10", "int", "log10"),
    ("log1p", "int", "log1p"),
    ("remainder", "float_int", "remainder"),
    ("remainder", "int_float", "remainder"),
    ("round", "int", "round"),
    ("sinh", "int", "sinh"),
    ("tan", "int", "tan"),
    ("tanh", "int", "tanh"),
    ("lgamma", "int", "lgamma"),
    ("lgamma", "float", "lgamma"),
    ("expm1", "float", "expm1_libm"),
    ("log1p", "float", "log1p_libm"),
    ("add", "int", "add_i64"),
    ("sub", "int", "sub_i64"),
    ("mul", "int", "mul_i64"),
    ("neg", "int", "neg_i64"),
    ("gcd", "int", "gcd_i64"),
    ("pow", "float", "pow"),
    ("pow", "float_int", "pow"),
    ("pow", "int", "pow"),
    ("pow", "int_float", "pow"),
    ("pow", "int_to_int", "pow"),
    ("sum", "float", "sum_float_list"),
):
    _packet = getattr(torch.ops.aten, _name, None)
    _target = getattr(_packet, _overload, None)
    if _target is not None:
        _LOWERINGS[_target] = ScalarLowering(f"{_name}.{_overload}", _kind)


_GUARDED_POW_TARGETS = {
    target for target, lowering in _LOWERINGS.items() if lowering.kind == "pow"
}
# PyTorch 2.15.0 registers an int schema but actually returns an IValue double
# for pow.int_to_int (including fractional negative powers). Preserve that
# observed public return type; never reinterpret its result as an i64 buffer.
_OBSERVED_FLOAT_RESULT_TARGETS = {
    target
    for target in _GUARDED_POW_TARGETS
    if str(target) == "aten.pow.int_to_int"
}


# Partial-domain explicit FX support: only Python int/float branches are enabled.
# This is not support for complex/bool or dynamic runtime type changes. Original
# Scalar targets are retained, including their f32 and C++ int32 result casts.
_GENERIC_REAL_TARGETS = {}
for _name in (
    "acos",
    "acosh",
    "angle",
    "asin",
    "asinh",
    "atan",
    "atanh",
    "cos",
    "cosh",
    "erf",
    "erfc",
    "exp",
    "expm1",
    "lgamma",
    "log",
    "log10",
    "log1p",
    "neg",
    "round",
    "sin",
    "sinh",
    "sqrt",
    "tan",
    "tanh",
):
    _packet = getattr(torch.ops.aten, _name, None)
    _target = getattr(_packet, "Scalar", None)
    if _target is not None:
        _kind = _name + "_libm" if _name in ("expm1", "log1p") else _name
        _GENERIC_REAL_TARGETS[_target] = _kind
        _LOWERINGS[_target] = ScalarLowering(str(_target), "scalar:" + _kind)


# Generic binary real branches push the double/i64 value directly, unlike the
# C++ float result cast in the unary Scalar macro. Complex/bool remain separate.
_GENERIC_BINARY_TARGETS = {}
for _name, _overload, _kind in (
    ("add", "default", "add"),
    ("sub", "default", "sub"),
    ("mul", "default", "mul"),
    ("remainder", "default", "remainder"),
    ("atan2", "Scalar_Scalar", "atan2"),
    ("log", "Scalar_Scalar", "log_base"),
    ("pow", "Scalar_Scalar", "pow"),
):
    _target = getattr(getattr(torch.ops.aten, _name, None), _overload, None)
    if _target is not None:
        _GENERIC_BINARY_TARGETS[_target] = _kind
        _LOWERINGS[_target] = ScalarLowering(str(_target), "binary:" + _kind)


def _is_generic_target(target):
    return target in _GENERIC_REAL_TARGETS or target in _GENERIC_BINARY_TARGETS


# This typed target has a real result. Verified complex-result targets and
# generic complex domains are registered below; all use paired-f64 storage.
_COMPLEX_INPUT_TARGETS = set()
_target = getattr(getattr(torch.ops.aten, "angle", None), "complex", None)
if _target is not None:
    _COMPLEX_INPUT_TARGETS.add(_target)
    _LOWERINGS[_target] = ScalarLowering(str(_target), "angle_complex")


# Verified C10 scalar complex domains. Complex-by-complex multiplication
# remains unsupported: its C++ FMA contraction differs from four separate muls.
_GENERIC_COMPLEX_TARGETS = {
    target
    for target, kind in _GENERIC_REAL_TARGETS.items()
    if kind in ("neg", "angle")
} | {
    target
    for target, kind in _GENERIC_BINARY_TARGETS.items()
    if kind in ("add", "sub")
}
_COMPLEX_OUTPUT_TARGETS = {}
for _name, _overload in (
    ("add", "complex"),
    ("add", "complex_float"),
    ("add", "complex_int"),
    ("add", "float_complex"),
    ("add", "int_complex"),
    ("sub", "complex"),
    ("sub", "complex_float"),
    ("sub", "complex_int"),
    ("sub", "float_complex"),
    ("sub", "int_complex"),
    ("neg", "complex"),
    ("mul", "complex_float"),
    ("mul", "complex_int"),
    ("mul", "float_complex"),
    ("mul", "int_complex"),
):
    _target = getattr(getattr(torch.ops.aten, _name, None), _overload, None)
    if _target is not None:
        _COMPLEX_OUTPUT_TARGETS[_target] = _name
        _LOWERINGS[_target] = ScalarLowering(str(_target), "complex:" + _name)


# The RV64 Linux C ABI passes a complex double as two scalar f64 operands
# and returns a pair of f64 fields. Leave unverified target ABIs unchanged.
_COMPLEX_LIBM = {}
if platform.system() == "Linux" and platform.machine() == "riscv64":
    for _name in (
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
    ):
        _target = getattr(getattr(torch.ops.aten, _name, None), "complex", None)
        if _target is not None:
            _COMPLEX_LIBM[_name] = "c" + _name
            _COMPLEX_OUTPUT_TARGETS[_target] = _name
            _LOWERINGS[_target] = ScalarLowering(
                str(_target), "complex:" + _name
            )


_COMPLEX_PREDICATES = {}
for _name, _overload in (
    *(
        (name, kind)
        for name in ("eq", "ne")
        for kind in ("complex", "complex_float", "float_complex")
    ),
    *((name, "complex") for name in ("isfinite", "isinf", "isnan")),
):
    _target = getattr(getattr(torch.ops.aten, _name, None), _overload, None)
    if _target is not None:
        _COMPLEX_PREDICATES[_target] = _name
        _COMPLEX_INPUT_TARGETS.add(_target)
        _LOWERINGS[_target] = ScalarLowering(str(_target), "complex:" + _name)


_REAL_PREDICATES = {}
_COMPARE_OVERLOADS = ("int", "float", "int_float", "float_int", "default")
for _name, _overload in (
    *(
        (name, kind)
        for name in ("eq", "ne", "lt", "le", "gt", "ge")
        for kind in _COMPARE_OVERLOADS
    ),
    ("eq", "bool"),
    ("ne", "bool"),
    *((name, "float") for name in ("isfinite", "isinf", "isnan")),
):
    _target = getattr(getattr(torch.ops.aten, _name, None), _overload, None)
    if _target is None:
        continue
    _REAL_PREDICATES[_target] = _name
    _LOWERINGS[_target] = ScalarLowering(str(_target), "predicate:" + _name)
    if _overload == "default":
        _GENERIC_BINARY_TARGETS[_target] = _name
        if _name in {"eq", "ne"}:
            _GENERIC_COMPLEX_TARGETS.add(_target)


class _ScalarRuntimeOp(Op):
    def __init__(self):
        super().__init__()
        self._op_type = OpType.ElementwiseType
        self.scalar_kind = None


class _ScalarLiteralOp(Op):
    def __init__(self):
        super().__init__()
        self._op_type = OpType.ElementwiseType
        self.literal_type = None
        self.literal_value = None


def _lower_scalar_literal(node, symbol_table):
    from buddy_mlir import ir
    from buddy_mlir.dialects import arith, tensor

    if node.literal_type is bool:
        dtype = ir.IntegerType.get_signless(1)
        value = arith.ConstantOp(dtype, int(node.literal_value)).result
        return tensor.FromElementsOp(
            ir.RankedTensorType.get([1], dtype), [value]
        ).result
    if node.literal_type is complex:
        f64 = ir.F64Type.get()
        components = [
            arith.ConstantOp(f64, value).result
            for value in (node.literal_value.real, node.literal_value.imag)
        ]
        return tensor.FromElementsOp(
            ir.RankedTensorType.get([2], f64), components
        )
    dtype = (
        ir.IntegerType.get_signless(64)
        if node.literal_type is int
        else ir.F64Type.get()
    )
    constant = arith.ConstantOp(dtype, node.literal_value).result
    return tensor.FromElementsOp(
        ir.RankedTensorType.get([1], dtype), [constant]
    )


def _check_int64(value):
    if type(value) is not int:
        raise TypeError("Scalar int arguments must be Python int values")
    if not -(1 << 63) <= value < (1 << 63):
        raise OverflowError(
            "Scalar int argument is outside the signed i64 range"
        )
    return value


def _call_scalar_libm(symbol, *values):
    from buddy_mlir import ir
    from buddy_mlir.dialects import llvm

    arities = {"lgamma": 1, "expm1": 1, "log1p": 1, "atan2": 2, "pow": 2}
    complex_result = symbol in _COMPLEX_LIBM.values()
    if complex_result:
        arities[symbol] = 2
    if arities.get(symbol) != len(values):
        raise UnsupportedScalarGraph("Unverified scalar libm symbol/arity")
    f64 = ir.F64Type.get()
    if any(value.type != f64 for value in values):
        raise UnsupportedScalarGraph(f"{symbol} requires a native f64 operand")
    arguments = ", ".join("f64" for _ in values)
    return_type = (
        ir.Type.parse("!llvm.struct<(f64, f64)>") if complex_result else f64
    )
    function_type = ir.Type.parse(f"!llvm.func<{return_type} ({arguments})>")
    module = ir.InsertionPoint.current.block.owner.operation
    while module.parent is not None:
        module = module.parent
    if module.name != "builtin.module":
        raise UnsupportedScalarGraph(f"{symbol} requires a module symbol scope")
    body = module.regions[0].blocks[0]
    declared = False
    for view in body.operations:
        operation = view.operation
        if "sym_name" not in operation.attributes:
            continue
        if ir.StringAttr(operation.attributes["sym_name"]).value != symbol:
            continue
        if (
            operation.name != "llvm.func"
            or "function_type" not in operation.attributes
            or ir.TypeAttr(operation.attributes["function_type"]).value
            != function_type
        ):
            raise UnsupportedScalarGraph(
                f"Conflicting native {symbol} declaration"
            )
        declared = True
        break
    if not declared:
        with ir.InsertionPoint.at_block_begin(body):
            llvm.LLVMFuncOp(symbol, ir.TypeAttr.get(function_type))
    # A func.func declaration would be rewritten by request-c-wrappers to the
    # nonexistent _mlir_ciface_<symbol>. This primitive has a scalar C double ABI,
    # like the libm functions introduced later by convert-math-to-libm.
    result = llvm.CallOp(
        return_type,
        list(values),
        [],
        ir.DenseI32ArrayAttr.get([]),
        callee=ir.FlatSymbolRefAttr.get(symbol),
    ).result
    if complex_result:
        return [llvm.ExtractValueOp(f64, result, [i]).result for i in (0, 1)]
    return result


@dataclass(frozen=True)
class FloatListInput:
    """A fixed-length list of runtime double values in an explicit FX graph."""

    length: int

    def __post_init__(self):
        if type(self.length) is not int or self.length < 0:
            raise ValueError("A scalar list needs a nonnegative integer length")


def _float_list_input(node):
    if isinstance(node, torch.fx.Node) and node.op == "placeholder":
        profile = node.meta.get("buddy_scalar_input")
        if node.type is list and isinstance(profile, FloatListInput):
            return profile
    return None


_I64_GENERIC_BINARY = ("add", "sub", "mul", "remainder")


def _scalar_node_type(node):
    if node.op == "placeholder":
        return _float_list_input(node) or (
            node.type if node.type in (int, complex, bool) else float
        )
    if node.target in _COMPLEX_OUTPUT_TARGETS:
        return complex
    if node.target in _COMPLEX_PREDICATES or node.target in _REAL_PREDICATES:
        return bool
    if node.target in _OBSERVED_FLOAT_RESULT_TARGETS:
        return float
    if node.target in _GENERIC_BINARY_TARGETS:
        argument_types = [
            _scalar_node_type(value)
            if isinstance(value, torch.fx.Node)
            else type(value)
            for value in _arguments(node)
        ]
        if complex in argument_types:
            return complex
        return (
            int
            if _GENERIC_BINARY_TARGETS[node.target] in _I64_GENERIC_BINARY
            and argument_types == [int, int]
            else float
        )
    if node.target in _GENERIC_REAL_TARGETS:
        argument = _arguments(node)[0]
        argument_type = (
            _scalar_node_type(argument)
            if isinstance(argument, torch.fx.Node)
            else type(argument)
        )
        if (
            _GENERIC_REAL_TARGETS[node.target] == "neg"
            and argument_type is complex
        ):
            return complex
        return (
            int
            if _GENERIC_REAL_TARGETS[node.target] == "neg"
            and argument_type is int
            else float
        )
    return int if str(node.target._schema.returns[0].type) == "int" else float


def _lower_i64_scalar(kind, values):
    from buddy_mlir import ir
    from buddy_mlir.dialects import arith, scf, tensor

    i64 = ir.IntegerType.get_signless(64)
    if any(value.type != i64 for value in values):
        raise UnsupportedScalarGraph(
            "Integer arithmetic requires native i64 operands"
        )
    binary = {
        "add_i64": arith.AddIOp,
        "sub_i64": arith.SubIOp,
        "mul_i64": arith.MulIOp,
    }
    zero = arith.ConstantOp(i64, 0).result
    if kind in binary:
        # No nsw/nuw flags: preserve the observed signed-i64 wrap bit pattern.
        result = binary[kind](*values).result
    elif kind == "neg_i64":
        result = arith.SubIOp(zero, values[0]).result
    elif kind == "remainder_i64":
        left, right = values
        one = arith.ConstantOp(i64, 1).result
        minus_one = arith.ConstantOp(i64, -1).result
        right_zero = arith.CmpIOp(arith.CmpIPredicate.eq, right, zero).result
        right_minus_one = arith.CmpIOp(
            arith.CmpIPredicate.eq, right, minus_one
        ).result
        safe_right = arith.SelectOp(
            arith.OrIOp(right_zero, right_minus_one).result, one, right
        ).result
        # Match ATen's double remainder and intervening i64 addition on RV64.
        # The safe divisor avoids undefined LLVM srem for zero or MIN/-1.
        inner = arith.RemSIOp(left, safe_right).result
        total = arith.AddIOp(right, inner).result
        outer = arith.RemSIOp(total, safe_right).result
        result = arith.SelectOp(right_zero, left, outer).result
    else:
        # Unsigned magnitudes also represent abs(INT64_MIN) as the i64 bit
        # pattern 0x8000... . This avoids signed MIN/-1 division poison.
        magnitudes = [
            arith.SelectOp(
                arith.CmpIOp(arith.CmpIPredicate.slt, value, zero).result,
                arith.SubIOp(zero, value).result,
                value,
            ).result
            for value in values
        ]
        loop = scf.WhileOp([i64, i64], magnitudes)
        before = loop.before.blocks.append(i64, i64)
        with ir.InsertionPoint(before):
            first, second = before.arguments
            active = arith.CmpIOp(arith.CmpIPredicate.ne, second, zero).result
            scf.ConditionOp(active, [first, second])
        after = loop.after.blocks.append(i64, i64)
        with ir.InsertionPoint(after):
            first, second = after.arguments
            remainder = arith.RemUIOp(first, second).result
            scf.YieldOp([second, remainder])
        result = loop.results[0]
    return tensor.FromElementsOp(ir.RankedTensorType.get([1], i64), [result])


def _complex_predicate(kind, values):
    from buddy_mlir import ir
    from buddy_mlir.dialects import arith, math

    f64 = ir.F64Type.get()
    cmp = arith.CmpFPredicate
    if kind in {"eq", "ne"}:
        zero = arith.ConstantOp(f64, 0.0).result
        left, right = (
            (real, zero if imaginary is None else imaginary)
            for real, imaginary in values
        )
        same = [arith.CmpFOp(cmp.OEQ, a, b).result for a, b in zip(left, right)]
        equal = arith.AndIOp(*same).result
        if kind == "eq":
            return equal
        one = arith.ConstantOp(equal.type, 1).result
        return arith.XOrIOp(equal, one).result
    real, imag = values[0]
    if kind == "isnan":
        return arith.OrIOp(
            arith.CmpFOp(cmp.UNO, real, real).result,
            arith.CmpFOp(cmp.UNO, imag, imag).result,
        ).result
    infinity = arith.ConstantOp(f64, float("inf")).result
    predicate = cmp.OLT if kind == "isfinite" else cmp.OEQ
    tests = [
        arith.CmpFOp(predicate, math.AbsFOp(part).result, infinity).result
        for part in (real, imag)
    ]
    combine = arith.AndIOp if kind == "isfinite" else arith.OrIOp
    return combine(*tests).result


def _lower_complex_scalar(node, symbol_table):
    from buddy_mlir import ir
    from buddy_mlir.dialects import arith, tensor

    f64 = ir.F64Type.get()
    zero = arith.ConstantOp(ir.IndexType.get(), 0).result
    one = arith.ConstantOp(ir.IndexType.get(), 1).result
    values = []
    for name, logical_type in zip(node.args, node.scalar_argument_types):
        source = symbol_table[(name, 0)]
        real = tensor.ExtractOp(source, [zero]).result
        if logical_type is int:
            real = arith.SIToFPOp(f64, real).result
        imaginary = (
            tensor.ExtractOp(source, [one]).result
            if logical_type is complex
            else None
        )
        values.append((real, imaginary))
    kind = node.scalar_kind.split(":")[-1]
    if kind in {"eq", "ne", "isfinite", "isinf", "isnan"}:
        value = _complex_predicate(kind, values)
        result_type = ir.RankedTensorType.get([1], value.type)
        return tensor.FromElementsOp(result_type, [value]).result
    if kind == "angle":
        result = _call_scalar_libm("atan2", values[0][1], values[0][0])
        # Generic angle.Scalar casts its complex result to C++ float; the typed
        # angle.complex registration returns the original C++ double.
        if node.scalar_kind.startswith("scalar:"):
            result = arith.ExtFOp(
                f64, arith.TruncFOp(ir.F32Type.get(), result).result
            ).result
        return tensor.FromElementsOp(
            ir.RankedTensorType.get([1], f64), [result]
        )
    if kind in _COMPLEX_LIBM:
        result = _call_scalar_libm(_COMPLEX_LIBM[kind], *values[0])
    elif kind == "neg":
        result = [arith.NegFOp(component).result for component in values[0]]
    elif kind == "mul":
        left, right = values
        if (left[1] is None) == (right[1] is None):
            raise UnsupportedScalarGraph("Unverified complex multiplication")
        value, scalar = (
            (left, right[0]) if left[1] is not None else (right, left[0])
        )
        result = [arith.MulFOp(component, scalar).result for component in value]
    elif kind in ("add", "sub"):
        left, right = values
        operation = arith.AddFOp if kind == "add" else arith.SubFOp
        if left[1] is not None and right[1] is not None:
            result = [operation(a, b).result for a, b in zip(left, right)]
        elif left[1] is not None:
            # C10 real +/-= scalar never changes the imaginary component.
            result = [operation(left[0], right[0]).result, left[1]]
        elif kind == "add":
            result = [arith.AddFOp(left[0], right[0]).result, right[1]]
        else:
            # C10 real - complex: copy -rhs, then add lhs to its real part.
            result = [
                arith.AddFOp(arith.NegFOp(right[0]).result, left[0]).result,
                arith.NegFOp(right[1]).result,
            ]
    else:
        raise UnsupportedScalarGraph("Unverified complex Scalar arithmetic")
    return tensor.FromElementsOp(ir.RankedTensorType.get([2], f64), result)


class _ScalarPowConditionOp(Op):
    def __init__(self):
        super().__init__()
        self._op_type = OpType.Unfusable


def _lower_pow_condition(node, symbol_table):
    from buddy_mlir import ir
    from buddy_mlir.dialects import arith, tensor

    index = arith.ConstantOp(ir.IndexType.get(), 0).result
    values = []
    for name in node.args:
        value = tensor.ExtractOp(symbol_table[(name, 0)], [index]).result
        if value.type == ir.IntegerType.get_signless(64):
            value = arith.SIToFPOp(ir.F64Type.get(), value).result
        values.append(value)
    zero = arith.ConstantOp(ir.F64Type.get(), 0.0).result
    base_zero = arith.CmpFOp(arith.CmpFPredicate.OEQ, values[0], zero).result
    negative_exponent = arith.CmpFOp(
        arith.CmpFPredicate.OLT, values[1], zero
    ).result
    invalid = arith.AndIOp(base_zero, negative_exponent).result
    one = arith.ConstantOp(ir.IntegerType.get_signless(1), 1).result
    valid = arith.XOrIOp(invalid, one).result
    return tensor.FromElementsOp(
        ir.RankedTensorType.get([1], ir.IntegerType.get_signless(1)), [valid]
    )


def _lower_float_list_sum(source, length):
    from buddy_mlir import ir
    from buddy_mlir.dialects import arith, scf, tensor

    f64 = ir.F64Type.get()
    index = ir.IndexType.get()
    zero = arith.ConstantOp(index, 0).result
    stop = arith.ConstantOp(index, length).result
    one = arith.ConstantOp(index, 1).result
    initial = arith.ConstantOp(f64, 0.0).result
    loop = scf.ForOp(zero, stop, one, [initial])
    with ir.InsertionPoint(loop.body):
        number = tensor.ExtractOp(source, [loop.induction_variable]).result
        total = arith.AddFOp(loop.inner_iter_args[0], number).result
        scf.YieldOp([total])
    return tensor.FromElementsOp(
        ir.RankedTensorType.get([1], f64), loop.results
    )


class _ScalarRoundConditionOp(Op):
    pass


def _lower_round_condition(node, symbols):
    from buddy_mlir import ir
    from buddy_mlir.dialects import arith, tensor

    source = symbols[(node.args[0], 0)]
    zero = arith.ConstantOp(ir.IndexType.get(), 0).result
    value = tensor.ExtractOp(source, [zero]).result
    dtype = value.type
    extent = float(2**63)
    lower = arith.ConstantOp(dtype, -extent).result
    upper = arith.ConstantOp(dtype, extent).result
    above_min = arith.CmpFOp(arith.CmpFPredicate.OGE, value, lower).result
    below_max = arith.CmpFOp(arith.CmpFPredicate.OLE, value, upper).result
    valid = arith.AndIOp(above_min, below_max).result
    result_type = ir.RankedTensorType.get([1], valid.type)
    return tensor.FromElementsOp(result_type, [valid]).result


def _float_to_integer_error(value):
    if python_math.isnan(value) and python_math.copysign(1.0, value) < 0:
        return "Cannot convert float -nan to integer"
    return f"Cannot convert float {value:.6f} to integer"


def _round_to_i64(value, *, ceiling):
    from buddy_mlir import ir
    from buddy_mlir.dialects import arith, math, tensor

    result = (math.CeilOp(value) if ceiling else math.FloorOp(value)).result
    f64 = ir.F64Type.get()
    i64 = ir.IntegerType.get_signless(64)
    # ATen accepts the binary64 representation of INT64_MAX. On RV64 it
    # returns INT64_MAX for that endpoint. Avoid an out-of-range LLVM fptosi.
    extent = float(2**63)
    endpoint = arith.ConstantOp(f64, extent).result
    lower = arith.ConstantOp(f64, -extent).result
    zero = arith.ConstantOp(f64, 0.0).result
    above = arith.CmpFOp(arith.CmpFPredicate.OGE, result, lower).result
    below = arith.CmpFOp(arith.CmpFPredicate.OLT, result, endpoint).result
    safe = arith.SelectOp(
        arith.AndIOp(above, below).result, result, zero
    ).result
    converted = arith.FPToSIOp(i64, safe).result
    at_endpoint = arith.CmpFOp(arith.CmpFPredicate.OEQ, result, endpoint).result
    maximum = arith.ConstantOp(i64, 2**63 - 1).result
    integer = arith.SelectOp(at_endpoint, maximum, converted).result
    ty = ir.RankedTensorType.get([1], i64)
    return tensor.FromElementsOp(ty, [integer]).result


def _real_predicate(kind, values):
    from buddy_mlir import ir
    from buddy_mlir.dialects import arith, math

    if kind == "isnan":
        value = values[0]
        return arith.CmpFOp(arith.CmpFPredicate.UNO, value, value).result
    if kind in {"isfinite", "isinf"}:
        magnitude = math.AbsFOp(values[0]).result
        infinity = arith.ConstantOp(magnitude.type, float("inf")).result
        predicate = (
            arith.CmpFPredicate.OLT
            if kind == "isfinite"
            else arith.CmpFPredicate.OEQ
        )
        return arith.CmpFOp(predicate, magnitude, infinity).result
    if all(isinstance(value.type, ir.IntegerType) for value in values):
        predicate = {
            "eq": arith.CmpIPredicate.eq,
            "ne": arith.CmpIPredicate.ne,
            "lt": arith.CmpIPredicate.slt,
            "le": arith.CmpIPredicate.sle,
            "gt": arith.CmpIPredicate.sgt,
            "ge": arith.CmpIPredicate.sge,
        }[kind]
        return arith.CmpIOp(predicate, *values).result
    f64 = ir.F64Type.get()
    operands = [
        arith.SIToFPOp(f64, value).result
        if isinstance(value.type, ir.IntegerType)
        else value
        for value in values
    ]
    predicate = {
        "eq": arith.CmpFPredicate.OEQ,
        "ne": arith.CmpFPredicate.UNE,
        "lt": arith.CmpFPredicate.OLT,
        "le": arith.CmpFPredicate.OLE,
        "gt": arith.CmpFPredicate.OGT,
        "ge": arith.CmpFPredicate.OGE,
    }[kind]
    return arith.CmpFOp(predicate, *operands).result


def _lower_scalar_op(node, symbol_table):
    from buddy_mlir import ir
    from buddy_mlir.dialects import arith, math, tensor

    if node.scalar_kind == "sum_float_list":
        return _lower_float_list_sum(
            symbol_table[(node.args[0], 0)],
            node.scalar_argument_types[0].length,
        )
    if (
        complex in node.scalar_argument_types
        and node.scalar_kind != "angle_complex"
    ):
        return _lower_complex_scalar(node, symbol_table)
    if node.scalar_kind == "angle_complex":
        source = symbol_table[(node.args[0], 0)]
        zero = arith.ConstantOp(ir.IndexType.get(), 0).result
        one = arith.ConstantOp(ir.IndexType.get(), 1).result
        real = tensor.ExtractOp(source, [zero]).result
        imaginary = tensor.ExtractOp(source, [one]).result
        result = _call_scalar_libm("atan2", imaginary, real)
        return tensor.FromElementsOp(
            ir.RankedTensorType.get([1], ir.F64Type.get()), [result]
        )
    zero = arith.ConstantOp(ir.IndexType.get(), 0).result
    values = [
        tensor.ExtractOp(symbol_table[(name, 0)], [zero]).result
        for name in node.args
    ]
    kind = node.scalar_kind
    if kind.startswith("predicate:"):
        value = _real_predicate(kind.removeprefix("predicate:"), values)
        result_type = ir.RankedTensorType.get([1], value.type)
        return tensor.FromElementsOp(result_type, [value]).result
    generic_binary = kind.startswith("binary:")
    if generic_binary:
        kind = kind.removeprefix("binary:")
        if kind in _I64_GENERIC_BINARY and all(
            value.type == ir.IntegerType.get_signless(64) for value in values
        ):
            return _lower_i64_scalar(kind + "_i64", values)
    generic_real = kind.startswith("scalar:")
    if generic_real:
        kind = kind.removeprefix("scalar:")
        if kind == "neg" and values[0].type == ir.IntegerType.get_signless(64):
            # DEFINE_UNARY_OP_WITH_COMPLEX casts generic Scalar int results to
            # C++ int (32 bits), unlike the typed neg.int registration.
            zero_i64 = arith.ConstantOp(
                ir.IntegerType.get_signless(64), 0
            ).result
            negated = arith.SubIOp(zero_i64, values[0]).result
            narrowed = arith.TruncIOp(
                ir.IntegerType.get_signless(32), negated
            ).result
            result = arith.ExtSIOp(
                ir.IntegerType.get_signless(64), narrowed
            ).result
            return tensor.FromElementsOp(
                ir.RankedTensorType.get([1], ir.IntegerType.get_signless(64)),
                [result],
            )
    if kind.endswith("_i64") and kind not in {"ceil_to_i64", "floor_to_i64"}:
        return _lower_i64_scalar(kind, values)
    # C++ primitive-number mixed arithmetic promotes int64 operands to double.
    # Keep the i64 input load in IR; do not round it in the Python ABI wrapper.
    values = [
        arith.SIToFPOp(ir.F64Type.get(), value).result
        if value.type == ir.IntegerType.get_signless(64)
        else value
        for value in values
    ]
    if kind in {"ceil_to_i64", "floor_to_i64"}:
        return _round_to_i64(values[0], ceiling=kind == "ceil_to_i64")
    arithmetic = {
        "add": arith.AddFOp,
        "sub": arith.SubFOp,
        "mul": arith.MulFOp,
        "neg": arith.NegFOp,
        "div": arith.DivFOp,
        "fmod": arith.RemFOp,
    }
    if kind in arithmetic:
        result = arithmetic[kind](*values).result
    elif kind == "remainder":
        # Preserve the exact primitive-number registration in register_prim_ops:
        # fmod(b + fmod(a, b), b), including signed operands and zero divisors.
        a, b = values
        remainder = arith.RemFOp(a, b).result
        result = arith.RemFOp(arith.AddFOp(b, remainder).result, b).result
    elif kind == "pow":
        result = _call_scalar_libm("pow", values[0], values[1])
    elif kind == "atan2":
        # Math.Atan2Op folds literal signed-zero pairs to NaN in this LLVM pin.
        # Use the original C double contract for every typed/generic callback.
        result = _call_scalar_libm("atan2", values[0], values[1])
    elif kind == "log_base":
        result = arith.DivFOp(
            math.LogOp(values[0]).result, math.LogOp(values[1]).result
        ).result
    elif kind in ("lgamma", "expm1_libm", "log1p_libm"):
        # Direct C double calls preserve cancellation-sensitive float inputs,
        # signed zero and libm poles; exp(x)-1/log(1+x) are not equivalent.
        result = _call_scalar_libm(kind.removesuffix("_libm"), values[0])
    elif kind == "angle":
        # std::arg(real) selects pi for the sign bit, including -0 and -NaN.
        bits = arith.BitcastOp(
            ir.IntegerType.get_signless(64), values[0]
        ).result
        zero_i64 = arith.ConstantOp(ir.IntegerType.get_signless(64), 0).result
        negative = arith.CmpIOp(arith.CmpIPredicate.slt, bits, zero_i64).result
        pi = arith.ConstantOp(ir.F64Type.get(), 3.141592653589793).result
        zero_f64 = arith.ConstantOp(ir.F64Type.get(), 0.0).result
        result = arith.SelectOp(negative, pi, zero_f64).result
    else:
        intrinsic = {
            "sqrt": "SqrtOp",
            "exp": "ExpOp",
            "expm1": "ExpM1Op",
            "log1p": "Log1pOp",
            "sin": "SinOp",
            "cos": "CosOp",
            "acos": "AcosOp",
            "acosh": "AcoshOp",
            "asin": "AsinOp",
            "asinh": "AsinhOp",
            "atan": "AtanOp",
            "atan2": "Atan2Op",
            "atanh": "AtanhOp",
            "copysign": "CopySignOp",
            "cosh": "CoshOp",
            "erf": "ErfOp",
            "erfc": "ErfcOp",
            "log": "LogOp",
            "log10": "Log10Op",
            "round": "RoundEvenOp",
            "sinh": "SinhOp",
            "tan": "TanOp",
            "tanh": "TanhOp",
        }[kind]
        result = getattr(math, intrinsic)(*values).result
    if generic_real:
        # The original Scalar macros cast real results to C++ float before
        # pushing an IValue double. Preserve that rounding in native IR.
        rounded = arith.TruncFOp(ir.F32Type.get(), result).result
        result = arith.ExtFOp(ir.F64Type.get(), rounded).result
    result_type = ir.RankedTensorType.get([1], ir.F64Type.get())
    return tensor.FromElementsOp(result_type, [result])


def _node(operation, name, operands, users, dtype, *, size=1):
    node = operation()
    node._name = name
    for operand in operands:
        if isinstance(operand, torch.fx.Node):
            operand = operand.name
        node.add_argument(operand)
        if isinstance(operand, str):
            node.add_parent(operand)
    for user in users:
        node.add_children(user)
    if operation is not OutputOp:
        node._tensor_meta["shape"] = [size]
        node._tensor_meta["dtype"] = dtype
    return node


def supported_scalar_overloads():
    """Return exact typed Scalar overloads, without mutating Torch tables."""
    return tuple(_LOWERINGS)


def _predicate_samples(kind, types):
    if len(types) == 1:
        if kind == "isnan":
            return ((0.25,), (float("nan"),))
        return ((0.25,), (float("inf"),))
    if types == (bool, bool):
        return ((False, False), (True, False))
    return tuple(
        tuple(dtype(value) for dtype, value in zip(types, pair))
        for pair in ((1, 1), (-2, 3), (3, -2))
    )


def scalar_samples(target):
    """Two finite, changing-value samples for each supported exact schema."""
    if target not in _LOWERINGS:
        raise UnsupportedScalarGraph(
            f"Unsupported exact Scalar target: {target}"
        )
    argument_types = tuple(
        str(argument.type) for argument in target._schema.arguments
    )
    kind = _LOWERINGS[target].kind
    if kind == "sum_float_list":
        return (([1.0, 2.0, -0.5],), ([-2.0, 0.25, 6.0],))
    if target in _REAL_PREDICATES:
        kinds = tuple(
            {"int": int, "float": float, "bool": bool, "number": float}[value]
            for value in argument_types
        )
        return _predicate_samples(_REAL_PREDICATES[target], kinds)
    if target in _COMPLEX_PREDICATES:
        kind = _COMPLEX_PREDICATES[target]
        if kind in {"isfinite", "isinf"}:
            return ((1.25 - 2j,), (complex(0.0, float("inf")),))
        if kind == "isnan":
            return ((1.25 - 2j,), (complex(float("nan"), 0.0),))
        if argument_types == ("complex", "complex"):
            return ((-2j, -2j), (-2j, 0j))
        if argument_types == ("complex", "float"):
            return ((-2 + 0j, -2.0), (-2 + 3j, -2.0))
        return ((-2.0, -2 + 0j), (-2.0, -2 + 3j))
    if target in _COMPLEX_OUTPUT_TARGETS:
        return _complex_samples(
            tuple(
                complex
                if str(argument.type) == "complex"
                else int
                if str(argument.type) == "int"
                else float
                for argument in target._schema.arguments
            )
        )
    if target in _COMPLEX_INPUT_TARGETS:
        return ((complex(0.75, 0.25),), (complex(-1.25, -0.5),))
    if target in _GENERIC_BINARY_TARGETS:
        return _generic_binary_samples(target, (float, float))
    if target in _GENERIC_REAL_TARGETS:
        return _generic_real_samples(target, float)
    if kind == "pow":
        raw = ((2, 3), (-2, 2))
        return tuple(
            tuple(
                int(value) if kind == "int" else float(value)
                for value, kind in zip(row, argument_types)
            )
            for row in raw
        )
    if kind == "remainder_i64":
        return ((-7, 3), (8, -3), (2**63 - 1, -(2**63)), (3, 0))
    if kind in {"ceil_to_i64", "floor_to_i64"}:
        if argument_types == ("int",):
            return ((2**53 + 1,), (-(2**53 + 1),), (2**63 - 1,))
        return ((3.7,), (-3.7,), (float(2**63),))
    if kind == "gcd_i64":
        return ((48, 18), (35, 10))
    if "int" in argument_types:
        if len(argument_types) == 1:
            if kind in ("acos", "asin", "atanh"):
                # atanh has only one integer in its finite-valued domain. Its
                # defined pole at 1 must remain +inf, rather than a fake value.
                return ((0,), (1,))
            if kind == "angle":
                return ((2,), (-3,))
            return ((2,), (3,))
        if kind in ("fmod", "remainder"):
            if argument_types == ("int", "float"):
                return ((5, 2.5), (-5, 2.0))
            if argument_types == ("float", "int"):
                return ((5.5, 2), (-5.5, 2))
            return ((5, 2), (-5, 2))
        if kind == "copysign":
            if argument_types == ("int", "float"):
                return ((2, -0.75), (-3, 0.5))
            if argument_types == ("float", "int"):
                return ((0.75, -2), (-0.5, 3))
            return ((2, -3), (-3, 2))
        if kind == "log_base":
            if argument_types == ("int", "float"):
                return ((2, 3.0), (3, 2.0))
            if argument_types == ("float", "int"):
                return ((2.0, 3), (3.0, 2))
            return ((2, 3), (3, 2))
        if argument_types == ("int", "int"):
            return ((2, 3), (-3, 2))
        if argument_types == ("int", "float"):
            return ((3, 0.75), (-2, -0.5))
        return ((0.75, 3), (-0.5, -2))
    if kind == "log_base":
        return ((0.75, 2.5), (2.5, 0.75))
    if kind == "copysign":
        return ((0.75, -2.5), (-1.25, 2.5))
    if len(target._schema.arguments) == 2:
        return ((0.75, 2.5), (-1.25, -0.5))
    if kind in ("acos", "asin", "atanh"):
        return ((0.25,), (-0.75,))
    if kind == "acosh":
        return ((1.25,), (2.5,))
    if kind in ("sqrt", "log", "log10"):
        return ((0.75,), (2.5,))
    return ((0.75,), (-1.25,))


def _generic_real_samples(target, logical_type):
    kind = _GENERIC_REAL_TARGETS[target]
    if logical_type is int:
        if kind in ("acos", "asin", "atanh"):
            return ((0,), (1,))
        if kind == "angle":
            return ((2,), (-3,))
        return ((2,), (3,))
    if kind in ("acos", "asin", "atanh"):
        return ((0.25,), (-0.75,))
    if kind == "acosh":
        return ((1.25,), (2.5,))
    if kind in ("sqrt", "log", "log10", "lgamma"):
        return ((0.75,), (2.5,))
    return ((0.75,), (-1.25,))


def _generic_binary_samples(target, input_types):
    if _GENERIC_BINARY_TARGETS[target] == "log_base":
        raw = ((2, 3), (3, 2))
    elif _GENERIC_BINARY_TARGETS[target] == "pow":
        raw = ((2, 3), (-2, 2))
    else:
        raw = ((2, 3), (-3, 2))
    return tuple(
        tuple(kind(value) for kind, value in zip(input_types, values))
        for values in raw
    )


def _complex_samples(input_types):
    components = (
        (complex(0.75, 0.25), complex(1.5, -0.75)),
        (complex(-1.25, -0.5), complex(0.25, 2.0)),
    )
    integers = ((3, 2), (-2, -3))
    reals = ((0.75, 1.25), (-0.5, 2.0))
    return tuple(
        tuple(
            components[row][index]
            if kind is complex
            else integers[row][index]
            if kind is int
            else reals[row][index]
            for index, kind in enumerate(input_types)
        )
        for row in (0, 1)
    )


def scalar_input_profiles(target):
    """Exact sampled domains; only registered real/complex branches are exposed."""
    if target not in _LOWERINGS:
        raise UnsupportedScalarGraph(
            f"Unsupported exact Scalar target: {target}"
        )
    if target in _REAL_PREDICATES and target in _GENERIC_BINARY_TARGETS:
        kind = _REAL_PREDICATES[target]
        kinds = [(float, float), (float, int), (int, float), (int, int)]
        if target in _GENERIC_COMPLEX_TARGETS:
            kinds.extend(
                [
                    (complex, complex),
                    (complex, float),
                    (float, complex),
                ]
            )
        return tuple((pair, _predicate_samples(kind, pair)) for pair in kinds)
    if target in _GENERIC_BINARY_TARGETS:
        profiles = tuple(
            (kinds, _generic_binary_samples(target, kinds))
            for kinds in (
                (float, float),
                (float, int),
                (int, float),
                (int, int),
            )
        )
        if target in _GENERIC_COMPLEX_TARGETS:
            profiles += tuple(
                (kinds, _complex_samples(kinds))
                for kinds in (
                    (complex, complex),
                    (complex, float),
                    (complex, int),
                    (float, complex),
                    (int, complex),
                )
            )
        return profiles
    if target in _GENERIC_REAL_TARGETS:
        profiles = tuple(
            ((kind,), _generic_real_samples(target, kind))
            for kind in (float, int)
        )
        if target in _GENERIC_COMPLEX_TARGETS:
            profiles += (((complex,), _complex_samples((complex,))),)
        return profiles
    return ((None, scalar_samples(target)),)


def _output_nodes(value):
    if isinstance(value, torch.fx.Node):
        return [value]
    if isinstance(value, (tuple, list)):
        return [node for item in value for node in _output_nodes(item)]
    raise UnsupportedScalarGraph("Scalar outputs must depend on FX nodes")


def _rebuild_output(value, results):
    if isinstance(value, torch.fx.Node):
        return results[value.name]
    if isinstance(value, tuple):
        return tuple(_rebuild_output(item, results) for item in value)
    return [_rebuild_output(item, results) for item in value]


def _arguments(node):
    schema = node.target._schema
    if len(schema.returns) != 1 or str(schema.returns[0].type) not in (
        "float",
        "int",
        "number",
        "complex",
        "bool",
    ):
        raise UnsupportedScalarGraph(
            "Scalar results require a supported real typed or generic schema"
        )
    values = []
    if len(node.args) > len(schema.arguments):
        raise UnsupportedScalarGraph("Too many Scalar arguments")
    known = {argument.name for argument in schema.arguments}
    if set(node.kwargs) - known:
        raise UnsupportedScalarGraph("Unknown Scalar keyword arguments")
    for index, argument in enumerate(schema.arguments):
        argument_type = str(argument.type)
        if index < len(node.args):
            if argument.name in node.kwargs:
                raise UnsupportedScalarGraph("Duplicate Scalar argument")
            value = node.args[index]
        elif argument.name in node.kwargs:
            value = node.kwargs[argument.name]
        else:
            raise UnsupportedScalarGraph("Missing Scalar argument")
        if (
            argument_type == "List[float]"
            and _LOWERINGS[node.target].kind == "sum_float_list"
        ):
            if _float_list_input(value) is None:
                raise UnsupportedScalarGraph(
                    "float[] requires a fixed-length Scalar FX list placeholder"
                )
            values.append(value)
            continue
        if argument_type not in ("float", "int", "number", "complex", "bool"):
            raise UnsupportedScalarGraph("Unsupported scalar argument schema")
        if (
            argument_type == "bool"
            and not isinstance(value, torch.fx.Node)
            and type(value) is not bool
        ):
            raise UnsupportedScalarGraph(
                "Bool arguments require Python bool values"
            )
        if argument_type == "number":
            if not _is_generic_target(node.target):
                raise UnsupportedScalarGraph("Unverified generic Scalar target")
            if not isinstance(value, torch.fx.Node):
                allowed = (
                    (int, float, complex)
                    if node.target in _GENERIC_COMPLEX_TARGETS
                    else (int, float)
                )
                if type(value) not in allowed:
                    raise UnsupportedScalarGraph(
                        "Generic real Scalar supports only Python int/float"
                    )
                if type(value) is int:
                    _check_int64(value)
        if str(argument.type) == "int" and not isinstance(value, torch.fx.Node):
            _check_int64(value)
        if str(argument.type) == "complex":
            if (
                node.target not in _COMPLEX_INPUT_TARGETS
                and node.target not in _COMPLEX_OUTPUT_TARGETS
            ):
                raise UnsupportedScalarGraph("Unverified complex input target")
            if (
                not isinstance(value, torch.fx.Node)
                and type(value) is not complex
            ):
                raise UnsupportedScalarGraph(
                    "Complex literals must be Python complex values"
                )
        if str(argument.type) == "float" and type(value) is complex:
            raise UnsupportedScalarGraph(
                "Complex values cannot be coerced into real inputs"
            )
        if not isinstance(value, (torch.fx.Node, Real, complex)):
            raise UnsupportedScalarGraph(
                "Expected an FX float value or numeric literal"
            )
        values.append(value)
    return values


def _validate(gm):
    if not isinstance(gm, torch.fx.GraphModule):
        raise TypeError("compile_scalar_fx requires a torch.fx.GraphModule")
    placeholders, calls, output = [], [], None
    logical_types = {}
    for node in gm.graph.nodes:
        if node.op == "placeholder":
            if (
                node.type not in (None, float, int, complex, bool)
                and _float_list_input(node) is None
            ):
                raise UnsupportedScalarGraph(
                    "Scalar FX placeholders need a supported float/int/complex/bool type"
                )
            placeholders.append(node)
            logical_types[node] = _scalar_node_type(node)
        elif node.op == "call_function" and node.target in _LOWERINGS:
            arguments = _arguments(node)
            if (
                node.target in _REAL_PREDICATES
                and node.target in _GENERIC_COMPLEX_TARGETS
            ):
                kinds = {
                    logical_types[value]
                    if isinstance(value, torch.fx.Node)
                    else type(value)
                    for value in arguments
                }
                if kinds == {complex, int}:
                    raise UnsupportedScalarGraph(
                        "ATen generic comparison has no bool result for complex/int"
                    )
            for schema_arg, value in zip(
                node.target._schema.arguments, arguments
            ):
                if isinstance(value, torch.fx.Node):
                    actual_type = logical_types[value]
                    if (actual_type is bool) != (
                        str(schema_arg.type) == "bool"
                    ):
                        raise UnsupportedScalarGraph(
                            "A bool argument needs a typed bool FX value"
                        )
                    if (
                        isinstance(actual_type, FloatListInput)
                        and str(schema_arg.type) != "List[float]"
                    ):
                        raise UnsupportedScalarGraph(
                            "Expected a scalar, got float[]"
                        )
                    if (
                        str(schema_arg.type) == "complex"
                        and actual_type is not complex
                    ):
                        raise UnsupportedScalarGraph(
                            "A complex argument needs a complex FX value"
                        )
                    if actual_type is complex and (
                        str(schema_arg.type) == "float"
                        or (
                            str(schema_arg.type) == "number"
                            and node.target not in _GENERIC_COMPLEX_TARGETS
                        )
                    ):
                        raise UnsupportedScalarGraph(
                            "A real Scalar argument cannot consume a complex FX value"
                        )
                    if str(schema_arg.type) == "int" and actual_type is not int:
                        raise UnsupportedScalarGraph(
                            "An int argument needs an int FX value"
                        )
            calls.append(node)
            logical_types[node] = _scalar_node_type(node)
        elif node.op == "output":
            output = node.args[0]
        else:
            raise UnsupportedScalarGraph(
                f"Unsupported Scalar FX node: {node.op}:{node.target}"
            )
    if output is None or not placeholders or not calls:
        raise UnsupportedScalarGraph(
            "A runtime Scalar graph needs inputs, arithmetic and outputs"
        )
    outputs = _output_nodes(output)
    if any(
        logical_types[node] not in (float, int, complex, bool)
        for node in outputs
    ):
        raise UnsupportedScalarGraph(
            "Scalar runtime outputs require supported typed numeric values"
        )
    reachable = set()

    def visit(node):
        if node in reachable:
            return
        reachable.add(node)
        for parent in node.all_input_nodes:
            visit(parent)

    for node in outputs:
        visit(node)
    if any(node not in reachable for node in calls):
        raise UnsupportedScalarGraph(
            "Dead Scalar operations do not provide runtime evidence"
        )
    return placeholders, calls, output, outputs


class ScalarCompiledModule:
    """A compiled explicit Scalar FX graph; one native callable for all values."""

    def __init__(
        self, compiler, fx, graph, executor, placeholders, output, outputs
    ):
        self.compiler = compiler
        self.fx = fx
        self.graph = graph
        self._executor = executor
        self._placeholders = tuple(node.name for node in placeholders)
        self._placeholder_types = tuple(
            _scalar_node_type(node) for node in placeholders
        )
        self._strict_float_placeholders = {
            value.name
            for node in fx.graph.nodes
            if node.op == "call_function" and _is_generic_target(node.target)
            for value in _arguments(node)
            if isinstance(value, torch.fx.Node)
            and value.op == "placeholder"
            and value.type is not int
        }
        self._output = output
        self._outputs = outputs
        self._output_types = {
            node.name: _scalar_node_type(node) for node in outputs
        }
        self.call_count = 0
        self.lowered_targets = tuple(
            str(node.target)
            for node in fx.graph.nodes
            if node.op == "call_function"
        )

    @property
    def ir(self):
        return str(self.graph._imported_module)

    def __call__(self, *args, **kwargs):
        if len(args) > len(self._placeholders):
            raise TypeError("Too many Scalar arguments")
        bound = dict(zip(self._placeholders, args))
        for key, value in kwargs.items():
            if key not in self._placeholders or key in bound:
                raise TypeError(f"Unknown or duplicate Scalar argument: {key}")
            bound[key] = value
        if set(bound) != set(self._placeholders):
            raise TypeError("Missing Scalar arguments")
        values = [bound[name] for name in self._placeholders]
        boxed = []
        for name, value, logical_type in zip(
            self._placeholders, values, self._placeholder_types
        ):
            if isinstance(logical_type, FloatListInput):
                if (
                    not isinstance(value, (list, tuple))
                    or len(value) != logical_type.length
                    or any(type(item) not in (float, int) for item in value)
                ):
                    raise TypeError(
                        f"This FX list requires {logical_type.length} real values"
                    )
                boxed.append(torch.tensor(value or [0.0], dtype=torch.float64))
            elif logical_type is complex:
                if type(value) is not complex:
                    raise TypeError(
                        "This complex FX profile requires a Python complex value"
                    )
                boxed.append(
                    torch.tensor([value.real, value.imag], dtype=torch.float64)
                )
            elif logical_type is bool:
                if type(value) is not bool:
                    raise TypeError(
                        "Bool Scalar inputs require Python bool values"
                    )
                boxed.append(torch.tensor([value], dtype=torch.bool))
            elif logical_type is int:
                boxed.append(
                    torch.tensor([_check_int64(value)], dtype=torch.int64)
                )
            else:
                if (
                    name in self._strict_float_placeholders
                    and type(value) is not float
                ):
                    raise TypeError(
                        "This generic Scalar FX profile requires Python float; int/complex/bool need separate supported profiles"
                    )
                if not isinstance(value, Real):
                    raise TypeError(
                        "Scalar float arguments must be real Python numbers"
                    )
                boxed.append(torch.tensor([value], dtype=torch.float64))
        actual = self._executor(*boxed)
        if len(actual) != len(self._outputs):
            raise RuntimeError(
                "Scalar execution returned the wrong number of values"
            )
        results = {}
        for node, value in zip(self._outputs, actual):
            logical_type = self._output_types[node.name]
            expected_dtype = {bool: torch.bool, int: torch.int64}.get(
                logical_type, torch.float64
            )
            expected_size = 2 if logical_type is complex else 1
            if (
                value.dtype != expected_dtype
                or value.numel() != expected_size
                or (logical_type is complex and tuple(value.shape) != (2,))
            ):
                raise RuntimeError(
                    "Scalar execution returned an invalid typed buffer"
                )
            result = (
                complex(value[0].item(), value[1].item())
                if logical_type is complex
                else value.item()
            )
            if type(result) is not logical_type:
                raise RuntimeError(
                    "Scalar execution returned the wrong Python type"
                )
            results[node.name] = result
        self.call_count += 1
        return _rebuild_output(self._output, results)


def _scalar_storage_size(node):
    profile = _float_list_input(node)
    if profile is not None:
        # Provide valid storage even for a zero-length logical list.
        return max(1, profile.length)
    return 2 if node.type is complex else 1


def compile_scalar_fx(compiler, gm):
    """Lower original typed ATen Scalar targets, without Dynamo or AOT folding.

    Only explicit live Scalar FX outputs are accepted. In particular, a Dynamo
    graph returning () or a host literal is never upgraded to runtime evidence.
    The graph uses a private Scalar lowering registry; the compiler's ordinary
    operation maps and lowering registry are never modified.
    """
    placeholders, calls, output, outputs = _validate(gm)
    dtype = compiler._torch_dtype_translate("torch.float64")
    integer_dtype = compiler._torch_dtype_translate("torch.int64")
    bool_dtype = compiler._torch_dtype_translate("torch.bool")
    registry = dict(compiler._ops_registry)
    registry["_ScalarRuntimeOp"] = _lower_scalar_op
    registry["_ScalarLiteralOp"] = _lower_scalar_literal
    registry["_ScalarPowConditionOp"] = _lower_pow_condition
    registry["_ScalarRoundConditionOp"] = _lower_round_condition
    graph = Graph(registry, "forward", DeviceType.CPU)
    for node in placeholders:
        graph.add_node(
            _node(
                PlaceholderOp,
                node.name,
                (),
                [user.name for user in node.users],
                {int: integer_dtype, bool: bool_dtype}.get(node.type, dtype),
                size=_scalar_storage_size(node),
            ),
            NodeType.InputNode,
        )
    literal_count = 0
    for node in calls:
        lowering = _LOWERINGS[node.target]
        operands = []
        operand_types = []
        for argument, value in zip(
            node.target._schema.arguments, _arguments(node)
        ):
            if isinstance(value, torch.fx.Node):
                operands.append(value)
                operand_types.append(_scalar_node_type(value))
            else:
                name = f"_scalar_literal_{literal_count}"
                literal_count += 1
                literal_type = (
                    type(value)
                    if str(argument.type) == "number"
                    else (
                        {"complex": complex, "int": int, "bool": bool}.get(
                            str(argument.type), float
                        )
                    )
                )
                literal = _node(
                    _ScalarLiteralOp,
                    name,
                    (),
                    [node.name],
                    {int: integer_dtype, bool: bool_dtype}.get(
                        literal_type, dtype
                    ),
                    size=2 if literal_type is complex else 1,
                )
                literal.literal_type = literal_type
                literal.literal_value = (
                    _check_int64(value)
                    if literal_type is int
                    else value
                    if literal_type in (complex, bool)
                    else float(value)
                )
                graph.add_node(literal)
                operands.append(name)
                operand_types.append(literal_type)
        if (
            lowering.kind in {"ceil_to_i64", "floor_to_i64"}
            and operand_types[0] is float
        ):
            condition_name = f"_scalar_round_condition_{node.name}"
            assertion_name = f"_scalar_round_assertion_{node.name}"
            condition = _node(
                _ScalarRoundConditionOp,
                condition_name,
                operands,
                [assertion_name],
                bool_dtype,
            )
            graph.add_node(condition)
            assertion = _node(
                RuntimeAssertOp,
                assertion_name,
                [condition_name],
                [],
                bool_dtype,
            )
            assertion.add_argument("Cannot convert float to integer")
            operand = operands[0]
            assertion.kwargs["error_value"] = (
                operand.name if isinstance(operand, torch.fx.Node) else operand
            )
            assertion.kwargs["error_formatter"] = _float_to_integer_error
            graph.add_node(assertion)
        if node.target in _GUARDED_POW_TARGETS:
            condition_name = f"_scalar_pow_condition_{node.name}"
            assertion_name = f"_scalar_pow_assertion_{node.name}"
            condition = _node(
                _ScalarPowConditionOp,
                condition_name,
                operands,
                [assertion_name],
                bool_dtype,
            )
            graph.add_node(condition)
            assertion = _node(
                RuntimeAssertOp,
                assertion_name,
                [condition_name],
                [],
                bool_dtype,
            )
            assertion.add_argument("0.0 cannot be raised to a negative power")
            graph.add_node(assertion)
        lowered = _node(
            _ScalarRuntimeOp,
            node.name,
            operands,
            [user.name for user in node.users],
            {int: integer_dtype, bool: bool_dtype}.get(
                _scalar_node_type(node), dtype
            ),
            size=2 if _scalar_node_type(node) is complex else 1,
        )
        lowered.scalar_argument_types = tuple(operand_types)
        lowered.scalar_kind = lowering.kind
        lowered._scalar_runtime_target = str(node.target)
        lowered._scalar_runtime_schema = str(node.target._schema)
        graph.add_node(lowered)
    graph.add_node(_node(OutputOp, "output", outputs, [], dtype))
    graph._params_ref = []
    graph._runtime_inputs_ref = [
        torch.zeros(
            _scalar_storage_size(node),
            dtype={int: torch.int64, bool: torch.bool}.get(
                node.type, torch.float64
            ),
        )
        for node in placeholders
    ]
    compiler._imported_params[graph] = []
    compiler._imported_graphs.append(graph)
    try:
        executor = compiler._dynamo_run_for_graph(graph)
    except Exception:
        compiler._imported_graphs.remove(graph)
        compiler._imported_params.pop(graph, None)
        raise
    return ScalarCompiledModule(
        compiler, gm, graph, executor, placeholders, output, outputs
    )


def scalar_fx(target, *, input_types=None):
    """Build original exact Scalar FX with explicit supported input domain.

    Each generic profile has static Python int/float/complex types. Only the
    explicitly registered complex and typed bool domains are supported.
    Each callable uses one fixed runtime type profile.
    Logical complex inputs/results use paired-f64 native buffers.
    """
    if target not in _LOWERINGS:
        raise UnsupportedScalarGraph(
            f"Unsupported exact Scalar target: {target}"
        )
    arguments = target._schema.arguments
    if _LOWERINGS[target].kind == "sum_float_list":
        profiles = (FloatListInput(3),) if input_types is None else input_types
        if len(profiles) != 1 or not isinstance(profiles[0], FloatListInput):
            raise UnsupportedScalarGraph(
                "sum.float requires one float[] profile"
            )
        graph = torch.fx.Graph()
        values = graph.placeholder("values", type_expr=list)
        values.meta["buddy_scalar_input"] = profiles[0]
        graph.output(graph.call_function(target, (values,)))
        return torch.fx.GraphModule({}, graph)
    exact_types = {"complex": complex, "int": int, "bool": bool, "float": float}
    declared_types = tuple(str(argument.type) for argument in arguments)
    if input_types is None:
        input_types = tuple(
            exact_types.get(kind, float) for kind in declared_types
        )
    if len(input_types) != len(arguments) or any(
        kind not in (int, float, complex, bool) for kind in input_types
    ):
        raise UnsupportedScalarGraph(
            "Scalar FX requires explicit scalar input types"
        )
    if (
        target in _REAL_PREDICATES
        and target in _GENERIC_COMPLEX_TARGETS
        and set(input_types) == {complex, int}
    ):
        raise UnsupportedScalarGraph(
            "ATen generic comparison has no bool result for complex/int"
        )
    for declared, kind in zip(declared_types, input_types):
        if declared == "number":
            if kind is bool or (
                kind is complex and target not in _GENERIC_COMPLEX_TARGETS
            ):
                raise UnsupportedScalarGraph(
                    "Unsupported generic Scalar input profile"
                )
        elif kind is not exact_types.get(declared):
            raise UnsupportedScalarGraph(
                "Scalar FX input type conflicts with exact schema"
            )
    graph = torch.fx.Graph()
    args = [
        graph.placeholder(argument.name, type_expr=kind)
        for argument, kind in zip(arguments, input_types)
    ]
    result = graph.call_function(target, tuple(args))
    graph.output(result)
    return torch.fx.GraphModule({}, graph)
