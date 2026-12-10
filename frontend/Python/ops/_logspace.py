# ===- _logspace.py -----------------------------------------------------------
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# ===---------------------------------------------------------------------------
#
# ATen CPU logspace lowering preserving endpoint casts and native pow branches.
#
# ===---------------------------------------------------------------------------

import platform

import buddy_mlir.ir as ir
from buddy_mlir.dialects import arith, linalg, llvm, math, tensor, vector
from buddy_mlir.dialects import complex as complex_dialect

from .linalg import _cast_copy_scalar
from .utils import mlir_element_type_get


def _float(dtype, value):
    return arith.ConstantOp(dtype, ir.FloatAttr.get(dtype, value)).result


def _declare_native_function(name, args, result):
    signature = ir.Type.parse(
        f"!llvm.func<{result} ({', '.join(map(str, args))})>"
    )
    module = ir.InsertionPoint.current.block.owner.operation
    while module.parent is not None:
        module = module.parent
    block = module.regions[0].blocks[0]
    for op in block.operations:
        attrs = op.operation.attributes
        if (
            "sym_name" in attrs
            and ir.StringAttr(attrs["sym_name"]).value == name
        ):
            if (
                op.operation.name != "llvm.func"
                or ir.TypeAttr(attrs["function_type"]).value != signature
            ):
                raise ValueError(f"conflicting native {name} declaration")
            return
    with ir.InsertionPoint(block):
        llvm.LLVMFuncOp(name, ir.TypeAttr.get(signature))


def _complex_pow(base, exponent):
    ty = exponent.type
    element = ty.element_type
    args = [
        base,
        _float(element, 0.0),
        complex_dialect.ReOp(exponent).result,
        complex_dialect.ImOp(exponent).result,
    ]
    is_float = isinstance(element, ir.F32Type)
    name = "cpowf" if is_float else "cpow"
    machine = platform.machine()
    returns_vector = machine in {"x86_64", "AMD64"} and is_float
    if returns_vector:
        result_type = ir.VectorType.get([2], element)
        args = [
            vector.FromElementsOp(result_type, args[i : i + 2]).result
            for i in (0, 2)
        ]
    else:
        result_type = ir.Type.parse(f"!llvm.struct<({element}, {element})>")
        if machine in {"aarch64", "arm64"}:
            pair_type = ir.Type.parse(f"!llvm.array<2 x {element}>")
            packed = []
            for i in (0, 2):
                pair = llvm.UndefOp(pair_type).result
                for position, value in enumerate(args[i : i + 2]):
                    pair = llvm.InsertValueOp(pair, value, [position]).result
                packed.append(pair)
            args = packed
        elif machine not in {"x86_64", "AMD64", "riscv64"}:
            lift = complex_dialect.CreateOp(ty, base, args[1]).result
            return complex_dialect.PowOp(lift, exponent).result
    _declare_native_function(name, [a.type for a in args], result_type)
    packed_result = llvm.CallOp(
        result_type,
        args,
        [],
        ir.DenseI32ArrayAttr.get([]),
        callee=ir.FlatSymbolRefAttr.get(name),
    ).result
    if returns_vector:
        pieces = [
            vector.ExtractOp(packed_result, [], [i]).result for i in (0, 1)
        ]
    else:
        pieces = [
            llvm.ExtractValueOp(element, packed_result, [i]).result
            for i in (0, 1)
        ]
    return complex_dialect.CreateOp(ty, *pieces).result


def _complex_logspace_exponent(start, end, index, reverse, steps, first_half):
    dtype = start.type
    element = dtype.element_type
    zero = _float(element, 0.0)
    span = complex_dialect.CreateOp(
        dtype, _float(element, float(steps - 1)), zero
    ).result
    delta = complex_dialect.SubOp(end, start).result
    step = complex_dialect.DivOp(delta, span).result

    def distance(ordinal):
        value = arith.SIToFPOp(element, ordinal).result
        return complex_dialect.CreateOp(dtype, value, zero).result

    left = complex_dialect.AddOp(
        start, complex_dialect.MulOp(step, distance(index)).result
    ).result
    right = complex_dialect.SubOp(
        end, complex_dialect.MulOp(step, distance(reverse)).result
    ).result
    return arith.SelectOp(first_half, left, right).result


def _real_step(start, end, steps):
    dtype = start.type
    f64 = ir.F64Type.get()
    if isinstance(dtype, ir.IntegerType):
        widened = ir.IntegerType.get_signless(max(32, dtype.width))
        lhs, rhs = (_cast_copy_scalar(v, widened) for v in (start, end))
        difference = arith.SubIOp(rhs, lhs).result
    elif str(dtype) in {"f16", "bf16"}:
        lhs, rhs = (
            _cast_copy_scalar(v, ir.F32Type.get()) for v in (start, end)
        )
        difference = _cast_copy_scalar(arith.SubFOp(rhs, lhs).result, dtype)
    else:
        difference = arith.SubFOp(end, start).result
    return arith.DivFOp(
        _cast_copy_scalar(difference, f64), _float(f64, float(steps - 1))
    ).result


def _singleton(start, base, dtype):
    f64 = ir.F64Type.get()
    real_base = _float(f64, base)
    if not isinstance(dtype, ir.ComplexType):
        result = math.PowFOp(real_base, _cast_copy_scalar(start, f64)).result
    else:
        work = ir.ComplexType.get(f64)
        exponent = _cast_copy_scalar(start, work)
        if base > 0:
            re = complex_dialect.ReOp(exponent).result
            im = complex_dialect.ImOp(exponent).result
            magnitude = math.PowFOp(real_base, re).result
            angle = arith.MulFOp(im, math.LogOp(real_base).result).result
            result = complex_dialect.CreateOp(
                work,
                arith.MulFOp(magnitude, math.CosOp(angle).result).result,
                arith.MulFOp(magnitude, math.SinOp(angle).result).result,
            ).result
        else:
            result = _complex_pow(real_base, exponent)
    single = ir.RankedTensorType.get([1], dtype)
    return tensor.FromElementsOp(
        single, [_cast_copy_scalar(result, dtype)]
    ).result


def lower_logspace(node, symbol_table):
    shape = list(node.tensor_meta["shape"])
    dtype = mlir_element_type_get(node.tensor_meta["dtype"])
    steps = int(node.args[2])
    base = float(node.args[3])
    if steps == 0:
        return tensor.EmptyOp(shape, dtype).result
    start, end = (
        tensor.ExtractOp(symbol_table[(str(arg), 0)], []).result
        for arg in node.args[:2]
    )
    if steps == 1:
        return _singleton(start, base, dtype)

    start, end = (_cast_copy_scalar(v, dtype) for v in (start, end))
    is_complex = isinstance(dtype, ir.ComplexType)
    f64 = ir.F64Type.get()
    if is_complex:
        work_complex = (
            ir.ComplexType.get(ir.F32Type.get())
            if isinstance(dtype.element_type, ir.F16Type)
            else dtype
        )
        start, end = (_cast_copy_scalar(v, work_complex) for v in (start, end))
        real_base = _float(work_complex.element_type, base)
    else:
        step = _real_step(start, end, steps)
        start = _cast_copy_scalar(start, f64)
        end = _cast_copy_scalar(end, f64)
        real_base = _float(f64, base)
    output = tensor.EmptyOp(shape, dtype).result
    m = ir.AffineMapAttr.get(ir.AffineMap.get_identity(1))
    generic = linalg.GenericOp(
        [output.type],
        [],
        [output],
        ir.ArrayAttr.get([m]),
        ir.ArrayAttr.get(
            [ir.Attribute.parse("#linalg.iterator_type<parallel>")]
        ),
    )
    body = ir.Block.create_at_start(generic.region, [dtype])
    with ir.InsertionPoint(body):
        i64 = ir.IntegerType.get_signless(64)
        index = arith.IndexCastOp(i64, linalg.IndexOp(0).result).result
        halfway = arith.ConstantOp(i64, steps // 2).result
        past = arith.ConstantOp(i64, steps - 1).result
        first = arith.CmpIOp(arith.CmpIPredicate.slt, index, halfway).result
        reverse = arith.SubIOp(past, index).result
        if is_complex:
            exponent = _complex_logspace_exponent(
                start, end, index, reverse, steps, first
            )
            result = _cast_copy_scalar(_complex_pow(real_base, exponent), dtype)
        else:
            left = math.FmaOp(
                step, arith.SIToFPOp(f64, index).result, start
            ).result
            right = math.FmaOp(
                arith.NegFOp(step).result,
                arith.SIToFPOp(f64, reverse).result,
                end,
            ).result
            exponent = arith.SelectOp(first, left, right).result
            result = _cast_copy_scalar(
                math.PowFOp(real_base, exponent).result, dtype
            )
        linalg.YieldOp([result])
    return generic.result
