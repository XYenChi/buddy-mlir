# ===- utils.py ----------------------------------------------------------------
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
# The element utils of mlir element type and attribute.
#
# ===---------------------------------------------------------------------------

import buddy_mlir.ir as ir
from buddy_mlir.dialects import arith, linalg, scf, tensor
from buddy_mlir.dialects import complex as complex_dialect

from ..graph import TensorDType

LARGE_SPLAT_TENSOR_ELEMENT_THRESHOLD = 10_000
LARGE_ZERO_TENSOR_ELEMENT_THRESHOLD = LARGE_SPLAT_TENSOR_ELEMENT_THRESHOLD


def _argument(node, index, name, default=None):
    if len(node.args) > index:
        return node.args[index]
    return getattr(node, "kwargs", {}).get(name, default)


def _index(value):
    kind = ir.IndexType.get()
    return arith.ConstantOp(kind, ir.IntegerAttr.get(kind, value)).result


def _loops(bounds, states, body, indices=()):
    if not bounds:
        return body(indices, states)
    lower, upper, step = bounds[0]
    loop = scf.ForOp(lower, upper, step, iter_args=states)
    with ir.InsertionPoint(loop.body):
        result = _loops(
            bounds[1:],
            list(loop.inner_iter_args),
            body,
            (*indices, loop.induction_variable),
        )
        scf.YieldOp(result)
    return list(loop.results)


def _integer_sign_cast(value, target_type):
    if value.type == target_type:
        return value
    return ir.Operation.create(
        "builtin.unrealized_conversion_cast",
        operands=[value],
        results=[target_type],
    ).results[0]


def _static_element_count(shape: list[int]) -> int | None:
    if not shape:
        return 1
    count = 1
    for dim in shape:
        try:
            dim = int(dim)
        except (TypeError, ValueError):
            return None
        if dim < 0:
            return None
        count *= dim
    return count


def zero_tensor_value(
    shape: list[int],
    element_type: ir.Type,
    zero_attr: ir.Attribute,
    element_threshold: int = LARGE_ZERO_TENSOR_ELEMENT_THRESHOLD,
) -> ir.Value:
    """Create a zero tensor value without materializing huge f32 literals."""
    return splat_tensor_value(shape, element_type, zero_attr, element_threshold)


def splat_tensor_value(
    shape: list[int],
    element_type: ir.Type,
    element_attr: ir.Attribute,
    element_threshold: int = LARGE_SPLAT_TENSOR_ELEMENT_THRESHOLD,
) -> ir.Value:
    """Create a splat tensor without materializing huge f32 literals."""
    tensor_type = ir.RankedTensorType.get(shape, element_type)
    element_count = _static_element_count(shape)
    if (
        element_count is not None
        and element_count >= element_threshold
        and isinstance(element_type, ir.F32Type)
    ):
        scalar = arith.ConstantOp(element_type, element_attr).result
        empty = tensor.EmptyOp(shape, element_type).result
        return linalg.fill(scalar, outs=[empty])

    attr = ir.DenseElementsAttr.get_splat(tensor_type, element_attr)
    return arith.ConstantOp(tensor_type, attr).result


def complex_splat_tensor_value(
    shape: list[int],
    element_type: ir.Type,
    value,
) -> ir.Value:
    """Create a splat tensor for complex<f16>, complex<f32>, or complex<f64>."""
    if 0 in shape and all(int(d) >= 0 for d in shape):
        return tensor.EmptyOp(shape, element_type).result
    cval = complex(value)
    real_type = ir.ComplexType(element_type).element_type
    re = arith.ConstantOp(
        real_type, ir.FloatAttr.get(real_type, float(cval.real))
    ).result
    im = arith.ConstantOp(
        real_type, ir.FloatAttr.get(real_type, float(cval.imag))
    ).result
    scalar = complex_dialect.CreateOp(element_type, re, im).result
    empty = tensor.EmptyOp(shape, element_type).result
    return linalg.fill(scalar, outs=[empty])


def complex_matmul_generic(lhs: ir.Value, rhs: ir.Value) -> ir.Value:
    """Compute 2D (M,K)@(K,N) or 3D (B,M,K)@(B,K,N) complex matrix multiply."""
    lhs_ty = ir.RankedTensorType(lhs.type)
    rhs_ty = ir.RankedTensorType(rhs.type)
    lhs_shape = [int(d) for d in lhs_ty.shape]
    rhs_shape = [int(d) for d in rhs_ty.shape]
    elem_type = lhs_ty.element_type
    rank = len(lhs_shape)
    if rank == 2:
        m, k = lhs_shape
        _, n = rhs_shape
        out_shape = [m, n]
        d0 = ir.AffineDimExpr.get(0)
        d1 = ir.AffineDimExpr.get(1)
        d2 = ir.AffineDimExpr.get(2)
        maps = [
            ir.AffineMapAttr.get(ir.AffineMap.get(3, 0, [d0, d2])),
            ir.AffineMapAttr.get(ir.AffineMap.get(3, 0, [d2, d1])),
            ir.AffineMapAttr.get(ir.AffineMap.get(3, 0, [d0, d1])),
        ]
        iters = [
            ir.Attribute.parse("#linalg.iterator_type<parallel>"),
            ir.Attribute.parse("#linalg.iterator_type<parallel>"),
            ir.Attribute.parse("#linalg.iterator_type<reduction>"),
        ]
    elif rank == 3:
        b, m, k = lhs_shape
        _, _, n = rhs_shape
        out_shape = [b, m, n]
        d0 = ir.AffineDimExpr.get(0)
        d1 = ir.AffineDimExpr.get(1)
        d2 = ir.AffineDimExpr.get(2)
        d3 = ir.AffineDimExpr.get(3)
        maps = [
            ir.AffineMapAttr.get(ir.AffineMap.get(4, 0, [d0, d1, d3])),
            ir.AffineMapAttr.get(ir.AffineMap.get(4, 0, [d0, d3, d2])),
            ir.AffineMapAttr.get(ir.AffineMap.get(4, 0, [d0, d1, d2])),
        ]
        iters = [
            ir.Attribute.parse("#linalg.iterator_type<parallel>"),
            ir.Attribute.parse("#linalg.iterator_type<parallel>"),
            ir.Attribute.parse("#linalg.iterator_type<parallel>"),
            ir.Attribute.parse("#linalg.iterator_type<reduction>"),
        ]
    else:
        raise ValueError(
            f"complex_matmul_generic expects rank 2 or 3, got {rank}"
        )

    if 0 in out_shape:
        return tensor.EmptyOp(out_shape, elem_type).result
    zero_out = complex_splat_tensor_value(out_shape, elem_type, 0.0)
    if k == 0:
        return zero_out

    out_ty = ir.RankedTensorType.get(out_shape, elem_type)
    op = linalg.GenericOp(
        [out_ty],
        [lhs, rhs],
        [zero_out],
        ir.ArrayAttr.get(maps),
        ir.ArrayAttr.get(iters),
    )
    block = op.regions[0].blocks.append(elem_type, elem_type, elem_type)
    real_elem = ir.ComplexType(elem_type).element_type
    is_f16 = str(real_elem) in ("f16", "bf16")
    work_elem = ir.ComplexType.get(ir.F32Type.get()) if is_f16 else elem_type
    with ir.InsertionPoint(block):
        a, b_val, acc = (
            block.arguments[0],
            block.arguments[1],
            block.arguments[2],
        )
        if is_f16:
            f32 = ir.F32Type.get()

            def _up(z):
                return complex_dialect.CreateOp(
                    work_elem,
                    arith.ExtFOp(f32, complex_dialect.ReOp(z).result).result,
                    arith.ExtFOp(f32, complex_dialect.ImOp(z).result).result,
                ).result

            prod = complex_dialect.MulOp(_up(a), _up(b_val)).result
            summed = complex_dialect.AddOp(_up(acc), prod).result
            res = complex_dialect.CreateOp(
                elem_type,
                arith.TruncFOp(
                    real_elem, complex_dialect.ReOp(summed).result
                ).result,
                arith.TruncFOp(
                    real_elem, complex_dialect.ImOp(summed).result
                ).result,
            ).result
        else:
            prod = complex_dialect.MulOp(a, b_val).result
            res = complex_dialect.AddOp(acc, prod).result
        linalg.YieldOp([res])
    return op.result


def mlir_element_type_get(type_name):
    """
    Get the mlir element type base on TensorDType's enum type.
    Args:
        type_name: The TensorDType's enum type.
    """
    match type_name:
        case TensorDType.Float16:
            return ir.F16Type.get()
        case TensorDType.BFloat16:
            return ir.BF16Type.get()
        case TensorDType.Float32:
            return ir.F32Type.get()
        case TensorDType.Float64:
            return ir.F64Type.get()
        case TensorDType.Complex32:
            return ir.ComplexType.get(ir.F16Type.get())
        case TensorDType.Complex64:
            return ir.ComplexType.get(ir.F32Type.get())
        case TensorDType.Complex128:
            return ir.ComplexType.get(ir.F64Type.get())
        case TensorDType.Int8:
            return ir.IntegerType.get_signless(8)
        case TensorDType.Int16:
            return ir.IntegerType.get_signless(16)
        case TensorDType.Int32:
            return ir.IntegerType.get_signless(32)
        case TensorDType.UInt8:
            return ir.IntegerType.get_unsigned(8)
        case TensorDType.UInt16:
            return ir.IntegerType.get_unsigned(16)
        case TensorDType.UInt32:
            return ir.IntegerType.get_unsigned(32)
        case TensorDType.UInt64:
            return ir.IntegerType.get_unsigned(64)
        case TensorDType.Int64:
            return ir.IntegerType.get_signless(64)
        case TensorDType.Bool:
            return ir.IntegerType.get_signless(1)
        case _:
            raise NotImplementedError(f"Unsupported dtype {type_name}")


def mlir_element_attr_get(type_name, value):
    """
    Get the mlir element attribute base on TensorDType's enum type and value.
    Args:
        type_name: The TensorDType's enum type.
        value: The real value for mlir element attribute.
    """
    match type_name:
        case TensorDType.Float16:
            return ir.FloatAttr.get(ir.F16Type.get(), float(value))
        case TensorDType.BFloat16:
            return ir.FloatAttr.get(ir.BF16Type.get(), float(value))
        case TensorDType.Float32:
            return ir.FloatAttr.get(ir.F32Type.get(), float(value))
        case TensorDType.Float64:
            return ir.FloatAttr.get(ir.F64Type.get(), float(value))
        case TensorDType.Int8:
            return ir.IntegerAttr.get(
                ir.IntegerType.get_signless(8), int(value)
            )
        case TensorDType.Int16:
            return ir.IntegerAttr.get(
                ir.IntegerType.get_signless(16), int(value)
            )
        case TensorDType.Int32:
            return ir.IntegerAttr.get(
                ir.IntegerType.get_signless(32), int(value)
            )
        case TensorDType.UInt8:
            return ir.IntegerAttr.get(
                ir.IntegerType.get_unsigned(8), int(value)
            )
        case TensorDType.UInt16:
            return ir.IntegerAttr.get(
                ir.IntegerType.get_unsigned(16), int(value)
            )
        case TensorDType.UInt32:
            return ir.IntegerAttr.get(
                ir.IntegerType.get_unsigned(32), int(value)
            )
        case TensorDType.UInt64:
            return ir.IntegerAttr.get(
                ir.IntegerType.get_unsigned(64), int(value)
            )
        case TensorDType.Int64:
            return ir.IntegerAttr.get(
                ir.IntegerType.get_signless(64), int(value)
            )
        case TensorDType.Bool:
            return ir.IntegerAttr.get(
                ir.IntegerType.get_signless(1), int(value)
            )
        case _:
            raise NotImplementedError(
                f"Unsupported dtype for attribute {type_name}"
            )
