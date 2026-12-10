# ===- _distance.py -----------------------------------------------------------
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
# CPU pdist/cdist forward and backward lowerings with ATen batch and norm rules.
#
# ===---------------------------------------------------------------------------

import math as pymath
import struct

import buddy_mlir.ir as ir
from buddy_mlir.dialects import arith, math, scf, tensor, tosa


def _ix(n):
    return arith.ConstantOp(ir.IndexType.get(), n).result


def _fp(t, n):
    return arith.ConstantOp(t, ir.FloatAttr.get(t, float(n))).result


def _empty_or_zero(shape, elem, zero=False):
    if zero and pymath.prod(shape):
        ty = ir.RankedTensorType.get(shape, elem)
        return tosa.ConstOp(
            ir.DenseElementsAttr.get_splat(
                ty,
                ir.IntegerAttr.get(elem, 0)
                if isinstance(elem, ir.IntegerType)
                else ir.FloatAttr.get(elem, 0.0),
            )
        ).result
    return tensor.EmptyOp(shape, elem).result


def _loops(shape, output, cell, indices=()):
    if len(indices) == len(shape):
        return tensor.InsertOp(cell(indices), output, list(indices)).result
    loop = scf.ForOp(
        _ix(0), _ix(shape[len(indices)]), _ix(1), iter_args=[output]
    )
    with ir.InsertionPoint(loop.body):
        value = _loops(
            shape,
            loop.inner_iter_args[0],
            cell,
            indices + (loop.induction_variable,),
        )
        scf.YieldOp([value])
    return loop.results[0]


def _reduce(size, initial, body):
    loop = scf.ForOp(_ix(0), _ix(size), _ix(1), iter_args=[initial])
    with ir.InsertionPoint(loop.body):
        scf.YieldOp([body(loop.induction_variable, loop.inner_iter_args[0])])
    return loop.results[0]


def _rounded_p(p, elem):
    p = float(p)
    if str(elem) == "f32":
        try:
            return struct.unpack("f", struct.pack("f", p))[0]
        except OverflowError:
            return pymath.copysign(pymath.inf, p)
    return p


def _term(diff, p, elem):
    absolute = math.AbsFOp(diff).result
    if p == 0:
        return arith.MinimumFOp(
            math.CeilOp(absolute).result, _fp(elem, 1)
        ).result
    if p == 1 or pymath.isinf(p):
        return absolute
    if p == 2:
        return arith.MulFOp(diff, diff).result
    return math.PowFOp(absolute, _fp(elem, p)).result


def _finish(total, p, elem):
    if p == 2:
        return math.SqrtOp(total).result
    if p in (0, 1) or pymath.isinf(p):
        return total
    f64 = ir.F64Type.get()
    wide = arith.ExtFOp(f64, total).result if str(elem) == "f32" else total
    wide = math.PowFOp(wide, _fp(f64, 1.0 / p)).result
    return arith.TruncFOp(elem, wide).result if str(elem) == "f32" else wide


def _shape(value):
    ty = ir.RankedTensorType(value.type)
    shape = list(ty.shape)
    if any(n < 0 for n in shape):
        raise NotImplementedError("distance lowering requires static shapes")
    return shape, ty.element_type


def _check_float(elem):
    if str(elem) not in ("f32", "f64"):
        raise NotImplementedError(
            "nonempty CPU distance kernels require float32/float64"
        )


def lower_pdist_forward(node, symbols):
    value = symbols[(str(node.args[0]), 0)]
    shape, elem = _shape(value)
    n = shape[0]
    if n <= 1:
        return _empty_or_zero([0], elem)
    if len(shape) != 2:
        raise NotImplementedError("pdist requires rank two")
    d = shape[1]
    count = n * (n - 1) // 2
    if d == 0:
        return _empty_or_zero([count], elem, True)
    _check_float(elem)
    p = _rounded_p(node.args[1] if len(node.args) > 1 else 2.0, elem)
    outer = scf.ForOp(
        _ix(0), _ix(n), _ix(1), iter_args=[_empty_or_zero([count], elem)]
    )
    with ir.InsertionPoint(outer.body):
        i = outer.induction_variable
        inner = scf.ForOp(
            arith.AddIOp(i, _ix(1)).result,
            _ix(n),
            _ix(1),
            iter_args=[outer.inner_iter_args[0]],
        )
        with ir.InsertionPoint(inner.body):
            j = inner.induction_variable

            def pair(k, acc):
                a = tensor.ExtractOp(value, [i, k]).result
                b = tensor.ExtractOp(value, [j, k]).result
                term = _term(arith.SubFOp(a, b).result, p, elem)
                return (
                    arith.MaximumFOp(acc, term).result
                    if pymath.isinf(p)
                    else arith.AddFOp(acc, term).result
                )

            total = _finish(_reduce(d, _fp(elem, 0), pair), p, elem)
            prefix = arith.DivUIOp(
                arith.MulIOp(i, arith.SubIOp(_ix(2 * n - 1), i).result).result,
                _ix(2),
            ).result
            offset = arith.SubIOp(arith.SubIOp(j, i).result, _ix(1)).result
            index = arith.AddIOp(prefix, offset).result
            scf.YieldOp(
                [
                    tensor.InsertOp(
                        total, inner.inner_iter_args[0], [index]
                    ).result
                ]
            )
        scf.YieldOp([inner.results[0]])
    return outer.results[0]


def _broadcast(a, b):
    out = []
    for i in range(1, max(len(a), len(b)) + 1):
        x = a[-i] if i <= len(a) else 1
        y = b[-i] if i <= len(b) else 1
        if x != y and x != 1 and y != 1:
            raise ValueError("incompatible cdist batch dimensions")
        out.append(y if x == 1 else x)
    return out[::-1]


def _extract_batch(value, shape, batch, row, col):
    prefix = batch[len(batch) - len(shape[:-2]) :] if shape[:-2] else ()
    indices = [
        _ix(0) if n == 1 else index for n, index in zip(shape[:-2], prefix)
    ]
    return tensor.ExtractOp(value, indices + [row, col]).result


def lower_cdist_forward(node, symbols):
    a = symbols[(str(node.args[0]), 0)]
    b = symbols[(str(node.args[1]), 0)]
    sa, elem = _shape(a)
    sb, elem_b = _shape(b)
    if len(sa) < 2 or len(sb) < 2 or sa[-1] != sb[-1]:
        raise ValueError("cdist expects rank >=2 and equal feature sizes")
    if str(elem) not in ("f16", "bf16", "f32", "f64") or str(elem_b) not in (
        "f16",
        "bf16",
        "f32",
        "f64",
    ):
        raise ValueError("cdist only supports floating-point inputs")
    raw_p = float(node.args[2]) if len(node.args) > 2 else 2.0
    mode = node.args[3] if len(node.args) > 3 else None
    mode = 0 if mode is None else int(mode)
    if not raw_p >= 0 or mode not in (0, 1, 2):
        raise ValueError("invalid cdist p or compute mode")
    shape = _broadcast(sa[:-2], sb[:-2]) + [sa[-2], sb[-2]]
    if not pymath.prod(shape) or sa[-1] == 0:
        return _empty_or_zero(shape, elem, sa[-1] == 0)
    if elem != elem_b:
        raise ValueError("nonempty cdist requires matching input dtypes")
    p = _rounded_p(raw_p, elem)
    if raw_p == 2 and (
        mode == 1 or (mode == 0 and (sa[-2] > 25 or sb[-2] > 25))
    ):
        return _cdist_mm(a, b, sa, sb, shape, elem)

    _check_float(elem)

    def cell(indices):
        batch, i, j = indices[:-2], indices[-2], indices[-1]

        def pair(k, acc):
            x = _extract_batch(a, sa, batch, i, k)
            y = _extract_batch(b, sb, batch, j, k)
            term = _term(arith.SubFOp(x, y).result, p, elem)
            if pymath.isinf(p):
                # CPU scalar std::max ignores a NaN update.
                return arith.SelectOp(
                    arith.CmpFOp(arith.CmpFPredicate.OLT, acc, term).result,
                    term,
                    acc,
                ).result
            return arith.AddFOp(acc, term).result

        return _finish(_reduce(sa[-1], _fp(elem, 0), pair), p, elem)

    return _loops(shape, _empty_or_zero(shape, elem, True), cell)


def _derivative(diff, grad, dist, raw_p, elem):
    zero = _fp(elem, 0)
    one = _fp(elem, 1)
    if raw_p == 0:
        return zero
    minus_one = _fp(elem, -1)
    positive = arith.MinimumFOp(
        arith.MaximumFOp(zero, math.CeilOp(diff).result).result, one
    ).result
    negative = arith.MinimumFOp(
        arith.MaximumFOp(minus_one, math.FloorOp(diff).result).result, zero
    ).result
    sign = arith.AddFOp(positive, negative).result
    if raw_p == 1:
        return arith.MulFOp(grad, sign).result
    absolute = math.AbsFOp(diff).result
    if pymath.isinf(raw_p) and raw_p > 0:
        gate = arith.SubFOp(
            one,
            arith.MinimumFOp(
                one,
                math.CeilOp(
                    math.AbsFOp(arith.SubFOp(absolute, dist).result).result
                ).result,
            ).result,
        ).result
        return arith.MulFOp(arith.MulFOp(grad, sign).result, gate).result
    p = _fp(elem, _rounded_p(raw_p, elem))
    if raw_p == 2:
        value = arith.DivFOp(arith.MulFOp(grad, diff).result, dist).result
    else:
        exponent = arith.SubFOp(p, one).result
        if raw_p < 2:
            value = arith.MulFOp(
                sign, math.PowFOp(absolute, exponent).result
            ).result
        else:
            value = arith.MulFOp(
                diff,
                math.PowFOp(
                    absolute, arith.SubFOp(p, _fp(elem, 2)).result
                ).result,
            ).result
        value = arith.DivFOp(
            arith.MulFOp(value, grad).result, math.PowFOp(dist, exponent).result
        ).result
        if raw_p < 1:
            value = arith.SelectOp(
                arith.CmpFOp(arith.CmpFPredicate.OEQ, diff, zero).result,
                zero,
                value,
            ).result
    return arith.SelectOp(
        arith.CmpFOp(arith.CmpFPredicate.OEQ, dist, zero).result, zero, value
    ).result


def lower_pdist_backward(node, symbols):
    grad, value, cache = [symbols[(str(node.args[k]), 0)] for k in (0, 1, 3)]
    shape, elem = _shape(value)
    if len(shape) != 2:
        raise ValueError("pdist backward expects rank two")
    n, d = shape
    if n == 0 or d == 0:
        return _empty_or_zero(shape, elem, True)
    _check_float(elem)
    if n == 1:
        return _empty_or_zero(shape, elem, True)
    p = float(node.args[2])

    def cell(indices):
        i, k = indices

        def other(j, acc):
            neq = arith.CmpIOp(arith.CmpIPredicate.ne, i, j).result
            region = scf.IfOp(neq, [elem], has_else=True)
            with ir.InsertionPoint(region.then_block):
                lt = arith.CmpIOp(arith.CmpIPredicate.ult, i, j).result
                lo = arith.SelectOp(lt, i, j).result
                hi = arith.SelectOp(lt, j, i).result
                prefix = arith.DivUIOp(
                    arith.MulIOp(
                        lo, arith.SubIOp(_ix(2 * n - 1), lo).result
                    ).result,
                    _ix(2),
                ).result
                index = arith.AddIOp(
                    prefix,
                    arith.SubIOp(arith.SubIOp(hi, lo).result, _ix(1)).result,
                ).result
                g = tensor.ExtractOp(grad, [index]).result
                dist = tensor.ExtractOp(cache, [index]).result
                diff = arith.SubFOp(
                    tensor.ExtractOp(value, [i, k]).result,
                    tensor.ExtractOp(value, [j, k]).result,
                ).result
                scf.YieldOp(
                    [
                        arith.AddFOp(
                            acc, _derivative(diff, g, dist, p, elem)
                        ).result
                    ]
                )
            with ir.InsertionPoint(region.else_block):
                scf.YieldOp([acc])
            return region.results[0]

        return _reduce(n, _fp(elem, 0), other)

    return _loops(shape, _empty_or_zero(shape, elem), cell)


def lower_cdist_backward(node, symbols):
    grad, a, b, cache = [symbols[(str(node.args[k]), 0)] for k in (0, 1, 2, 4)]
    sa, elem = _shape(a)
    sb, _ = _shape(b)
    p = float(node.args[3])
    batch_shape = _broadcast(sa[:-2], sb[:-2])
    out_shape = batch_shape + sa[-2:]
    if (
        sa[-2] == 0
        or sb[-2] == 0
        or sa[-1] == 0
        or not pymath.prod(batch_shape)
    ):
        return _empty_or_zero(out_shape, elem, True)
    _check_float(elem)
    shape = out_shape

    def cell(indices):
        batch, i, k = indices[:-2], indices[-2], indices[-1]

        def other(j, acc):
            g = tensor.ExtractOp(grad, list(batch) + [i, j]).result
            dist = tensor.ExtractOp(cache, list(batch) + [i, j]).result
            diff = arith.SubFOp(
                _extract_batch(a, sa, batch, i, k),
                _extract_batch(b, sb, batch, j, k),
            ).result
            return arith.AddFOp(acc, _derivative(diff, g, dist, p, elem)).result

        return _reduce(sb[-2], _fp(elem, 0), other)

    return _loops(shape, _empty_or_zero(shape, elem), cell)


def _cdist_mm(a, b, sa, sb, shape, elem):
    from buddy.compiler.ops.tosa import (
        _create_mul_shift_operand,
        _create_permutation_attr,
        _create_shape_operand,
        _create_zero_point_tensor,
    )

    batch = shape[:-2]
    batches = pymath.prod(batch)
    m, n, d = sa[-2], sb[-2], sa[-1]
    reduced = str(elem) in ("f16", "bf16")
    accum = ir.F32Type.get() if reduced else elem

    def expanded(value, src_shape, rows):
        out_shape = batch + [rows, d]

        def cell(indices):
            return _extract_batch(
                value, src_shape, indices[:-2], indices[-2], indices[-1]
            )

        full = _loops(out_shape, _empty_or_zero(out_shape, elem), cell)
        return tosa.ReshapeOp(
            full, _create_shape_operand([batches, rows, d])
        ).result

    aa, bb = expanded(a, sa, m), expanded(b, sb, n)

    def norm(value, rows):
        row_shape = [batches, rows, d]
        square = tosa.MulOp(
            ir.RankedTensorType.get(row_shape, elem),
            value,
            value,
            _create_mul_shift_operand(),
        ).result
        if reduced:
            square = tosa.CastOp(
                ir.RankedTensorType.get(row_shape, accum), square
            ).result
        total = tosa.ReduceSumOp(
            square, ir.IntegerAttr.get(ir.IntegerType.get_signless(32), 2)
        ).result
        if reduced:
            total = tosa.CastOp(
                ir.RankedTensorType.get([batches, rows, 1], elem), total
            ).result
        return total

    def ones(rows):
        ty = ir.RankedTensorType.get([batches, rows, 1], elem)
        return tosa.ConstOp(
            ir.DenseElementsAttr.get_splat(ty, ir.FloatAttr.get(elem, 1.0))
        ).result

    neg_ty = ir.RankedTensorType.get([1, 1, 1], elem)
    minus_two = tosa.ConstOp(
        ir.DenseElementsAttr.get_splat(neg_ty, ir.FloatAttr.get(elem, -2.0))
    ).result
    scaled = tosa.MulOp(
        ir.RankedTensorType.get([batches, m, d], elem),
        aa,
        minus_two,
        _create_mul_shift_operand(),
    ).result
    lhs = tosa.ConcatOp([scaled, norm(aa, m), ones(m)], 2).result
    rhs = tosa.ConcatOp([bb, ones(n), norm(bb, n)], 2).result
    rhs = tosa.TransposeOp(
        ir.RankedTensorType.get([batches, d + 2, n], elem),
        rhs,
        _create_permutation_attr([0, 2, 1]),
    ).result
    if reduced:
        lhs = tosa.CastOp(
            ir.RankedTensorType.get([batches, m, d + 2], accum), lhs
        ).result
        rhs = tosa.CastOp(
            ir.RankedTensorType.get([batches, d + 2, n], accum), rhs
        ).result
    product = tosa.MatMulOp(
        ir.RankedTensorType.get([batches, m, n], accum),
        lhs,
        rhs,
        _create_zero_point_tensor(lhs),
        _create_zero_point_tensor(rhs),
    ).result
    if reduced:
        product = tosa.CastOp(
            ir.RankedTensorType.get([batches, m, n], elem), product
        ).result
    full = tosa.ReshapeOp(product, _create_shape_operand(shape)).result

    def cell(indices):
        value = tensor.ExtractOp(full, list(indices)).result
        if reduced:
            value = arith.ExtFOp(accum, value).result
        value = math.SqrtOp(
            arith.MaximumFOp(value, _fp(accum, 0)).result
        ).result
        return arith.TruncFOp(elem, value).result if reduced else value

    return _loops(shape, _empty_or_zero(shape, elem), cell)
