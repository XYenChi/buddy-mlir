# ===- _special_polynomial.py -------------------------------------------------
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
# CPU lowering for ATen special polynomials with runtime degree and broadcast.
#
# ===---------------------------------------------------------------------------

import buddy_mlir.ir as ir
from buddy_mlir.dialects import arith, linalg, math, scf, tensor

from .linalg import _cast_copy_scalar
from .utils import mlir_element_type_get


def _float(dtype, value):
    return arith.ConstantOp(dtype, ir.FloatAttr.get(dtype, value)).result


def _if_value(condition, dtype, on_true, on_false):
    branch = scf.IfOp(condition, [dtype], has_else=True)
    with ir.InsertionPoint(branch.then_block):
        scf.YieldOp([on_true()])
    with ir.InsertionPoint(branch.else_block):
        scf.YieldOp([on_false()])
    return branch.result


def _degree(value, hermite_h):
    """Truncate the promoted input without converting out-of-range floats."""
    dtype = value.type
    i64 = ir.IntegerType.get_signless(64)
    upper = _float(dtype, float(2**63))
    lower = _float(dtype, -float(2**63))
    fits = arith.AndIOp(
        arith.CmpFOp(arith.CmpFPredicate.OGE, value, lower).result,
        arith.CmpFOp(arith.CmpFPredicate.OLT, value, upper).result,
    ).result
    # fptosi has undefined results outside i64. The supported RV64 CPU
    # reference saturates out-of-range conversions and maps NaN to max.
    invalid = arith.SelectOp(
        arith.CmpFOp(arith.CmpFPredicate.OLT, value, lower).result,
        arith.ConstantOp(i64, -(2**63)).result,
        arith.ConstantOp(i64, 2**63 - 1).result,
    ).result
    if hermite_h:
        finite = arith.CmpFOp(
            arith.CmpFPredicate.OLT,
            math.AbsFOp(value).result,
            _float(dtype, float("inf")),
        ).result
        invalid = arith.SelectOp(
            finite, invalid, arith.ConstantOp(i64, -1).result
        ).result
    safe_value = arith.SelectOp(fits, value, _float(dtype, 0.0)).result
    converted = arith.FPToSIOp(i64, safe_value).result
    return arith.SelectOp(fits, converted, invalid).result


def _recurrence(n, first, step, hermite=False):
    dtype = first.type
    i64 = n.type
    zero = arith.ConstantOp(i64, 0).result
    one = arith.ConstantOp(i64, 1).result
    start = _float(dtype, 1.0)
    loop = scf.WhileOp([i64, dtype, dtype], [one, start, first])
    before = loop.before.blocks.append(i64, dtype, dtype)
    with ir.InsertionPoint(before):
        k, previous, current = before.arguments
        keep_going = arith.CmpIOp(arith.CmpIPredicate.slt, k, n).result
        if not hermite:
            keep_going = arith.AndIOp(
                keep_going,
                arith.CmpFOp(arith.CmpFPredicate.ORD, current, current).result,
            ).result
        scf.ConditionOp(keep_going, [k, previous, current])
    after = loop.after.blocks.append(i64, dtype, dtype)
    with ir.InsertionPoint(after):
        k, previous, current = after.arguments
        next_k = arith.AddIOp(k, one).result
        scf.YieldOp([next_k, current, step(k, next_k, previous, current)])
    return arith.SelectOp(
        arith.CmpIOp(arith.CmpIPredicate.eq, n, zero).result,
        start,
        loop.results[2],
    ).result


def _endpoint_values(kind, n, dtype):
    one_i = arith.ConstantOp(n.type, 1).result
    one = _float(dtype, 1.0)
    is_even = arith.CmpIOp(
        arith.CmpIPredicate.eq,
        arith.AndIOp(n, one_i).result,
        arith.ConstantOp(n.type, 0).result,
    ).result
    positive, negative = one, one
    if kind == "u":
        positive = arith.SIToFPOp(dtype, arith.AddIOp(n, one_i).result).result
        negative = positive
    elif kind in {"v", "w"}:
        double_plus_one = arith.SIToFPOp(
            dtype, arith.AddIOp(arith.AddIOp(n, n).result, one_i).result
        ).result
        if kind == "v":
            negative = double_plus_one
        else:
            positive = double_plus_one
    signed = arith.SelectOp(
        is_even, negative, arith.NegFOp(negative).result
    ).result
    return positive, signed


def _chebyshev_trig(kind, x, n, positive, negative, shifted):
    dtype = x.type
    angle = math.AcosOp(x).result
    if kind == "t":
        return math.CosOp(
            arith.MulFOp(arith.SIToFPOp(dtype, n).result, angle).result
        ).result
    one = _float(dtype, 1.0)
    if kind == "u":
        n_plus_one = arith.SIToFPOp(
            dtype, arith.AddIOp(n, arith.ConstantOp(n.type, 1).result).result
        ).result
        phase = arith.MulFOp(n_plus_one, angle).result
        divisor = math.SinOp(angle).result
        degenerate = arith.CmpFOp(
            arith.CmpFPredicate.OEQ, divisor, _float(dtype, 0.0)
        ).result
        return arith.SelectOp(
            degenerate,
            arith.DivFOp(
                arith.MulFOp(n_plus_one, math.CosOp(phase).result).result, x
            ).result,
            arith.DivFOp(math.SinOp(phase).result, divisor).result,
        ).result
    phase = arith.MulFOp(
        arith.AddFOp(
            arith.SIToFPOp(dtype, n).result, _float(dtype, 0.5)
        ).result,
        angle,
    ).result
    half_angle = arith.MulFOp(angle, _float(dtype, 0.5)).result
    sine, cosine = math.SinOp(half_angle).result, math.CosOp(half_angle).result
    if kind == "v":
        return arith.SelectOp(
            arith.CmpFOp(arith.CmpFPredicate.OEQ, sine, one).result,
            negative,
            arith.DivFOp(math.CosOp(phase).result, cosine).result,
        ).result
    boundary = negative
    if not shifted:
        boundary = arith.SelectOp(
            arith.CmpFOp(arith.CmpFPredicate.OGT, x, _float(dtype, 0.0)).result,
            positive,
            negative,
        ).result
    return arith.SelectOp(
        arith.CmpFOp(arith.CmpFPredicate.OEQ, cosine, one).result,
        boundary,
        arith.DivFOp(math.SinOp(phase).result, sine).result,
    ).result


def _chebyshev(kind, x, n, shifted):
    dtype = x.type
    one = _float(dtype, 1.0)
    endpoint = _float(dtype, 0.0 if shifted else -1.0)
    z = arith.SubFOp(arith.AddFOp(x, x).result, one).result if shifted else x
    twice_z = arith.AddFOp(z, z).result
    first = {
        "t": z,
        "u": twice_z,
        "v": arith.SubFOp(twice_z, one).result,
        "w": arith.AddFOp(twice_z, one).result,
    }[kind]
    positive, negative = _endpoint_values(kind, n, dtype)
    at_positive = arith.CmpFOp(arith.CmpFPredicate.OEQ, x, one).result
    at_negative = arith.CmpFOp(arith.CmpFPredicate.OEQ, x, endpoint).result
    is_endpoint = arith.OrIOp(at_positive, at_negative).result
    limit = (
        {"t": 6, "u": 6, "v": 6, "w": 4}[kind]
        if shifted
        else (6 if kind == "t" else 8)
    )

    def interior():
        use_trig = arith.AndIOp(
            arith.CmpIOp(
                arith.CmpIPredicate.sgt,
                n,
                arith.ConstantOp(n.type, limit).result,
            ).result,
            arith.CmpFOp(
                arith.CmpFPredicate.OLT, math.AbsFOp(z).result, one
            ).result,
        ).result

        def step(_k, _next_k, previous, current):
            return math.FmaOp(
                twice_z, current, arith.NegFOp(previous).result
            ).result

        return _if_value(
            use_trig,
            dtype,
            lambda: _chebyshev_trig(kind, z, n, positive, negative, shifted),
            lambda: _recurrence(n, first, step),
        )

    return _if_value(
        is_endpoint,
        dtype,
        lambda: arith.SelectOp(at_positive, positive, negative).result,
        interior,
    )


def _other_polynomial(kind, x, n):
    dtype = x.type
    one = _float(dtype, 1.0)
    hermite = kind in {"h", "he"}
    if kind == "h":
        first = arith.AddFOp(x, x).result
    elif kind == "l":
        first = arith.SubFOp(one, x).result
    else:
        first = x

    def step(k, next_k, previous, current):
        k_float = arith.SIToFPOp(dtype, k).result
        if kind == "h":
            k_float = arith.SIToFPOp(dtype, arith.AddIOp(k, k).result).result
        if hermite:
            coefficient = first
        elif kind == "l":
            coefficient = arith.AddFOp(
                arith.SIToFPOp(dtype, arith.AddIOp(k, k).result).result, first
            ).result
        else:
            coefficient = arith.MulFOp(
                arith.SIToFPOp(dtype, arith.AddIOp(k, next_k).result).result, x
            ).result
        # Preserve the CPU recurrence's single rounding of coefficient*q - k*p.
        residual = arith.NegFOp(arith.MulFOp(k_float, previous).result).result
        numerator = math.FmaOp(coefficient, current, residual).result
        if hermite:
            return numerator
        return arith.DivFOp(
            numerator, arith.SIToFPOp(dtype, next_k).result
        ).result

    if hermite:
        limit = 128 if isinstance(dtype, ir.F32Type) else 512
        special_case = arith.CmpIOp(
            arith.CmpIPredicate.sgt, n, arith.ConstantOp(n.type, limit).result
        ).result
        special_value = _float(dtype, float("nan"))
    elif kind == "p":
        special_case = arith.CmpFOp(
            arith.CmpFPredicate.OEQ, math.AbsFOp(x).result, one
        ).result
        positive, negative = _endpoint_values("t", n, dtype)
        special_value = arith.SelectOp(
            arith.CmpFOp(arith.CmpFPredicate.OEQ, x, one).result,
            positive,
            negative,
        ).result
    else:
        special_case = arith.CmpFOp(
            arith.CmpFPredicate.OEQ, x, _float(dtype, 0.0)
        ).result
        special_value = one
    return _if_value(
        special_case,
        dtype,
        lambda: special_value,
        lambda: _recurrence(n, first, step, hermite),
    )


def _evaluate(kind, shifted, x, raw_n):
    n = _degree(raw_n, hermite_h=kind == "h")
    dtype = x.type
    negative = arith.CmpIOp(
        arith.CmpIPredicate.slt, n, arith.ConstantOp(n.type, 0).result
    ).result

    def nonnegative():
        if kind in {"t", "u", "v", "w"}:
            return _chebyshev(kind, x, n, shifted)
        return _other_polynomial(kind, x, n)

    return _if_value(negative, dtype, lambda: _float(dtype, 0.0), nonnegative)


def lower_polynomial(node, symbol_table, kind, *, shifted=False):
    dtype = mlir_element_type_get(node.tensor_meta["dtype"])
    if not isinstance(dtype, (ir.F32Type, ir.F64Type)):
        raise NotImplementedError(
            "ATen CPU special polynomials require f32 or f64"
        )

    def input_tensor(arg):
        if isinstance(arg, (bool, int, float)):
            ty = ir.RankedTensorType.get([], dtype)
            return tensor.FromElementsOp(ty, [_float(dtype, float(arg))]).result
        return symbol_table[(str(arg), 0)]

    shape = list(node.tensor_meta["shape"])
    inputs = [input_tensor(arg) for arg in node.args[:2]]
    types = [ir.RankedTensorType(value.type) for value in inputs]
    if any(dim < 0 for dim in shape) or any(
        dim < 0 for ty in types for dim in ty.shape
    ):
        raise NotImplementedError("special polynomials require static shapes")

    output = tensor.EmptyOp(shape, dtype).result
    if 0 in shape:
        return output

    rank = len(shape)
    maps = []
    for ty in types:
        offset = rank - len(ty.shape)
        exprs = [
            ir.AffineConstantExpr.get(0)
            if size == 1
            else ir.AffineDimExpr.get(offset + index)
            for index, size in enumerate(ty.shape)
        ]
        maps.append(ir.AffineMap.get(rank, 0, exprs))
    maps.append(ir.AffineMap.get_identity(rank))
    generic = linalg.GenericOp(
        [output.type],
        inputs,
        [output],
        ir.ArrayAttr.get([ir.AffineMapAttr.get(mapping) for mapping in maps]),
        ir.ArrayAttr.get(
            [ir.Attribute.parse("#linalg.iterator_type<parallel>")] * rank
        ),
    )
    block = ir.Block.create_at_start(
        generic.region, [ty.element_type for ty in types] + [dtype]
    )
    with ir.InsertionPoint(block):
        x, n = (
            _cast_copy_scalar(value, dtype) for value in block.arguments[:2]
        )
        linalg.YieldOp([_evaluate(kind, shifted, x, n)])
    return generic.result
