# ===- special_zeta.py --------------------------------------------------------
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
# Cephes Math Library coefficients used by ATen follow this notice.
# Copyright (c) 2018, Steven Moshier
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
# * Redistributions of source code must retain the above copyright
#   notice, this list of conditions and the following disclaimer.
# * Redistributions in binary form must reproduce the above copyright
#   notice, this list of conditions and the following disclaimer in the
#   documentation and/or other materials provided with the distribution.
# * Neither the name of the copyright holder nor the
#   names of its contributors may be used to endorse or promote products
#   derived from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL Steven Moshier BE LIABLE FOR ANY
# DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
# (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
# LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
# ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
# SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# ===---------------------------------------------------------------------------
#
# Lower the real CPU Hurwitz zeta with a native summation and correction.
#
# ===---------------------------------------------------------------------------

import math

import buddy_mlir.ir as ir
from buddy_mlir.dialects import arith, linalg, scf, tensor
from buddy_mlir.dialects import math as mlir_math

from .linalg import _cast_copy_scalar
from .utils import mlir_element_type_get

# Reciprocals of the first twelve Euler-Maclaurin coefficients.
_TAIL_DIVISORS = (
    12.0,
    -720.0,
    30240.0,
    -1209600.0,
    47900160.0,
    -1.8924375803183791606e9,
    7.47242496e10,
    -2.950130727918164224e12,
    1.1646782814350067249e14,
    -4.5979787224074726105e15,
    1.8152105401943546773e17,
    -7.1661652561756670113e18,
)


def _sum_terms(s, q, one, zero, epsilon):
    dtype = s.type
    i64 = ir.IntegerType.get_signless(64)
    flag_type = ir.IntegerType.get_signless(1)
    false = arith.ConstantOp(flag_type, 0).result
    start = arith.ConstantOp(i64, 0).result
    nine = arith.ConstantOp(i64, 9).result
    next_index = arith.ConstantOp(i64, 1).result
    neg_s = arith.NegFOp(s).result
    first = mlir_math.PowFOp(q, neg_s).result
    types = [i64, dtype, dtype, dtype, flag_type]
    summed = scf.WhileOp(types, [start, q, first, zero, false])
    test = summed.before.blocks.append(*types)
    with ir.InsertionPoint(test):
        count, point, _, _, converged = test.arguments
        first_nine = arith.CmpIOp(arith.CmpIPredicate.slt, count, nine).result
        below_tail = arith.CmpFOp(
            arith.CmpFPredicate.OLE, point, arith.ConstantOp(dtype, 9.0).result
        ).result
        need_term = arith.OrIOp(first_nine, below_tail).result
        pending = arith.XOrIOp(
            converged, arith.ConstantOp(flag_type, 1).result
        ).result
        scf.ConditionOp(
            arith.AndIOp(need_term, pending).result, list(test.arguments)
        )
    step = summed.after.blocks.append(*types)
    with ir.InsertionPoint(step):
        count, point, total, _, _ = step.arguments
        count = arith.AddIOp(count, next_index).result
        point = arith.AddFOp(point, one).result
        term = mlir_math.PowFOp(point, neg_s).result
        total = arith.AddFOp(total, term).result
        bound = arith.MulFOp(epsilon, total).result
        small = arith.CmpFOp(
            arith.CmpFPredicate.OLT, mlir_math.AbsFOp(term).result, bound
        ).result
        scf.YieldOp([count, point, total, term, small])
    return list(summed.results)[1:]


def _tail(s, point, total, term, one, epsilon):
    dtype = s.type

    def fp(value):
        return arith.ConstantOp(dtype, value).result

    leading = arith.DivFOp(
        arith.MulFOp(term, point).result, arith.SubFOp(s, one).result
    ).result
    total = arith.AddFOp(total, leading).result
    total = arith.SubFOp(total, arith.MulFOp(fp(0.5), term).result).result
    rising = one
    converged = arith.ConstantOp(ir.IntegerType.get_signless(1), 0).result
    for i, divisor in enumerate(_TAIL_DIVISORS):
        rising = arith.MulFOp(
            rising, arith.AddFOp(s, fp(2.0 * i)).result
        ).result
        term = arith.DivFOp(term, point).result
        correction = arith.DivFOp(
            arith.MulFOp(rising, term).result, fp(divisor)
        ).result
        corrected = arith.AddFOp(total, correction).result
        ratio = mlir_math.AbsFOp(
            arith.DivFOp(correction, corrected).result
        ).result
        small = arith.CmpFOp(arith.CmpFPredicate.OLT, ratio, epsilon).result
        total = arith.SelectOp(converged, total, corrected).result
        converged = arith.OrIOp(converged, small).result
        rising = arith.MulFOp(
            rising, arith.AddFOp(s, fp(2.0 * i + 1)).result
        ).result
        term = arith.DivFOp(term, point).result
    return total


def _zeta(s, q):
    dtype = s.type
    one = arith.ConstantOp(dtype, 1.0).result
    zero = arith.ConstantOp(dtype, 0.0).result
    cmp = arith.CmpFPredicate
    x_is_one = arith.CmpFOp(cmp.OEQ, s, one).result
    x_below_one = arith.CmpFOp(cmp.OLT, s, one).result
    q_nonpositive = arith.CmpFOp(cmp.OLE, q, zero).result
    q_integral = arith.CmpFOp(cmp.OEQ, q, mlir_math.FloorOp(q).result).result
    x_fractional = arith.CmpFOp(cmp.UNE, s, mlir_math.FloorOp(s).result).result
    q_pole = arith.AndIOp(q_nonpositive, q_integral).result
    nonreal = arith.AndIOp(q_nonpositive, x_fractional).result
    pole = arith.OrIOp(x_is_one, q_pole).result
    invalid = arith.OrIOp(x_below_one, nonreal).result
    checked = scf.IfOp(
        arith.OrIOp(pole, invalid).result, [dtype], has_else=True
    )
    with ir.InsertionPoint(checked.then_block):
        nan = arith.ConstantOp(dtype, math.nan).result
        inf = arith.ConstantOp(dtype, math.inf).result
        # x < 1 is checked before the q pole in the native CPU definition.
        use_inf = arith.OrIOp(
            x_is_one,
            arith.AndIOp(q_pole, arith.CmpFOp(cmp.UGE, s, one).result).result,
        ).result
        scf.YieldOp([arith.SelectOp(use_inf, inf, nan).result])
    with ir.InsertionPoint(checked.else_block):
        epsilon = arith.ConstantOp(dtype, 2.0**-53).result
        point, total, term, converged = _sum_terms(s, q, one, zero, epsilon)
        correction = scf.IfOp(converged, [dtype], has_else=True)
        with ir.InsertionPoint(correction.then_block):
            scf.YieldOp([total])
        with ir.InsertionPoint(correction.else_block):
            scf.YieldOp([_tail(s, point, total, term, one, epsilon)])
        scf.YieldOp([correction.result])
    return checked.result


def lower_zeta(node, symbol_table):
    dtype = mlir_element_type_get(node.tensor_meta["dtype"])
    if not isinstance(dtype, (ir.F32Type, ir.F64Type)):
        raise NotImplementedError(
            "ATen CPU special_zeta needs float32 or float64"
        )

    def operand(arg):
        if isinstance(arg, (bool, int, float)):
            ty = ir.RankedTensorType.get([], dtype)
            value = arith.ConstantOp(dtype, float(arg)).result
            return tensor.FromElementsOp(ty, [value]).result
        return symbol_table[(str(arg), 0)]

    shape = list(node.tensor_meta["shape"])
    inputs = [operand(arg) for arg in node.args[:2]]
    types = [ir.RankedTensorType(value.type) for value in inputs]
    if any(
        size < 0
        for dims in [shape, *(ty.shape for ty in types)]
        for size in dims
    ):
        raise NotImplementedError("special_zeta requires static ranked tensors")

    output = tensor.EmptyOp(shape, dtype).result
    if 0 in shape:
        return output

    rank = len(shape)
    maps = []
    for ty in types:
        offset = rank - len(ty.shape)
        axis = [
            ir.AffineConstantExpr.get(0)
            if size == 1
            else ir.AffineDimExpr.get(offset + i)
            for i, size in enumerate(ty.shape)
        ]
        maps.append(ir.AffineMapAttr.get(ir.AffineMap.get(rank, 0, axis)))
    maps.append(ir.AffineMapAttr.get(ir.AffineMap.get_identity(rank)))
    loop = linalg.GenericOp(
        [output.type],
        inputs,
        [output],
        ir.ArrayAttr.get(maps),
        ir.ArrayAttr.get(
            [ir.Attribute.parse("#linalg.iterator_type<parallel>")] * rank
        ),
    )
    block = ir.Block.create_at_start(
        loop.region, [ty.element_type for ty in types] + [dtype]
    )
    with ir.InsertionPoint(block):
        # TensorIterator promotes to dtype before the CPU kernel widens its
        # accumulator to float64.
        work = ir.F64Type.get()
        left, right = (
            _cast_copy_scalar(_cast_copy_scalar(value, dtype), work)
            for value in block.arguments[:2]
        )
        linalg.YieldOp([_cast_copy_scalar(_zeta(left, right), dtype)])
    return loop.result
