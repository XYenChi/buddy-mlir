# ===- special_bessel.py ------------------------------------------------------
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
# Lower the real Bessel and Airy functions with range-specific approximations.
#
# ===---------------------------------------------------------------------------

import math

import buddy_mlir.ir as ir
from buddy_mlir.dialects import arith, tensor, tosa
from buddy_mlir.dialects import math as mlir_math

from .linalg import _cast_copy_tensor
from .utils import mlir_element_type_get

# Cephes rational approximation coefficients, as used by ATen's CPU Math.h.
_AIRY_AN = (
    3.46538101525629032477e-01,
    1.20075952739645805542e01,
    7.62796053615234516538e01,
    1.68089224934630576269e02,
    1.59756391350164413639e02,
    7.05360906840444183113e01,
    1.40264691163389668864e01,
    9.99999999999999995305e-01,
)
_AIRY_AD = (
    5.67594532638770212846e-01,
    1.47562562584847203173e01,
    8.45138970141474626562e01,
    1.77318088145400459522e02,
    1.64234692871529701831e02,
    7.14778400825575695274e01,
    1.40959135607834029598e01,
    1.00000000000000000470e00,
)
_AIRY_AFN = (
    -1.31696323418331795333e-01,
    -6.26456544431912369773e-01,
    -6.93158036036933542233e-01,
    -2.79779981545119124951e-01,
    -4.91900132609500318020e-02,
    -4.06265923594885404393e-03,
    -1.59276496239262096340e-04,
    -2.77649108155232920844e-06,
    -1.67787698489114633780e-08,
)
_AIRY_AFD = (
    1.33560420706553243746e01,
    3.26825032795224613948e01,
    2.67367040941499554804e01,
    9.18707402907259625840e00,
    1.47529146771666414581e00,
    1.15687173795188044134e-01,
    4.40291641615211203805e-03,
    7.54720348287414296618e-05,
    4.51850092970580378464e-07,
)
_AIRY_AGN = (
    1.97339932091685679179e-02,
    3.91103029615688277255e-01,
    1.06579897599595591108e00,
    9.39169229816650230044e-01,
    3.51465656105547619242e-01,
    6.33888919628925490927e-02,
    5.85804113048388458567e-03,
    2.82851600836737019778e-04,
    6.98793669997260967291e-06,
    8.11789239554389293311e-08,
    3.41551784765923618484e-10,
)
_AIRY_AGD = (
    9.30892908077441974853e00,
    1.98352928718312140417e01,
    1.55646628932864612953e01,
    5.47686069422975497931e00,
    9.54293611618961883998e-01,
    8.64580826352392193095e-02,
    4.12656523824222607191e-03,
    1.01259085116509135510e-04,
    1.17166733214413521882e-06,
    4.91834570062930015649e-09,
)
_J0_PP = (
    7.96936729297347051624e-04,
    8.28352392107440799803e-02,
    1.23953371646414299388e00,
    5.44725003058768775090e00,
    8.74716500199817011941e00,
    5.30324038235394892183e00,
    9.99999999999999997821e-01,
)
_J0_PQ = (
    9.24408810558863637013e-04,
    8.56288474354474431428e-02,
    1.25352743901058953537e00,
    5.47097740330417105182e00,
    8.76190883237069594232e00,
    5.30605288235394617618e00,
    1.00000000000000000218e00,
)
_J0_QP = (
    -1.13663838898469149931e-02,
    -1.28252718670509318512e00,
    -1.95539544257735972385e01,
    -9.32060152123768231369e01,
    -1.77681167980488050595e02,
    -1.47077505154951170175e02,
    -5.14105326766599330220e01,
    -6.05014350600728481186e00,
)
_J0_QQ = (
    6.43178256118178023184e01,
    8.56430025976980587198e02,
    3.88240183605401609683e03,
    7.24046774195652478189e03,
    5.93072701187316984827e03,
    2.06209331660327847417e03,
    2.42005740240291393179e02,
)
_J0_RP = (
    -4.79443220978201773821e09,
    1.95617491946556577543e12,
    -2.49248344360967716204e14,
    9.70862251047306323952e15,
)
_J0_RQ = (
    4.99563147152651017219e02,
    1.73785401676374683123e05,
    4.84409658339962045305e07,
    1.11855537045356834862e10,
    2.11277520115489217587e12,
    3.10518229857422583814e14,
    3.18121955943204943306e16,
    1.71086294081043136091e18,
)
_J1_PP = (
    7.62125616208173112003e-04,
    7.31397056940917570436e-02,
    1.12719608129684925192e00,
    5.11207951146807644818e00,
    8.42404590141772420927e00,
    5.21451598682361504063e00,
    1.00000000000000000254e00,
)
_J1_PQ = (
    5.71323128072548699714e-04,
    6.88455908754495404082e-02,
    1.10514232634061696926e00,
    5.07386386128601488557e00,
    8.39985554327604159757e00,
    5.20982848682361821619e00,
    9.99999999999999997461e-01,
)
_J1_QP = (
    5.10862594750176621635e-02,
    4.98213872951233449420e00,
    7.58238284132545283818e01,
    3.66779609360150777800e02,
    7.10856304998926107277e02,
    5.97489612400613639965e02,
    2.11688757100572135698e02,
    2.52070205858023719784e01,
)
_J1_QQ = (
    7.42373277035675149943e01,
    1.05644886038262816351e03,
    4.98641058337653607651e03,
    9.56231892404756170795e03,
    7.99704160447350683650e03,
    2.82619278517639096600e03,
    3.36093607810698293419e02,
)
_J1_RP = (
    -8.99971225705559398224e08,
    4.52228297998194034323e11,
    -7.27494245221818276015e13,
    3.68295732863852883286e15,
)
_J1_RQ = (
    6.20836478118054335476e02,
    2.56987256757748830383e05,
    8.35146791431949253037e07,
    2.21511595479792499675e10,
    4.74914122079991414898e12,
    7.84369607876235854894e14,
    8.95222336184627338078e16,
    5.32278620332680085395e18,
)
_Y0_YP = (
    1.55924367855235737965e04,
    -1.46639295903971606143e07,
    5.43526477051876500413e09,
    -9.82136065717911466409e11,
    8.75906394395366999549e13,
    -3.46628303384729719441e15,
    4.42733268572569800351e16,
    -1.84950800436986690637e16,
)
_Y0_YQ = (
    1.04128353664259848412e03,
    6.26107330137134956842e05,
    2.68919633393814121987e08,
    8.64002487103935000337e10,
    2.02979612750105546709e13,
    3.17157752842975028269e15,
    2.50596256172653059228e17,
)
_Y1_YP = (
    1.26320474790178026440e09,
    -6.47355876379160291031e11,
    1.14509511541823727583e14,
    -8.12770255501325109621e15,
    2.02439475713594898196e17,
    -7.78877196265950026825e17,
)
_Y1_YQ = (
    5.94301592346128195359e02,
    2.35564092943068577943e05,
    7.34811944459721705660e07,
    1.87601316108706159478e10,
    3.88231277496238566008e12,
    6.20557727146953693363e14,
    6.87141087355300489866e16,
    3.97270608116560655612e18,
)


def _elementwise_input(node, symbol_table):
    value = symbol_table[(str(node.args[0]), 0)]
    input_type = ir.RankedTensorType(value.type)
    if isinstance(node.tensor_meta, dict) and "dtype" in node.tensor_meta:
        output_dtype = mlir_element_type_get(node.tensor_meta["dtype"])
        output_shape = list(node.tensor_meta.get("shape", input_type.shape))
    else:
        output_dtype = input_type.element_type
        output_shape = list(input_type.shape)
    if not isinstance(
        output_dtype, (ir.F16Type, ir.BF16Type, ir.F32Type, ir.F64Type)
    ):
        raise NotImplementedError(
            "Bessel and Airy functions require floating output"
        )
    output_type = ir.RankedTensorType.get(output_shape, output_dtype)
    if 0 in output_shape and all(dim >= 0 for dim in output_shape):
        return None, output_type
    work_dtype = (
        output_dtype
        if isinstance(output_dtype, (ir.F32Type, ir.F64Type))
        else ir.F32Type.get()
    )
    if input_type.element_type != work_dtype:
        if isinstance(input_type.element_type, (ir.F16Type, ir.BF16Type)):
            work_type = ir.RankedTensorType.get(input_type.shape, work_dtype)
            value = tosa.CastOp(work_type, value).result
        else:
            value = _cast_copy_tensor(value, work_dtype)
    return value, output_type


def _constant(value, number):
    ty = ir.RankedTensorType(value.type)
    attribute = ir.FloatAttr.get(ty.element_type, number)
    return tosa.ConstOp(ir.DenseElementsAttr.get_splat(ty, attribute)).result


def _polynomial(x, coefficients):
    result = _constant(x, coefficients[0])
    for coefficient in coefficients[1:]:
        product = arith.MulFOp(result, x).result
        result = arith.AddFOp(product, _constant(x, coefficient)).result
    return result


def _rational(x, numerator, denominator):
    return arith.DivFOp(
        _polynomial(x, numerator), _polynomial(x, denominator)
    ).result


def _bessel_first_small(x, square, order):
    if order == 0:
        near_zero = arith.SubFOp(
            _constant(x, 1.0), arith.MulFOp(square, _constant(x, 0.25)).result
        ).result
        root1 = arith.SubFOp(square, _constant(x, 5.7831859629467845)).result
        root2 = arith.SubFOp(square, _constant(x, 30.471262343662086)).result
        roots = arith.MulFOp(root1, root2).result
        numerator = arith.MulFOp(roots, _polynomial(square, _J0_RP)).result
        result = arith.DivFOp(numerator, _polynomial(square, _J0_RQ)).result
        tiny = arith.CmpFOp(
            arith.CmpFPredicate.OLT, x, _constant(x, 1.0e-5)
        ).result
        return arith.SelectOp(tiny, near_zero, result).result
    root1 = arith.SubFOp(square, _constant(x, 14.681970642123893)).result
    root2 = arith.SubFOp(square, _constant(x, 49.218456321694604)).result
    ratio = _rational(square, _J1_RP, _J1_RQ)
    scaled = arith.MulFOp(arith.MulFOp(ratio, x).result, root1).result
    return arith.MulFOp(scaled, root2).result


def _bessel_second_small(x, square, order):
    first = _bessel_first_small(x, square, order)
    logarithm = mlir_math.LogOp(x).result
    factor = _constant(x, 2.0 / math.pi)
    if order == 0:
        ratio = _rational(square, _Y0_YP, _Y0_YQ)
        logarithm = arith.MulFOp(factor, logarithm).result
        return arith.AddFOp(ratio, arith.MulFOp(logarithm, first).result).result
    ratio = arith.MulFOp(x, _rational(square, _Y1_YP, _Y1_YQ)).result
    reciprocal = arith.DivFOp(_constant(x, 1.0), x).result
    correction = arith.SubFOp(
        arith.MulFOp(first, logarithm).result, reciprocal
    ).result
    return arith.AddFOp(ratio, arith.MulFOp(factor, correction).result).result


def _bessel_large(x, square, order, second):
    five_over_x = arith.DivFOp(_constant(x, 5.0), x).result
    if order == 0:
        argument = arith.DivFOp(_constant(x, 25.0), square).result
        p = _rational(argument, _J0_PP, _J0_PQ)
        q = _rational(argument, _J0_QP, _J0_QQ)
    else:
        argument = arith.MulFOp(five_over_x, five_over_x).result
        p = _rational(argument, _J1_PP, _J1_PQ)
        q = _rational(argument, _J1_QP, _J1_QQ)
    angle = arith.SubFOp(x, _constant(x, (2 * order + 1) * math.pi / 4)).result
    sine = mlir_math.SinOp(angle).result
    cosine = mlir_math.CosOp(angle).result
    q = arith.MulFOp(five_over_x, q).result
    if second:
        oscillation = arith.AddFOp(
            arith.MulFOp(p, sine).result, arith.MulFOp(q, cosine).result
        ).result
    else:
        oscillation = arith.SubFOp(
            arith.MulFOp(p, cosine).result, arith.MulFOp(q, sine).result
        ).result
    scale = arith.MulFOp(
        oscillation, _constant(x, math.sqrt(2.0 / math.pi))
    ).result
    return arith.DivFOp(scale, mlir_math.SqrtOp(x).result).result


def bessel(node, symbol_table, *, order, second=False):
    value, output_type = _elementwise_input(node, symbol_table)
    if value is None:
        return tensor.EmptyOp(
            list(output_type.shape), output_type.element_type
        ).result
    zero = _constant(value, 0.0)
    negative = arith.CmpFOp(arith.CmpFPredicate.OLT, value, zero).result
    x = (
        value
        if second
        else arith.SelectOp(negative, arith.NegFOp(value).result, value).result
    )
    square = arith.MulFOp(x, x).result
    small = (
        _bessel_second_small(x, square, order)
        if second
        else _bessel_first_small(x, square, order)
    )
    large = _bessel_large(x, square, order, second)
    in_small = arith.CmpFOp(
        arith.CmpFPredicate.OLE, x, _constant(x, 5.0)
    ).result
    result = arith.SelectOp(in_small, small, large).result
    if second:
        at_zero = arith.CmpFOp(arith.CmpFPredicate.OEQ, value, zero).result
        result = arith.SelectOp(at_zero, _constant(x, -math.inf), result).result
        result = arith.SelectOp(negative, _constant(x, math.nan), result).result
    elif order == 1:
        result = arith.SelectOp(
            negative, arith.NegFOp(result).result, result
        ).result
    return (
        result
        if result.type == output_type
        else tosa.CastOp(output_type, result).result
    )


def _airy_center(x):
    # Solutions of y''=xy with coefficients at zero. On |x| <= 2.09,
    # the omitted terms after degree 37 are below double roundoff.
    cubic = arith.MulFOp(arith.MulFOp(x, x).result, x).result
    first = [1.0]
    second = [1.0]
    for k in range(1, 13):
        first.append(first[-1] / ((3 * k) * (3 * k - 1)))
        second.append(second[-1] / ((3 * k + 1) * (3 * k)))
    f = _polynomial(cubic, first[::-1])
    g = arith.MulFOp(x, _polynomial(cubic, second[::-1])).result
    return arith.SubFOp(
        arith.MulFOp(_constant(x, 0.355028053887817239260), f).result,
        arith.MulFOp(_constant(x, 0.258819403792806798405), g).result,
    ).result


def _airy_tail(x, *, oscillatory):
    sqrt = mlir_math.SqrtOp(x).result
    twice = arith.MulFOp(_constant(x, 2.0), x).result
    zeta = arith.DivFOp(
        arith.MulFOp(twice, sqrt).result, _constant(x, 3.0)
    ).result
    reciprocal = arith.DivFOp(_constant(x, 1.0), zeta).result
    fourth_root = mlir_math.SqrtOp(sqrt).result
    inv_sqrt_pi = _constant(x, 1.0 / math.sqrt(math.pi))
    if oscillatory:
        square = arith.MulFOp(reciprocal, reciprocal).result
        f = _rational(square, _AIRY_AFN, _AIRY_AFD)
        g = _rational(square, _AIRY_AGN, _AIRY_AGD)
        f = arith.AddFOp(
            _constant(x, 1.0), arith.MulFOp(square, f).result
        ).result
        g = arith.MulFOp(reciprocal, g).result
        angle = arith.AddFOp(zeta, _constant(x, math.pi / 4)).result
        oscillation = arith.SubFOp(
            arith.MulFOp(mlir_math.SinOp(angle).result, f).result,
            arith.MulFOp(mlir_math.CosOp(angle).result, g).result,
        ).result
        return arith.MulFOp(
            arith.DivFOp(inv_sqrt_pi, fourth_root).result, oscillation
        ).result
    ratio = _rational(reciprocal, _AIRY_AN, _AIRY_AD)
    numerator = arith.MulFOp(inv_sqrt_pi, ratio).result
    denominator = arith.MulFOp(
        arith.MulFOp(_constant(x, 2.0), fourth_root).result,
        mlir_math.ExpOp(zeta).result,
    ).result
    return arith.DivFOp(numerator, denominator).result


def airy_ai(node, symbol_table):
    x, output_type = _elementwise_input(node, symbol_table)
    if x is None:
        return tensor.EmptyOp(
            list(output_type.shape), output_type.element_type
        ).result
    central = _airy_center(x)
    negative = _airy_tail(arith.NegFOp(x).result, oscillatory=True)
    positive = _airy_tail(x, oscillatory=False)
    positive_region = arith.CmpFOp(
        arith.CmpFPredicate.OGE, x, _constant(x, 2.09)
    ).result
    negative_region = arith.CmpFOp(
        arith.CmpFPredicate.OLT, x, _constant(x, -2.09)
    ).result
    result = arith.SelectOp(positive_region, positive, central).result
    result = arith.SelectOp(negative_region, negative, result).result
    underflow = arith.CmpFOp(
        arith.CmpFPredicate.OGT, x, _constant(x, 103.892)
    ).result
    result = arith.SelectOp(underflow, _constant(x, 0.0), result).result
    infinite = arith.CmpFOp(
        arith.CmpFPredicate.OEQ,
        mlir_math.AbsFOp(x).result,
        _constant(x, math.inf),
    ).result
    result = arith.SelectOp(infinite, _constant(x, math.nan), result).result
    return (
        result
        if result.type == output_type
        else tosa.CastOp(output_type, result).result
    )
