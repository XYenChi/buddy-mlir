# ===- _interpolation_backward.py ----------------------------------------------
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
# Static CPU linear/bilinear/bicubic/trilinear upsample backward lowerings.
#
# ===---------------------------------------------------------------------------

import math

import buddy_mlir.ir as ir
import numpy as np
from buddy_mlir.dialects import arith, tensor
from buddy_mlir.dialects import math as math_dialect

from ._antialias_upsample import _constant, _fused_multiply_add
from ._pool_conv_backward import _argument, _index, _loops, _zero_tensor


def interpolation_axis_weights(size, output, align, scale, dtype, cubic=False):
    cast = np.float32 if dtype == "f32" else np.float64
    if min(size, output) <= 0:
        raise ValueError("interpolation spatial sizes must be positive")
    ratio = (
        (cast(cast(size - 1) / cast(output - 1)) if output > 1 else cast(0))
        if align
        else (
            cast(1.0 / scale)
            if scale is not None and scale > 0
            else cast(cast(size) / cast(output))
        )
    )
    if not np.isfinite(ratio):
        raise NotImplementedError(
            "interpolation scale must have finite reciprocal"
        )
    indices, weights = [], []

    def fma(a, b, c):
        return cast(_fused_multiply_add(a, b, c))

    def cubic1(x):
        return fma(cast(fma(1.25, x, -2.25) * x), x, 1)

    def cubic2(x):
        return fma(fma(fma(-0.75, x, 3.75), x, -6), x, 3)

    for position in range(output):
        if not cubic and size == output:
            indices.append([position, position])
            weights.append([cast(1), cast(0)])
            continue
        real = (
            cast(ratio * cast(position))
            if align
            else fma(ratio, cast(cast(position) + cast(0.5)), cast(-0.5))
        )
        if not cubic:
            real = max(real, cast(0))
        if not np.isfinite(real):
            raise NotImplementedError("interpolation coordinate must be finite")
        first = min(math.floor(float(np.float32(real))), size - 1)
        fraction = cast(min(max(cast(real - cast(first)), cast(0)), cast(1)))
        if cubic:
            opposite = cast(1.0 - float(fraction))
            indices.append(
                [min(max(first - 1 + i, 0), size - 1) for i in range(4)]
            )
            weights.append(
                [
                    cubic2(cast(float(fraction) + 1.0)),
                    cubic1(fraction),
                    cubic1(opposite),
                    cubic2(cast(float(opposite) + 1.0)),
                ]
            )
        else:
            indices.append([first, first + (first < size - 1)])
            weights.append([cast(cast(1) - fraction), fraction])
    return np.asarray(indices, dtype=np.int64), np.asarray(weights, dtype=cast)


def upsample_interpolation_backward(node, symbol_table):
    gradient = symbol_table.get((str(node.args[0]), 0))
    kind = ir.RankedTensorType(gradient.type)
    dtype = kind.element_type
    grad_shape = list(kind.shape)
    shape = list(_argument(node, 2, "input_size"))
    output = list(_argument(node, 1, "output_size"))
    rank = len(shape) - 2
    name = getattr(node, "_torch_op", "")
    cubic = "bicubic" in name
    if str(dtype) not in ("f16", "bf16", "f32", "f64"):
        raise NotImplementedError(
            "interpolation backward requires a CPU floating dtype"
        )
    if (
        rank not in (1, 2, 3)
        or (cubic and rank != 2)
        or len(grad_shape) != len(shape)
        or any(s < 0 for s in [*shape, *grad_shape])
        or min(shape[1:]) <= 0
    ):
        raise NotImplementedError(
            "interpolation backward requires static NCW/NCHW/NCDHW"
        )
    if (
        len(output) != rank
        or min(output) <= 0
        or grad_shape != [*shape[:2], *output]
    ):
        raise ValueError("grad_output disagrees with input_size/output_size")
    if list(node.tensor_meta["shape"]) != shape:
        raise ValueError(
            "interpolation output metadata disagrees with input_size"
        )
    if 0 in shape:
        return _zero_tensor(shape, dtype)
    align = bool(_argument(node, 3, "align_corners", False))
    scale_names = (
        ("scales",)
        if rank == 1
        else (
            ("scales_h", "scales_w")
            if rank == 2
            else ("scales_d", "scales_h", "scales_w")
        )
    )
    zero, one = _index(0), _index(1)
    reduced_precision = str(dtype) in ("f16", "bf16")
    accumulation_type = ir.F32Type.get() if reduced_precision else dtype
    initial = _zero_tensor(shape, accumulation_type)
    if cubic and shape[2:] == output:
        initial = _zero_tensor(shape, dtype)

        def copy(indices, states):
            value = tensor.ExtractOp(gradient, list(indices)).result
            return [tensor.InsertOp(value, states[0], list(indices)).result]

        return _loops([(zero, _index(s), one) for s in shape], [initial], copy)[
            0
        ]
    i64 = ir.IntegerType.get_signless(64)
    index_type = ir.IndexType.get()
    tables = []
    for axis, (size, out, keyword) in enumerate(
        zip(shape[2:], output, scale_names)
    ):
        positions, weights = interpolation_axis_weights(
            size,
            out,
            align,
            _argument(node, 4 + axis, keyword),
            str(accumulation_type),
            cubic,
        )
        tables.append(
            (_constant(positions, i64), _constant(weights, accumulation_type))
        )
    taps = 4 if cubic else 2

    def distribute(indices, states):
        value = tensor.ExtractOp(gradient, list(indices)).result
        if reduced_precision:
            value = arith.ExtFOp(accumulation_type, value).result

        def accumulate(footprint, tensors):
            selected = list(reversed(footprint)) if cubic else list(footprint)
            position = list(indices[:2])
            coefficients = []
            for axis, (table, tap) in enumerate(zip(tables, selected)):
                coordinate = indices[axis + 2]
                source = arith.IndexCastOp(
                    index_type,
                    tensor.ExtractOp(table[0], [coordinate, tap]).result,
                ).result
                position.append(source)
                coefficients.append(
                    tensor.ExtractOp(table[1], [coordinate, tap]).result
                )
            if cubic:
                first = arith.MulFOp(value, coefficients[0]).result
                second = coefficients[1]
            else:
                first = coefficients[0]
                for factor in coefficients[1:]:
                    first = arith.MulFOp(first, factor).result
                second = value
            previous = tensor.ExtractOp(tensors[0], position).result
            total = math_dialect.FmaOp(first, second, previous).result
            return [tensor.InsertOp(total, tensors[0], position).result]

        return _loops([(zero, _index(taps), one)] * rank, states, accumulate)

    result = _loops(
        [(zero, _index(s), one) for s in grad_shape], [initial], distribute
    )[0]

    if not reduced_precision:
        return result
    destination = _zero_tensor(shape, dtype)

    def convert(indices, tensors):
        value = tensor.ExtractOp(result, list(indices)).result
        value = arith.TruncFOp(dtype, value).result
        return [tensor.InsertOp(value, tensors[0], list(indices)).result]

    return _loops(
        [(zero, _index(size), one) for size in shape], [destination], convert
    )[0]
