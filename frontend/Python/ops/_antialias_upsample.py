# ===- _antialias_upsample.py --------------------------------------------------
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
# Static, separable antialias 2D resampling (bilinear, bicubic, lanczos).
#
# ===---------------------------------------------------------------------------

import math
from fractions import Fraction

import buddy_mlir.ir as ir
import numpy as np
from buddy_mlir.dialects import arith, tensor

from ._pool_conv_backward import _argument, _index, _loops, _zero_tensor
from .utils import _integer_sign_cast


def _fused_multiply_add(first, second, third):
    if hasattr(math, "fma"):
        return math.fma(float(first), float(second), float(third))
    return float(
        Fraction(float(first)) * Fraction(float(second))
        + Fraction(float(third))
    )


def _filter(value, family, cast):
    value = cast(abs(value))
    if family == "bilinear":
        return cast(1.0 - float(value)) if value < 1 else cast(0)
    if family == "bicubic":

        def fma(first, second, third):
            return cast(_fused_multiply_add(first, second, third))

        if value < 1:
            coefficient = fma(1.5, value, -2.5)
            coefficient = cast(coefficient * value)
            return fma(coefficient, value, 1)
        if value < 2:
            coefficient = fma(-0.5, value, 2.5)
            coefficient = fma(coefficient, value, -4)
            return fma(coefficient, value, 2)
        return cast(0)
    if family != "lanczos":
        raise ValueError(f"unknown antialias filter: {family}")
    if value >= 3:
        return cast(0)
    if value == 0:
        return cast(1)
    angle = cast(value * cast(math.pi))
    first = cast(np.sin(angle) / angle)
    second_angle = (float(value) / 3.0) * math.pi
    second = math.sin(second_angle) / second_angle
    return cast(float(first) * second)


def axis_weights(
    input_size,
    output_size,
    family,
    align_corners,
    scale,
    dtype,
    *,
    backward=False,
):
    """Return compact weights, preserving the CPU kernel's scalar precision."""
    cast = np.float32 if dtype == "f32" else np.float64
    if min(input_size, output_size) <= 0:
        raise ValueError("antialias spatial sizes must be positive")
    if input_size == output_size and not backward:
        return (
            np.arange(input_size, dtype=np.int64),
            np.ones(input_size, dtype=np.int64),
            np.ones((input_size, 1), dtype=cast),
        )
    if align_corners:
        ratio = (
            cast(cast(input_size - 1) / cast(output_size - 1))
            if output_size > 1
            else cast(0)
        )
    elif scale is not None and scale > 0:
        ratio = cast(1.0 / scale)
    else:
        ratio = cast(cast(input_size) / cast(output_size))
    if not np.isfinite(ratio):
        raise NotImplementedError(
            "antialias scale must have a finite reciprocal"
        )
    radius = {"bilinear": 1, "bicubic": 2, "lanczos": 3}[family]
    support = cast(float(ratio) * radius if ratio >= 1 else radius)
    maximum = (
        math.ceil(float(np.float32(support) if backward else support)) * 2 + 1
    )
    starts = []
    sizes = []
    weights = np.zeros((output_size, maximum), dtype=cast)
    reciprocal = cast(1.0 / float(ratio)) if ratio >= 1 else cast(1)
    for output in range(output_size):
        center = cast(float(ratio) * (output + 0.5))
        start = max(int(float(cast(center - support)) + 0.5), 0)
        end = min(int(float(cast(center + support)) + 0.5), input_size)
        count = max(0, min(end - start, maximum))
        if count == 0 and not backward:
            raise NotImplementedError(
                "antialias scale produces an empty input footprint"
            )
        total = cast(0)
        for tap in range(count):
            distance = cast(
                (float(cast(cast(tap + start) - center)) + 0.5)
                * float(reciprocal)
            )
            weight = _filter(distance, family, cast)
            weights[output, tap] = weight
            total = cast(total + weight)
        if total != 0:
            for tap in range(count):
                weights[output, tap] = cast(weights[output, tap] / total)
        starts.append(start)
        sizes.append(count)
    return (
        np.asarray(starts, dtype=np.int64),
        np.asarray(sizes, dtype=np.int64),
        weights,
    )


def _constant(data, element_type):
    kind = ir.RankedTensorType.get(data.shape, element_type)
    attr = ir.DenseElementsAttr.get(memoryview(data), type=kind)
    return arith.ConstantOp(kind, attr).result


def _fixed_point_table(table):
    starts, sizes, weights = table
    maximum = float(np.abs(weights).max())
    precision = next(
        (
            bits
            for bits in range(22)
            if int(0.5 + maximum * (1 << (bits + 1))) >= (1 << 15)
        ),
        22,
    )
    fixed = np.where(
        weights >= 0,
        np.floor(0.5 + weights * (1 << precision)),
        -np.floor(0.5 - weights * (1 << precision)),
    ).astype(np.int32)
    return (starts, sizes, fixed), precision


def _resize_axis(
    source, shape, dimension, output_size, tables, dtype, precision=None
):
    starts, sizes, weights = tables
    i64 = ir.IntegerType.get_signless(64)
    start_table = _constant(starts, i64)
    size_table = _constant(sizes, i64)
    fixed = precision is not None
    coeff_type = ir.IntegerType.get_signless(32) if fixed else dtype
    weight_table = _constant(weights, coeff_type)
    shape = list(shape)
    shape[dimension] = output_size
    zero, one = _index(0), _index(1)
    index_type = ir.IndexType.get()
    initial = (
        tensor.EmptyOp(shape, dtype).result
        if fixed
        else _zero_tensor(shape, dtype)
    )

    def pixel(indices, states):
        output = indices[dimension]
        start = arith.IndexCastOp(
            index_type, tensor.ExtractOp(start_table, [output]).result
        ).result
        count = arith.IndexCastOp(
            index_type, tensor.ExtractOp(size_table, [output]).result
        ).result

        def product(tap):
            position = list(indices)
            position[dimension] = arith.AddIOp(start, tap).result
            value = tensor.ExtractOp(source, position).result
            coefficient = tensor.ExtractOp(weight_table, [output, tap]).result
            if fixed:
                extended = arith.ExtUIOp(
                    coeff_type,
                    _integer_sign_cast(value, ir.IntegerType.get_signless(8)),
                ).result
                return arith.MulIOp(extended, coefficient).result
            return arith.MulFOp(value, coefficient).result

        first = product(zero)
        add_op = arith.AddIOp if fixed else arith.AddFOp

        def reduce_taps(taps, scalar):
            return [add_op(scalar[0], product(taps[0])).result]

        value = _loops([(one, count, one)], [first], reduce_taps)[0]
        if fixed:
            rounding = arith.ConstantOp(coeff_type, 1 << (precision - 1)).result
            shift = arith.ConstantOp(coeff_type, precision).result
            zero_i32 = arith.ConstantOp(coeff_type, 0).result
            max_i32 = arith.ConstantOp(coeff_type, 255).result
            rounded = arith.ShRSIOp(
                arith.AddIOp(value, rounding).result, shift
            ).result
            clamped = arith.MinSIOp(
                arith.MaxSIOp(rounded, zero_i32).result, max_i32
            ).result
            value = _integer_sign_cast(
                arith.TruncIOp(ir.IntegerType.get_signless(8), clamped).result,
                dtype,
            )
        return [tensor.InsertOp(value, states[0], list(indices)).result]

    result = _loops(
        [(zero, _index(size), one) for size in shape], [initial], pixel
    )[0]
    return result, shape


def upsample_antialias2d(node, symbol_table):
    source = symbol_table.get((str(node.args[0]), 0))
    source_type = ir.RankedTensorType(source.type)
    shape = list(source_type.shape)
    dtype = source_type.element_type
    if (
        len(shape) != 4
        or any(size < 0 for size in shape)
        or min(shape[1:]) <= 0
    ):
        raise NotImplementedError(
            "antialias upsampling requires a static nonempty NCHW tensor"
        )
    if str(dtype) not in ("f32", "f64", "ui8"):
        raise NotImplementedError(
            "antialias upsampling requires float32/float64/uint8"
        )
    name = getattr(node, "_torch_op", "")
    family = next(
        (kind for kind in ("bilinear", "bicubic", "lanczos") if kind in name),
        None,
    )
    if family is None:
        raise NotImplementedError("missing antialias interpolation family")
    output_shape = list(node.tensor_meta["shape"])
    if (
        len(output_shape) != 4
        or output_shape[:2] != shape[:2]
        or min(output_shape[2:]) <= 0
    ):
        raise ValueError("invalid antialias output shape")
    if 0 in output_shape:
        return tensor.EmptyOp(output_shape, dtype).result
    align_corners = bool(_argument(node, 2, "align_corners", False))
    scales = [_argument(node, 3, "scales_h"), _argument(node, 4, "scales_w")]
    if name.endswith(".vec"):
        scales = _argument(node, 3, "scale_factors") or [None, None]
    result = source
    table_dtype = "f64" if str(dtype) == "ui8" else str(dtype)
    for dimension in (3, 2):
        if shape[dimension] == output_shape[dimension]:
            continue
        table = axis_weights(
            shape[dimension],
            output_shape[dimension],
            family,
            align_corners,
            scales[dimension - 2],
            table_dtype,
        )
        precision = None
        if str(dtype) == "ui8":
            table, precision = _fixed_point_table(table)
        result, shape = _resize_axis(
            result,
            shape,
            dimension,
            output_shape[dimension],
            table,
            dtype,
            precision=precision,
        )
    if result is source:
        zero, one = _index(0), _index(1)
        initial = (
            tensor.EmptyOp(shape, dtype).result
            if isinstance(dtype, ir.IntegerType)
            else _zero_tensor(shape, dtype)
        )

        def copy(indices, states):
            value = tensor.ExtractOp(source, list(indices)).result
            return [tensor.InsertOp(value, states[0], list(indices)).result]

        result = _loops(
            [(zero, _index(size), one) for size in shape], [initial], copy
        )[0]
    return result
