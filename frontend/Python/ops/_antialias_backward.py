# ===- _antialias_backward.py --------------------------------------------------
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
# CPU-compatible ordered antialias 2D gradient scatter.
#
# ===---------------------------------------------------------------------------

import buddy_mlir.ir as ir
from buddy_mlir.dialects import arith, tensor

from ._antialias_upsample import _constant, axis_weights
from ._pool_conv_backward import _argument, _index, _loops, _zero_tensor


def upsample_antialias2d_backward(node, symbol_table):
    gradient = symbol_table.get((str(node.args[0]), 0))
    kind = ir.RankedTensorType(gradient.type)
    grad_shape = list(kind.shape)
    dtype = kind.element_type
    shape = list(_argument(node, 2, "input_size"))
    output_size = list(_argument(node, 1, "output_size"))
    if str(dtype) not in ("f32", "f64"):
        raise NotImplementedError("AA backward requires float32/float64")
    if (
        len(shape) != 4
        or len(grad_shape) != 4
        or any(size < 0 for size in [*shape, *grad_shape])
        or min(shape[1:]) <= 0
    ):
        raise NotImplementedError(
            "AA backward requires static nonempty NCHW spatial dimensions"
        )
    if (
        len(output_size) != 2
        or min(output_size) <= 0
        or grad_shape != [*shape[:2], *output_size]
    ):
        raise ValueError("grad_output does not match input_size/output_size")
    if list(node.tensor_meta["shape"]) != shape:
        raise ValueError(
            "AA backward output metadata disagrees with input_size"
        )
    if 0 in shape:
        return _zero_tensor(shape, dtype)
    name = getattr(node, "_torch_op", "")
    family = next(
        (
            value
            for value in ("bilinear", "bicubic", "lanczos")
            if value in name
        ),
        None,
    )
    if family is None:
        raise NotImplementedError("missing AA backward family")
    align = bool(_argument(node, 3, "align_corners", False))
    scales = [_argument(node, 4, "scales_h"), _argument(node, 5, "scales_w")]
    zero, one = _index(0), _index(1)
    i64 = ir.IntegerType.get_signless(64)
    index_type = ir.IndexType.get()
    tables = []
    for dimension in range(2):
        start, size, weights = axis_weights(
            shape[dimension + 2],
            output_size[dimension],
            family,
            align,
            scales[dimension],
            str(dtype),
            backward=True,
        )
        tables.append(
            (
                _constant(start, i64),
                _constant(size, i64),
                _constant(weights, dtype),
            )
        )
    initial = _zero_tensor(shape, dtype)

    def distribute(indices, states):
        n, channel, oh, ow = indices
        value = tensor.ExtractOp(gradient, [n, channel, oh, ow]).result
        ranges = []
        for output, (starts, sizes, _) in zip((oh, ow), tables):
            start = arith.IndexCastOp(
                index_type, tensor.ExtractOp(starts, [output]).result
            ).result
            size = arith.IndexCastOp(
                index_type, tensor.ExtractOp(sizes, [output]).result
            ).result
            ranges.append((start, size))

        def accumulate(taps, tensors):
            y, x = taps
            ih = arith.AddIOp(ranges[0][0], y).result
            iw = arith.AddIOp(ranges[1][0], x).result
            wy = tensor.ExtractOp(tables[0][2], [oh, y]).result
            wx = tensor.ExtractOp(tables[1][2], [ow, x]).result
            coefficient = arith.MulFOp(wx, wy).result
            delta = arith.MulFOp(coefficient, value).result
            position = [n, channel, ih, iw]
            previous = tensor.ExtractOp(tensors[0], position).result
            total = arith.AddFOp(previous, delta).result
            return [tensor.InsertOp(total, tensors[0], position).result]

        return _loops(
            [(zero, ranges[0][1], one), (zero, ranges[1][1], one)],
            states,
            accumulate,
        )

    extents = [*shape[:2], *output_size]
    return _loops(
        [(zero, _index(size), one) for size in extents], [initial], distribute
    )[0]
