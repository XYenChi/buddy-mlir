# ===- _nearest_backward.py ----------------------------------------------------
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
# CPU-compatible nearest and nearest-exact 1D/2D/3D upsample backward lowerings.
#
# ===---------------------------------------------------------------------------

import math

import buddy_mlir.ir as ir
import numpy as np
from buddy_mlir.dialects import arith, tensor

from ._antialias_upsample import _constant
from ._pool_conv_backward import _argument, _index, _loops, _zero_tensor


def nearest_backward_indices(input_size, output_size, scale, exact):
    """Preserve the CPU's float index precision and legacy size shortcuts."""
    if min(input_size, output_size) <= 0:
        raise ValueError("nearest spatial sizes must be positive")
    if not exact and input_size == output_size:
        return np.arange(output_size, dtype=np.int64)
    if not exact and output_size == 2 * input_size:
        return np.arange(output_size, dtype=np.int64) // 2
    ratio = (
        np.float32(1.0 / scale)
        if scale is not None and scale > 0
        else np.float32(np.float32(input_size) / np.float32(output_size))
    )
    if not np.isfinite(ratio):
        raise NotImplementedError(
            "nearest scale must have finite float reciprocal"
        )
    indices = []
    for output in range(output_size):
        position = (
            np.float32((output + 0.5) * float(ratio))
            if exact
            else np.float32(np.float32(output) * ratio)
        )
        indices.append(min(math.floor(float(position)), input_size - 1))
    return np.asarray(indices, dtype=np.int64)


def upsample_nearest_backward(node, symbol_table):
    gradient = symbol_table.get((str(node.args[0]), 0))
    kind = ir.RankedTensorType(gradient.type)
    dtype = kind.element_type
    grad_shape = list(kind.shape)
    shape = list(_argument(node, 2, "input_size"))
    output_size = list(_argument(node, 1, "output_size"))
    rank = len(shape) - 2
    if str(dtype) not in ("f16", "bf16", "f32", "f64"):
        raise NotImplementedError(
            "nearest backward requires a CPU floating dtype"
        )
    if (
        rank not in (1, 2, 3)
        or len(grad_shape) != len(shape)
        or any(size < 0 for size in [*shape, *grad_shape])
        or min(shape[1:]) <= 0
    ):
        raise NotImplementedError(
            "nearest backward requires static NCW/NCHW/NCDHW"
        )
    if (
        len(output_size) != rank
        or min(output_size) <= 0
        or grad_shape != [*shape[:2], *output_size]
    ):
        raise ValueError("grad_output does not match input_size/output_size")
    if list(node.tensor_meta["shape"]) != shape:
        raise ValueError(
            "nearest backward output metadata disagrees with input_size"
        )
    if 0 in shape:
        return _zero_tensor(shape, dtype)
    name = getattr(node, "_torch_op", "")
    exact = "nearest_exact" in name
    scale_names = (
        ("scales",)
        if rank == 1
        else (
            ("scales_h", "scales_w")
            if rank == 2
            else ("scales_d", "scales_h", "scales_w")
        )
    )
    i64 = ir.IntegerType.get_signless(64)
    index_type = ir.IndexType.get()
    tables = [
        _constant(
            nearest_backward_indices(
                size, output, _argument(node, 3 + i, keyword), exact
            ),
            i64,
        )
        for i, (size, output, keyword) in enumerate(
            zip(shape[2:], output_size, scale_names)
        )
    ]
    reduced_precision = str(dtype) in ("f16", "bf16")
    accumulation_type = ir.F32Type.get() if reduced_precision else dtype
    initial = _zero_tensor(shape, accumulation_type)
    zero, one = _index(0), _index(1)

    def accumulate(indices, tensors):
        position = list(indices[:2])
        for table, output in zip(tables, indices[2:]):
            position.append(
                arith.IndexCastOp(
                    index_type, tensor.ExtractOp(table, [output]).result
                ).result
            )
        value = tensor.ExtractOp(gradient, list(indices)).result
        if reduced_precision:
            value = arith.ExtFOp(accumulation_type, value).result
        previous = tensor.ExtractOp(tensors[0], position).result
        total = arith.AddFOp(previous, value).result
        return [tensor.InsertOp(total, tensors[0], position).result]

    result = _loops(
        [(zero, _index(size), one) for size in grad_shape],
        [initial],
        accumulate,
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
