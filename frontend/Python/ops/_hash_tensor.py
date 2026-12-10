# ===- _hash_tensor.py --------------------------------------------------------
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
# ATen XOR_SUM hashing of widened tensor elements.
#
# ===---------------------------------------------------------------------------

import buddy_mlir.ir as ir
from buddy_mlir.dialects import arith, tensor

from ._pool_conv_backward import _tensor_value
from .utils import _argument, _index, _integer_sign_cast, _loops


def _hash_word(value, integer):
    dtype = value.type
    if str(dtype) in ("f16", "bf16", "f32", "f64"):
        double = ir.F64Type.get()
        if dtype != double:
            value = arith.ExtFOp(double, value).result
        return arith.BitcastOp(integer, value).result
    if dtype == integer:
        return value
    if str(dtype) == "ui64":
        return _integer_sign_cast(value, integer)
    if str(dtype) in ("ui8", "ui16", "ui32"):
        signless = ir.IntegerType.get_signless(ir.IntegerType(dtype).width)
        value = _integer_sign_cast(value, signless)
        return arith.ExtUIOp(integer, value).result
    if str(dtype) == "i1":
        return arith.ExtUIOp(integer, value).result
    if str(dtype) in ("i8", "i16", "i32"):
        return arith.ExtSIOp(integer, value).result
    raise NotImplementedError(f"CPU hash_tensor does not support {dtype}")


def hash_tensor(node, symbol_table):
    value = _tensor_value(node, 0, "self", symbol_table)
    shape = tuple(ir.RankedTensorType(value.type).shape)
    if any(n < 0 for n in shape):
        raise NotImplementedError("hash_tensor requires static shapes")
    if _argument(node, 3, "mode", 0) != 0:
        raise ValueError("Unknown hash_tensor mode")
    keepdim = _argument(node, 2, "keepdim", False)
    dims = _argument(node, 1, "dim", [])
    if isinstance(dims, int):
        dims = [dims]
    rank = len(shape)
    reduced = set()
    for axis in dims or range(rank):
        if not isinstance(axis, int) or not -max(rank, 1) <= axis < max(
            rank, 1
        ):
            raise IndexError("hash_tensor dimension is out of range")
        if rank:
            reduced.add(axis % rank)
    reduction_axes = sorted(reduced)
    output_shape = tuple(node.tensor_meta["shape"])
    integer = ir.IntegerType.get_signless(64)
    dtype = ir.IntegerType.get_unsigned(64)
    output = tensor.EmptyOp(output_shape, dtype).result
    if 0 in output_shape:
        return output
    zero, one = _index(0), _index(1)
    zero_hash = arith.ConstantOp(integer, 0).result

    def element(positions, states):
        fixed_positions = (
            tuple(
                position
                for axis, position in enumerate(positions)
                if axis not in reduced
            )
            if keepdim
            else tuple(positions)
        )

        def xor(indices, accumulators):
            reduction, fixed = iter(indices), iter(fixed_positions)
            coordinates = [
                next(reduction) if axis in reduced else next(fixed)
                for axis in range(rank)
            ]
            word = _hash_word(
                tensor.ExtractOp(value, coordinates).result, integer
            )
            return [arith.XOrIOp(accumulators[0], word).result]

        ranges = [(zero, _index(shape[axis]), one) for axis in reduction_axes]
        hash_value = _loops(ranges, [zero_hash], xor)[0]
        bits = _integer_sign_cast(hash_value, dtype)
        return [tensor.InsertOp(bits, states[0], list(positions)).result]

    return _loops(
        [(zero, _index(size), one) for size in output_shape], [output], element
    )[0]
