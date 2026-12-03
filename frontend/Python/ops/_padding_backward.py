"""Accumulate the CPU reflection and replication gradients in index order."""

import buddy_mlir.ir as ir
from buddy_mlir.dialects import arith, linalg, tensor
from buddy_mlir.dialects import complex as complex_dialect

from ._pool_conv_backward import (
    _argument,
    _index,
    _loops,
    _max,
    _min,
    _tensor_value,
    _zero_tensor,
)


def _zero_gradient(shape, dtype):
    if not isinstance(dtype, ir.ComplexType):
        return _zero_tensor(shape, dtype)
    real_type = dtype.element_type
    zero = arith.ConstantOp(real_type, ir.FloatAttr.get(real_type, 0.0)).result
    element = complex_dialect.CreateOp(dtype, zero, zero).result
    result = tensor.EmptyOp(shape, dtype).result
    return linalg.fill(element, outs=[result])


def _input_index(output, low_padding, last, reflect):
    point = arith.SubIOp(output, low_padding).result
    zero = _index(0)
    if not reflect:
        return _min(_max(point, zero), last)
    twice_last = arith.AddIOp(last, last).result
    folded_right = _min(point, arith.SubIOp(twice_last, point).result)
    return _max(folded_right, arith.SubIOp(zero, point).result)


def padding_backward(node, symbol_table):
    grad = _tensor_value(node, 0, "grad_output", symbol_table)
    source = _tensor_value(node, 1, "self", symbol_table)
    padding = tuple(_argument(node, 2, "padding"))
    dtype = ir.RankedTensorType(grad.type).element_type
    source_type = ir.RankedTensorType(source.type)
    shape = list(source_type.shape)
    grad_shape = list(ir.RankedTensorType(grad.type).shape)
    rank = len(padding) // 2
    name = node._torch_op
    reflect = name.startswith("reflection_")
    if (
        rank not in (1, 2, 3)
        or len(padding) != 2 * rank
        or f"pad{rank}d_backward." not in name
        or any(type(value) is not int for value in padding)
        or len(shape) not in (rank + 1, rank + 2)
        or len(shape) != len(grad_shape)
        or any(size < 0 for size in (*shape, *grad_shape))
    ):
        raise NotImplementedError(
            "padding backward requires static CPU geometry"
        )
    if dtype != source_type.element_type or (
        not isinstance(dtype, ir.ComplexType)
        and str(dtype) not in ("f16", "bf16", "f32", "f64")
    ):
        raise NotImplementedError(
            "padding backward requires matching floating or complex tensors"
        )
    leading = len(shape) - rank
    spatial = shape[leading:]
    pads = list(reversed(list(zip(padding[::2], padding[1::2]))))
    extents = [size + low + high for size, (low, high) in zip(spatial, pads)]
    if (
        min(spatial) <= 0
        or min(extents) < 0
        or grad_shape != [*shape[:leading], *extents]
        or list(node.tensor_meta["shape"]) != shape
    ):
        raise ValueError("padding backward gradient and input shapes disagree")
    if reflect and any(
        max(low, high) >= size for size, (low, high) in zip(spatial, pads)
    ):
        raise ValueError(
            "reflection padding must be smaller than the input extent"
        )
    lows = [_index(low) for low, _ in pads]
    last = [_index(size - 1) for size in spatial]
    zero, one = _index(0), _index(1)
    initial = _zero_gradient(shape, dtype)
    lower_precision = str(dtype) in ("f16", "bf16")
    is_complex = isinstance(dtype, ir.ComplexType)

    def accumulate(indices, states):
        result = states[0]
        position = [
            *indices[:leading],
            *(
                _input_index(out, low, end, reflect)
                for out, low, end in zip(indices[leading:], lows, last)
            ),
        ]
        previous = tensor.ExtractOp(result, position).result
        value = tensor.ExtractOp(grad, list(indices)).result
        if lower_precision:
            # Unlike nearest backward, the CPU pad kernel stores after every
            # addition. Reproduce its half/bfloat16 rounding on every visit.
            f32 = ir.F32Type.get()
            left = arith.ExtFOp(f32, previous).result
            right = arith.ExtFOp(f32, value).result
            total = arith.TruncFOp(
                dtype, arith.AddFOp(left, right).result
            ).result
        elif is_complex:
            total = complex_dialect.AddOp(previous, value).result
        else:
            total = arith.AddFOp(previous, value).result
        return [tensor.InsertOp(total, result, position).result]

    bounds = [(zero, _index(length), one) for length in grad_shape]
    return _loops(bounds, [initial], accumulate)[0]
