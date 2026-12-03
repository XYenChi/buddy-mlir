"""Exact static-shape pooling/convolution gradient accumulation helpers."""

import math

import buddy_mlir.ir as ir
from buddy_mlir.dialects import arith, scf, tensor


def _argument(node, index, name, default=None):
    if len(node.args) > index:
        return node.args[index]
    return getattr(node, "kwargs", {}).get(name, default)


def _pair(value, name, default=None):
    if value is None:
        if default is None:
            raise ValueError(f"{name} is required")
        return default
    if isinstance(value, int):
        return value, value
    values = tuple(value)
    if not values and default is not None:
        return default
    if len(values) == 1:
        return int(values[0]), int(values[0])
    if len(values) != 2:
        raise ValueError(f"{name} must contain one or two static integers")
    return int(values[0]), int(values[1])


def _tensor_value(node, index, name, symbol_table):
    value = _argument(node, index, name)
    result = symbol_table.get((str(value), 0))
    if result is None:
        raise ValueError(f"missing tensor {name}")
    return result


def _index(value):
    kind = ir.IndexType.get()
    return arith.ConstantOp(kind, ir.IntegerAttr.get(kind, value)).result


def _min(lhs, rhs):
    return arith.SelectOp(
        arith.CmpIOp(arith.CmpIPredicate.slt, lhs, rhs).result, lhs, rhs
    ).result


def _max(lhs, rhs):
    return arith.SelectOp(
        arith.CmpIOp(arith.CmpIPredicate.sgt, lhs, rhs).result, lhs, rhs
    ).result


def _zero_tensor(shape, element_type):
    if 0 in shape:
        return tensor.EmptyOp(shape, element_type).result
    result_type = ir.RankedTensorType.get(shape, element_type)
    value = ir.DenseElementsAttr.get_splat(
        result_type, ir.FloatAttr.get(element_type, 0.0)
    )
    return arith.ConstantOp(result_type, value).result


def _loops(bounds, states, body, indices=()):
    if not bounds:
        return body(indices, states)
    lower, upper, step = bounds[0]
    loop = scf.ForOp(lower, upper, step, iter_args=states)
    with ir.InsertionPoint(loop.body):
        result = _loops(
            bounds[1:],
            list(loop.inner_iter_args),
            body,
            (*indices, loop.induction_variable),
        )
        scf.YieldOp(result)
    return list(loop.results)


def adaptive_avg_pool_backward(node, symbol_table, spatial_dims):
    """Distribute each gradient over the corresponding adaptive window."""
    grad = _tensor_value(node, 0, "grad_output", symbol_table)
    source = _tensor_value(node, 1, "self", symbol_table)
    source_type = ir.RankedTensorType(source.type)
    grad_type = ir.RankedTensorType(grad.type)
    shape, grad_shape = list(source_type.shape), list(grad_type.shape)
    element = source_type.element_type
    if str(element) not in ("f32", "f64") or element != grad_type.element_type:
        raise NotImplementedError(
            "adaptive average pooling backward requires matching float32/float64 tensors"
        )
    if (
        len(shape) not in (spatial_dims + 1, spatial_dims + 2)
        or len(shape) != len(grad_shape)
        or shape[:-spatial_dims] != grad_shape[:-spatial_dims]
        or any(size < 0 for size in (*shape, *grad_shape))
        or any(size == 0 for size in (*shape[1:], *grad_shape[1:]))
    ):
        raise ValueError(
            "invalid static shape for adaptive average pooling backward"
        )

    initial = _zero_tensor(shape, element)
    if 0 in shape:
        return initial
    zero, one = _index(0), _index(1)
    index_i64 = ir.IntegerType.get_signless(64)
    spatial_sizes = [
        (_index(in_size), _index(out_size), _index(out_size - 1))
        for in_size, out_size in zip(
            shape[-spatial_dims:], grad_shape[-spatial_dims:]
        )
    ]

    def distribute(coords, state):
        fixed, pooled = coords[:-spatial_dims], coords[-spatial_dims:]
        value = tensor.ExtractOp(grad, coords).result
        window = []
        for point, (in_size, out_size, round_up) in zip(pooled, spatial_sizes):
            left = arith.MulIOp(point, in_size).result
            start = arith.DivUIOp(left, out_size).result
            right = arith.AddIOp(left, in_size).result
            end = arith.DivUIOp(
                arith.AddIOp(right, round_up).result, out_size
            ).result
            count = arith.SubIOp(end, start).result
            count = arith.IndexCastOp(index_i64, count).result
            divisor = arith.SIToFPOp(element, count).result
            value = arith.DivFOp(value, divisor).result
            window.append((start, end, one))

        def add(position, inner_state):
            target = (*fixed, *position)
            previous = tensor.ExtractOp(inner_state[0], target).result
            total = arith.AddFOp(previous, value).result
            return [tensor.InsertOp(total, inner_state[0], target).result]

        return _loops(window, state, add)

    bounds = [(zero, _index(size), one) for size in grad_shape]
    return _loops(bounds, [initial], distribute)[0]


def _pool_output_size(size, kernel, stride, padding, ceil_mode):
    result = (
        size + 2 * padding - kernel + (stride - 1 if ceil_mode else 0)
    ) // stride + 1
    if ceil_mode and (result - 1) * stride >= size + padding:
        result -= 1
    return result


def avg_pool2d_backward(node, symbol_table):
    """Sum every overlapping output-window contribution in NCHW/CHW order.

    With ceil mode the divisor clips to the padded input extent first;
    count_include_pad=False clips once more to the real input. A supplied
    divisor overrides both counts. Unsupported dtypes fail explicitly.
    """
    grad = _tensor_value(node, 0, "grad_output", symbol_table)
    source = _tensor_value(node, 1, "self", symbol_table)
    source_type = ir.RankedTensorType(source.type)
    grad_type = ir.RankedTensorType(grad.type)
    shape, grad_shape = list(source_type.shape), list(grad_type.shape)
    element_type = source_type.element_type
    if (
        str(element_type) not in ("f32", "f64")
        or grad_type.element_type != element_type
    ):
        raise NotImplementedError(
            "avg_pool2d_backward requires matching float32/float64 tensors"
        )
    if (
        len(shape) not in (3, 4)
        or len(grad_shape) != len(shape)
        or any(v < 0 for v in [*shape, *grad_shape])
    ):
        raise NotImplementedError(
            "avg_pool2d_backward requires static CHW/NCHW shapes"
        )
    height, width = shape[-2:]
    channels = shape[-3]
    batch = shape[0] if len(shape) == 4 else 1
    kernel = _pair(_argument(node, 2, "kernel_size"), "kernel_size")
    stride = _pair(_argument(node, 3, "stride", ()), "stride", kernel)
    padding = _pair(_argument(node, 4, "padding", (0, 0)), "padding")
    ceil_mode = bool(_argument(node, 5, "ceil_mode", False))
    include_pad = bool(_argument(node, 6, "count_include_pad", True))
    override = _argument(node, 7, "divisor_override")
    if any(v <= 0 for v in (*kernel, *stride, height, width, channels)) or any(
        p < 0 or p > k // 2 for p, k in zip(padding, kernel)
    ):
        raise ValueError("invalid avg_pool2d_backward geometry")
    if override is not None and (
        not isinstance(override, int) or override == 0
    ):
        raise ValueError("divisor_override must be a nonzero static integer")
    expected_spatial = [
        _pool_output_size(side, k, s, p, ceil_mode)
        for side, k, s, p in zip((height, width), kernel, stride, padding)
    ]
    if (
        grad_shape[:-2] != shape[:-2]
        or grad_shape[-2:] != expected_spatial
        or any(v <= 0 for v in expected_spatial)
    ):
        raise ValueError("grad_output does not match avg_pool2d output shape")
    zero, one = _index(0), _index(1)
    kh, kw = (_index(v) for v in kernel)
    sh, sw = (_index(v) for v in stride)
    ph, pw = (_index(v) for v in padding)
    ih_bound, iw_bound = _index(height), _index(width)
    padded_h, padded_w = _index(height + padding[0]), _index(width + padding[1])
    out_h, out_w = expected_spatial
    initial = _zero_tensor(shape, element_type)

    def distribute(indices, states):
        n, channel, oh, ow = indices
        hstart = arith.SubIOp(arith.MulIOp(oh, sh).result, ph).result
        wstart = arith.SubIOp(arith.MulIOp(ow, sw).result, pw).result
        hend = _min(arith.AddIOp(hstart, kh).result, padded_h)
        wend = _min(arith.AddIOp(wstart, kw).result, padded_w)
        hlo, wlo = _max(hstart, zero), _max(wstart, zero)
        hhi, whi = _min(hend, ih_bound), _min(wend, iw_bound)
        grad_indices = (
            [n, channel, oh, ow] if len(shape) == 4 else [channel, oh, ow]
        )
        value = tensor.ExtractOp(grad, grad_indices).result
        if override is None:
            dh = (
                arith.SubIOp(hend, hstart).result
                if include_pad
                else arith.SubIOp(hhi, hlo).result
            )
            dw = (
                arith.SubIOp(wend, wstart).result
                if include_pad
                else arith.SubIOp(whi, wlo).result
            )
            count = arith.MulIOp(dh, dw).result
            count_i64 = arith.IndexCastOp(
                ir.IntegerType.get_signless(64), count
            ).result
            divisor = arith.SIToFPOp(element_type, count_i64).result
        else:
            divisor = arith.ConstantOp(
                element_type, ir.FloatAttr.get(element_type, float(override))
            ).result
        delta = arith.DivFOp(value, divisor).result

        def accumulate(spatial, tensors):
            ih, iw = spatial
            position = (
                [n, channel, ih, iw] if len(shape) == 4 else [channel, ih, iw]
            )
            previous = tensor.ExtractOp(tensors[0], position).result
            updated = arith.AddFOp(previous, delta).result
            return [tensor.InsertOp(updated, tensors[0], position).result]

        return _loops([(hlo, hhi, one), (wlo, whi, one)], states, accumulate)

    bounds = [(zero, _index(v), one) for v in (batch, channels, out_h, out_w)]
    return _loops(bounds, [initial], distribute)[0]


_INDEXED_POOL_GEOMETRY = {
    "adaptive_max_pool2d_backward": (2, 2),
    "adaptive_max_pool3d_backward": (3, 2),
    "fractional_max_pool2d_backward": (2, 4),
    "fractional_max_pool3d_backward": (3, 4),
    "max_pool2d_with_indices_backward": (2, 7),
    "max_pool3d_with_indices_backward": (3, 7),
}


def indexed_max_pool_backward(node, symbol_table):
    """Scatter each pooled gradient to the winner, adding repeated indices."""
    name, _, _ = node._torch_op.rpartition(".")
    rank, index_arg = _INDEXED_POOL_GEOMETRY[name]
    gradient = _tensor_value(node, 0, "grad_output", symbol_table)
    source = _tensor_value(node, 1, "self", symbol_table)
    indices = _tensor_value(node, index_arg, "indices", symbol_table)
    source_type = ir.RankedTensorType(source.type)
    grad_type = ir.RankedTensorType(gradient.type)
    indices_type = ir.RankedTensorType(indices.type)
    shape = list(source_type.shape)
    grad_shape = list(grad_type.shape)
    dtype = source_type.element_type
    if (
        len(shape) not in (rank + 1, rank + 2)
        or len(grad_shape) != len(shape)
        or list(indices_type.shape) != grad_shape
        or any(size < 0 for size in (*shape, *grad_shape))
        or shape[:-rank] != grad_shape[:-rank]
        or min(shape[-rank:]) <= 0
        or list(node.tensor_meta["shape"]) != shape
    ):
        raise ValueError("invalid static indexed pooling gradient geometry")
    i64 = ir.IntegerType.get_signless(64)
    if (
        grad_type.element_type != dtype
        or indices_type.element_type != i64
        or str(dtype) not in ("f16", "bf16", "f32", "f64")
    ):
        raise NotImplementedError(
            "indexed pooling gradients require matching CPU float types and i64 indices"
        )

    spatial = shape[-rank:]
    extents = [_index(size) for size in spatial]
    capacity = arith.ConstantOp(i64, math.prod(spatial)).result
    zero, one = _index(0), _index(1)
    result_type = ir.RankedTensorType.get(shape, dtype)
    initial = _zero_tensor(shape, dtype)
    reduced = str(dtype) in ("f16", "bf16")

    def scatter(coordinates, states):
        (result,) = states
        flat = tensor.ExtractOp(indices, list(coordinates)).result
        # The max-pooling kernels use -1 for a window with no winner.
        # The unsigned bound also keeps malformed indices out of the buffer.
        valid = arith.CmpIOp(arith.CmpIPredicate.ult, flat, capacity).result
        branch = scf.IfOp(valid, [result_type], has_else=True)
        with ir.InsertionPoint(branch.then_block):
            address = arith.IndexCastOp(ir.IndexType.get(), flat).result
            reversed_positions = []
            for extent in reversed(extents[1:]):
                reversed_positions.append(arith.RemUIOp(address, extent).result)
                address = arith.DivUIOp(address, extent).result
            position = [
                *coordinates[:-rank],
                address,
                *reversed(reversed_positions),
            ]
            previous = tensor.ExtractOp(result, position).result
            contribution = tensor.ExtractOp(gradient, list(coordinates)).result
            if reduced:
                f32 = ir.F32Type.get()
                left = arith.ExtFOp(f32, previous).result
                right = arith.ExtFOp(f32, contribution).result
                total = arith.TruncFOp(
                    dtype, arith.AddFOp(left, right).result
                ).result
            else:
                total = arith.AddFOp(previous, contribution).result
            updated = tensor.InsertOp(total, result, position).result
            scf.YieldOp([updated])
        with ir.InsertionPoint(branch.else_block):
            scf.YieldOp([result])
        return list(branch.results)

    bounds = [(zero, _index(size), one) for size in grad_shape]
    return _loops(bounds, [initial], scatter)[0]
