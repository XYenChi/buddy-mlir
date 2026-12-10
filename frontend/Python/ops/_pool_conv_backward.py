# ===- _pool_conv_backward.py --------------------------------------------------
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
# Exact static-shape 2D/3D pooling forward and backward MLIR lowerings.
#
# ===---------------------------------------------------------------------------

import math

import buddy_mlir.ir as ir
from buddy_mlir.dialects import arith, scf, tensor
from buddy_mlir.dialects import math as math_dialect


def _argument(node, index, name, default=None):
    if len(node.args) > index:
        return node.args[index]
    return getattr(node, "kwargs", {}).get(name, default)


def _ntuple(value, rank, name, default=None):
    if value is None:
        if default is None:
            raise ValueError(f"{name} is required")
        return tuple(default)
    if isinstance(value, int):
        return (int(value),) * rank
    values = tuple(value)
    if not values and default is not None:
        return tuple(default)
    if len(values) == 1:
        return (int(values[0]),) * rank
    if len(values) != rank:
        raise ValueError(
            f"{name} must contain one or {rank} static integers, got {values!r}"
        )
    return tuple(int(v) for v in values)


def _pair(value, name, default=None):
    return _ntuple(value, 2, name, default=default)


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


def _cast_tensor_float(source, shape, src_type, dst_type):
    if src_type == dst_type:
        return source
    if 0 in shape:
        return tensor.EmptyOp(shape, dst_type).result
    zero, one = _index(0), _index(1)
    dest = _zero_tensor(shape, dst_type)
    widen = ir.FloatType(dst_type).width > ir.FloatType(src_type).width

    def convert(indices, tensors):
        val = tensor.ExtractOp(source, list(indices)).result
        casted = (
            arith.ExtFOp(dst_type, val).result
            if widen
            else arith.TruncFOp(dst_type, val).result
        )
        return [tensor.InsertOp(casted, tensors[0], list(indices)).result]

    return _loops([(zero, _index(s), one) for s in shape], [dest], convert)[0]


def adaptive_avg_pool_backward(node, symbol_table, spatial_dims):
    """Distribute each gradient over the corresponding adaptive window."""
    grad = _tensor_value(node, 0, "grad_output", symbol_table)
    source = _tensor_value(node, 1, "self", symbol_table)
    source_type = ir.RankedTensorType(source.type)
    grad_type = ir.RankedTensorType(grad.type)
    shape, grad_shape = list(source_type.shape), list(grad_type.shape)
    element = source_type.element_type
    if (
        str(element) not in ("f16", "bf16", "f32", "f64")
        or element != grad_type.element_type
    ):
        raise NotImplementedError(
            "adaptive average pooling backward requires matching CPU float tensors"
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

    if 0 in shape:
        return _zero_tensor(shape, element)
    reduced = str(element) in ("f16", "bf16")
    accum_type = ir.F32Type.get() if reduced else element
    initial = _zero_tensor(shape, accum_type)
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
        if reduced:
            value = arith.ExtFOp(accum_type, value).result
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
            divisor = arith.SIToFPOp(accum_type, count).result
            value = arith.DivFOp(value, divisor).result
            window.append((start, end, one))

        def add(position, inner_state):
            target = (*fixed, *position)
            previous = tensor.ExtractOp(inner_state[0], target).result
            total = arith.AddFOp(previous, value).result
            return [tensor.InsertOp(total, inner_state[0], target).result]

        return _loops(window, state, add)

    bounds = [(zero, _index(size), one) for size in grad_shape]
    result = _loops(bounds, [initial], distribute)[0]
    return _cast_tensor_float(result, shape, accum_type, element)


def _pool_output_size(size, kernel, stride, padding, ceil_mode):
    result = (
        size + 2 * padding - kernel + (stride - 1 if ceil_mode else 0)
    ) // stride + 1
    if ceil_mode and (result - 1) * stride >= size + padding:
        result -= 1
    return result


def avg_pool_backward(node, symbol_table, spatial_dims):
    """Sum every overlapping output-window contribution in 2D or 3D order."""
    grad = _tensor_value(node, 0, "grad_output", symbol_table)
    source = _tensor_value(node, 1, "self", symbol_table)
    source_type = ir.RankedTensorType(source.type)
    grad_type = ir.RankedTensorType(grad.type)
    shape, grad_shape = list(source_type.shape), list(grad_type.shape)
    element_type = source_type.element_type
    if (
        str(element_type) not in ("f16", "bf16", "f32", "f64")
        or grad_type.element_type != element_type
    ):
        raise NotImplementedError(
            "avg_pool_backward requires matching CPU float tensors"
        )
    if (
        len(shape) not in (spatial_dims + 1, spatial_dims + 2)
        or len(grad_shape) != len(shape)
        or any(v < 0 for v in [*shape, *grad_shape])
    ):
        raise NotImplementedError(
            f"avg_pool{spatial_dims}d_backward requires static shapes"
        )
    spatial = shape[-spatial_dims:]
    batched = len(shape) == spatial_dims + 2
    channels = shape[1] if batched else shape[0]
    batch = shape[0] if batched else 1
    kernel = _ntuple(
        _argument(node, 2, "kernel_size"), spatial_dims, "kernel_size"
    )
    stride = _ntuple(
        _argument(node, 3, "stride", ()), spatial_dims, "stride", kernel
    )
    padding = _ntuple(
        _argument(node, 4, "padding", (0,) * spatial_dims),
        spatial_dims,
        "padding",
    )
    ceil_mode = bool(_argument(node, 5, "ceil_mode", False))
    include_pad = bool(_argument(node, 6, "count_include_pad", True))
    override = _argument(node, 7, "divisor_override")
    if any(v <= 0 for v in (*kernel, *stride, *spatial, channels)) or any(
        p < 0 or p > k // 2 for p, k in zip(padding, kernel)
    ):
        raise ValueError(f"invalid avg_pool{spatial_dims}d_backward geometry")
    if override is not None and (
        not isinstance(override, int) or override == 0
    ):
        raise ValueError("divisor_override must be a nonzero static integer")
    expected_spatial = [
        _pool_output_size(side, k, s, p, ceil_mode)
        for side, k, s, p in zip(spatial, kernel, stride, padding)
    ]
    if (
        grad_shape[:-spatial_dims] != shape[:-spatial_dims]
        or grad_shape[-spatial_dims:] != expected_spatial
        or any(v <= 0 for v in expected_spatial)
    ):
        raise ValueError(
            f"grad_output does not match avg_pool{spatial_dims}d output shape"
        )
    if 0 in shape:
        return _zero_tensor(shape, element_type)

    reduced = str(element_type) in ("f16", "bf16")
    accum_type = ir.F32Type.get() if reduced else element_type
    zero, one = _index(0), _index(1)
    k_idx = [_index(v) for v in kernel]
    s_idx = [_index(v) for v in stride]
    p_idx = [_index(v) for v in padding]
    in_bounds = [_index(v) for v in spatial]
    padded_bounds = [_index(side + p) for side, p in zip(spatial, padding)]
    initial = _zero_tensor(shape, accum_type)

    def distribute(indices, states):
        n, channel, *out_coords = indices
        starts, ends, los, his = [], [], [], []
        for oc, k_v, s_v, p_v, in_b, pad_b in zip(
            out_coords, k_idx, s_idx, p_idx, in_bounds, padded_bounds
        ):
            st = arith.SubIOp(arith.MulIOp(oc, s_v).result, p_v).result
            en = _min(arith.AddIOp(st, k_v).result, pad_b)
            starts.append(st)
            ends.append(en)
            los.append(_max(st, zero))
            his.append(_min(en, in_b))

        grad_indices = (
            [n, channel, *out_coords] if batched else [channel, *out_coords]
        )
        value = tensor.ExtractOp(grad, grad_indices).result
        if reduced:
            value = arith.ExtFOp(accum_type, value).result
        if override is None:
            count = None
            for st, en, lo, hi in zip(starts, ends, los, his):
                extent = (
                    arith.SubIOp(en, st).result
                    if include_pad
                    else arith.SubIOp(hi, lo).result
                )
                count = (
                    extent
                    if count is None
                    else arith.MulIOp(count, extent).result
                )
            count_i64 = arith.IndexCastOp(
                ir.IntegerType.get_signless(64), count
            ).result
            divisor = arith.SIToFPOp(accum_type, count_i64).result
        else:
            divisor = arith.ConstantOp(
                accum_type, ir.FloatAttr.get(accum_type, float(override))
            ).result
        delta = arith.DivFOp(value, divisor).result

        def accumulate(in_coords, tensors):
            position = (
                [n, channel, *in_coords] if batched else [channel, *in_coords]
            )
            previous = tensor.ExtractOp(tensors[0], position).result
            updated = arith.AddFOp(previous, delta).result
            return [tensor.InsertOp(updated, tensors[0], position).result]

        window = [(lo, hi, one) for lo, hi in zip(los, his)]
        return _loops(window, states, accumulate)

    bounds = [
        (zero, _index(v), one) for v in (batch, channels, *expected_spatial)
    ]
    result = _loops(bounds, [initial], distribute)[0]
    return _cast_tensor_float(result, shape, accum_type, element_type)


def avg_pool2d_backward(node, symbol_table):
    return avg_pool_backward(node, symbol_table, 2)


def avg_pool3d_backward(node, symbol_table):
    return avg_pool_backward(node, symbol_table, 3)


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

    if 0 in shape or 0 in grad_shape:
        return _zero_tensor(shape, dtype)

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


def _flat_spatial_index(coords, spatial, i64_type):
    flat = arith.IndexCastOp(i64_type, coords[0]).result
    for coord, extent in zip(coords[1:], spatial[1:]):
        extent_i64 = arith.ConstantOp(i64_type, extent).result
        coord_i64 = arith.IndexCastOp(i64_type, coord).result
        flat = arith.AddIOp(
            arith.MulIOp(flat, extent_i64).result, coord_i64
        ).result
    return flat


def _max_pool_take_condition(candidate, best, has_winner):
    is_gt = arith.CmpFOp(arith.CmpFPredicate.OGT, candidate, best).result
    cand_nan = arith.CmpFOp(
        arith.CmpFPredicate.UNO, candidate, candidate
    ).result
    best_ord = arith.CmpFOp(arith.CmpFPredicate.ORD, best, best).result
    nan_wins = arith.AndIOp(cand_nan, best_ord).result
    better = arith.OrIOp(is_gt, nan_wins).result
    i1 = ir.IntegerType.get_signless(1)
    not_init = arith.XOrIOp(has_winner, arith.ConstantOp(i1, 1).result).result
    return arith.OrIOp(not_init, better).result


def adaptive_max_pool_op(node, symbol_table, spatial_dims):
    """Exact static 2D/3D adaptive max pooling with flat spatial i64 indices."""
    source = _tensor_value(node, 0, "self", symbol_table)
    source_type = ir.RankedTensorType(source.type)
    shape = list(source_type.shape)
    dtype = source_type.element_type
    if str(dtype) not in ("f16", "bf16", "f32", "f64"):
        raise NotImplementedError(
            "adaptive_max_pool requires a CPU floating-point tensor"
        )
    if len(shape) not in (spatial_dims + 1, spatial_dims + 2) or any(
        s < 0 for s in shape
    ):
        raise NotImplementedError("adaptive_max_pool requires static shapes")
    out_spatial = _ntuple(
        _argument(node, 1, "output_size"), spatial_dims, "output_size"
    )
    spatial = shape[-spatial_dims:]
    if any(s <= 0 for s in spatial) or any(s < 0 for s in out_spatial):
        raise ValueError("invalid adaptive_max_pool spatial dimensions")

    out_shape = [*shape[:-spatial_dims], *out_spatial]
    i64 = ir.IntegerType.get_signless(64)
    i1 = ir.IntegerType.get_signless(1)
    if 0 in out_shape:
        return (
            tensor.EmptyOp(out_shape, dtype).result,
            tensor.EmptyOp(out_shape, i64).result,
        )

    out_vals = _zero_tensor(out_shape, dtype)
    idx_type = ir.RankedTensorType.get(out_shape, i64)
    out_idxs = arith.ConstantOp(
        idx_type,
        ir.DenseElementsAttr.get_splat(idx_type, ir.IntegerAttr.get(i64, 0)),
    ).result
    zero, one = _index(0), _index(1)
    zero_val = arith.ConstantOp(dtype, ir.FloatAttr.get(dtype, 0.0)).result
    zero_i64 = arith.ConstantOp(i64, 0).result
    false_i1 = arith.ConstantOp(i1, 0).result
    true_i1 = arith.ConstantOp(i1, 1).result

    spatial_meta = [
        (_index(in_sz), _index(out_sz), _index(out_sz - 1))
        for in_sz, out_sz in zip(spatial, out_spatial)
    ]

    def pool_cell(coords, states):
        fixed, pooled = coords[:-spatial_dims], coords[-spatial_dims:]
        window = []
        for point, (in_sz, out_sz, round_up) in zip(pooled, spatial_meta):
            left = arith.MulIOp(point, in_sz).result
            start = arith.DivUIOp(left, out_sz).result
            right = arith.AddIOp(left, in_sz).result
            end = arith.DivUIOp(
                arith.AddIOp(right, round_up).result, out_sz
            ).result
            window.append((start, end, one))

        def reduce_window(in_coords, acc):
            best_v, best_i, has_w = acc
            val = tensor.ExtractOp(source, [*fixed, *in_coords]).result
            flat = _flat_spatial_index(in_coords, spatial, i64)
            take = _max_pool_take_condition(val, best_v, has_w)
            next_v = arith.SelectOp(take, val, best_v).result
            next_i = arith.SelectOp(take, flat, best_i).result
            return [next_v, next_i, true_i1]

        best_val, best_idx, _ = _loops(
            window, [zero_val, zero_i64, false_i1], reduce_window
        )
        return [
            tensor.InsertOp(best_val, states[0], list(coords)).result,
            tensor.InsertOp(best_idx, states[1], list(coords)).result,
        ]

    bounds = [(zero, _index(s), one) for s in out_shape]
    res_vals, res_idxs = _loops(bounds, [out_vals, out_idxs], pool_cell)
    return res_vals, res_idxs


def fractional_max_pool_op(node, symbol_table, spatial_dims):
    """Exact 2D/3D fractional max pooling using runtime random_samples."""
    source = _tensor_value(node, 0, "self", symbol_table)
    samples = _tensor_value(node, 3, "random_samples", symbol_table)
    source_type = ir.RankedTensorType(source.type)
    samples_type = ir.RankedTensorType(samples.type)
    shape = list(source_type.shape)
    samples_shape = list(samples_type.shape)
    dtype = source_type.element_type
    samples_dtype = samples_type.element_type
    if str(dtype) not in ("f16", "bf16", "f32", "f64") or str(
        samples_dtype
    ) not in ("f16", "bf16", "f32", "f64"):
        raise NotImplementedError(
            "fractional_max_pool requires CPU floating-point tensors"
        )
    if len(shape) not in (spatial_dims + 1, spatial_dims + 2) or any(
        s < 0 for s in (*shape, *samples_shape)
    ):
        raise NotImplementedError("fractional_max_pool requires static shapes")

    kernel = _ntuple(
        _argument(node, 1, "kernel_size"), spatial_dims, "kernel_size"
    )
    out_spatial = _ntuple(
        _argument(node, 2, "output_size"), spatial_dims, "output_size"
    )
    spatial = shape[-spatial_dims:]
    batched = len(shape) == spatial_dims + 2
    batch = shape[0] if batched else 1
    channels = shape[1] if batched else shape[0]
    if (
        len(samples_shape) != 3
        or samples_shape != [batch, channels, spatial_dims]
        or any(o <= 0 for o in out_spatial)
        or any(k <= 0 for k in kernel)
        or any(
            in_s - k < o - 1 for in_s, k, o in zip(spatial, kernel, out_spatial)
        )
    ):
        raise ValueError(
            "invalid fractional_max_pool geometry or samples shape"
        )

    out_shape = [*shape[:-spatial_dims], *out_spatial]
    i64 = ir.IntegerType.get_signless(64)
    i1 = ir.IntegerType.get_signless(1)
    f64 = ir.F64Type.get()
    index_type = ir.IndexType.get()
    if 0 in out_shape:
        return (
            tensor.EmptyOp(out_shape, dtype).result,
            tensor.EmptyOp(out_shape, i64).result,
        )

    out_vals = _zero_tensor(out_shape, dtype)
    idx_type = ir.RankedTensorType.get(out_shape, i64)
    out_idxs = arith.ConstantOp(
        idx_type,
        ir.DenseElementsAttr.get_splat(idx_type, ir.IntegerAttr.get(i64, 0)),
    ).result
    zero, one = _index(0), _index(1)
    zero_val = arith.ConstantOp(dtype, ir.FloatAttr.get(dtype, 0.0)).result
    zero_i64 = arith.ConstantOp(i64, 0).result
    false_i1 = arith.ConstantOp(i1, 0).result
    true_i1 = arith.ConstantOp(i1, 1).result

    # PyTorch 2D indexes random_samples as (W, H) -> (1, 0), whereas 3D
    # indexes random_samples as (T/D, H, W) -> (0, 1, 2).
    sample_axes = (1, 0) if spatial_dims == 2 else (0, 1, 2)
    sample_axis_idx = [_index(a) for a in sample_axes]
    alphas = [
        arith.ConstantOp(
            f64,
            ir.FloatAttr.get(
                f64, float(in_s - k) / float(o - 1) if o > 1 else 0.0
            ),
        ).result
        for in_s, k, o in zip(spatial, kernel, out_spatial)
    ]
    last_out_idx = [_index(o - 1) for o in out_spatial]
    last_starts = [_index(in_s - k) for in_s, k in zip(spatial, kernel)]
    kernel_idx = [_index(k) for k in kernel]

    def _sample_as_f64(n_idx, c_idx, axis_idx):
        raw = tensor.ExtractOp(samples, [n_idx, c_idx, axis_idx]).result
        if samples_dtype == f64:
            return raw
        return arith.ExtFOp(f64, raw).result

    def _interval_start(
        out_coord, sample_f64, alpha_f64, last_oc, last_st, out_sz
    ):
        if out_sz == 1:
            return zero
        is_last = arith.CmpIOp(
            arith.CmpIPredicate.eq, out_coord, last_oc
        ).result
        oc_i64 = arith.IndexCastOp(i64, out_coord).result
        oc_f64 = arith.SIToFPOp(f64, oc_i64).result
        lhs_f = arith.MulFOp(
            arith.AddFOp(oc_f64, sample_f64).result, alpha_f64
        ).result
        rhs_f = arith.MulFOp(sample_f64, alpha_f64).result
        lhs_i = arith.FPToSIOp(i64, math_dialect.FloorOp(lhs_f).result).result
        rhs_i = arith.FPToSIOp(i64, math_dialect.FloorOp(rhs_f).result).result
        diff_idx = arith.IndexCastOp(
            index_type, arith.SubIOp(lhs_i, rhs_i).result
        ).result
        return arith.SelectOp(is_last, last_st, diff_idx).result

    def pool_cell(coords, states):
        n_idx, c_idx, *out_coords = coords
        fixed = [n_idx, c_idx] if batched else [c_idx]
        target_coords = (
            [n_idx, c_idx, *out_coords] if batched else [c_idx, *out_coords]
        )
        window = []
        for oc, s_ax, alpha_v, last_oc, last_st, k_idx, o_sz in zip(
            out_coords,
            sample_axis_idx,
            alphas,
            last_out_idx,
            last_starts,
            kernel_idx,
            out_spatial,
        ):
            s_val = _sample_as_f64(n_idx, c_idx, s_ax)
            start = _interval_start(oc, s_val, alpha_v, last_oc, last_st, o_sz)
            end = arith.AddIOp(start, k_idx).result
            window.append((start, end, one))

        def reduce_window(in_coords, acc):
            best_v, best_i, has_w = acc
            val = tensor.ExtractOp(source, [*fixed, *in_coords]).result
            flat = _flat_spatial_index(in_coords, spatial, i64)
            take = _max_pool_take_condition(val, best_v, has_w)
            next_v = arith.SelectOp(take, val, best_v).result
            next_i = arith.SelectOp(take, flat, best_i).result
            return [next_v, next_i, true_i1]

        best_val, best_idx, _ = _loops(
            window, [zero_val, zero_i64, false_i1], reduce_window
        )
        return [
            tensor.InsertOp(best_val, states[0], target_coords).result,
            tensor.InsertOp(best_idx, states[1], target_coords).result,
        ]

    bounds = [(zero, _index(s), one) for s in (batch, channels, *out_spatial)]
    res_vals, res_idxs = _loops(bounds, [out_vals, out_idxs], pool_cell)
    return res_vals, res_idxs
