"""Static 2D convolution gradients with exact grouped index geometry."""

import buddy_mlir.ir as ir
from buddy_mlir.dialects import arith, scf, tensor

from ._pool_conv_backward import (
    _argument,
    _index,
    _loops,
    _pair,
    _tensor_value,
    _zero_tensor,
)


def _binary(kind, lhs, rhs):
    return kind(lhs, rhs).result


def _inside(value, bound, zero):
    lower = arith.CmpIOp(arith.CmpIPredicate.sge, value, zero).result
    upper = arith.CmpIOp(arith.CmpIPredicate.slt, value, bound).result
    return arith.AndIOp(lower, upper).result


def _conditional(condition, states, update):
    branch = scf.IfOp(
        condition, [value.type for value in states], has_else=True
    )
    with ir.InsertionPoint(branch.then_block):
        scf.YieldOp(update())
    with ir.InsertionPoint(branch.else_block):
        scf.YieldOp(states)
    return list(branch.results)


def _accumulate(result, position, value):
    previous = tensor.ExtractOp(result, position).result
    total = arith.AddFOp(previous, value).result
    return tensor.InsertOp(total, result, position).result


def convolution_backward(node, symbol_table):
    grad = _tensor_value(node, 0, "grad_output", symbol_table)
    source = _tensor_value(node, 1, "input", symbol_table)
    weight = _tensor_value(node, 2, "weight", symbol_table)
    kinds = [
        ir.RankedTensorType(value.type) for value in (grad, source, weight)
    ]
    shapes = [list(kind.shape) for kind in kinds]
    grad_shape, input_shape, weight_shape = shapes
    dtype = kinds[1].element_type
    if str(dtype) not in ("f32", "f64") or any(
        kind.element_type != dtype for kind in kinds
    ):
        raise NotImplementedError(
            "convolution_backward requires matching float32/float64 tensors"
        )
    if any(
        len(shape) != 4 or any(dim < 0 for dim in shape) for shape in shapes
    ):
        raise NotImplementedError(
            "convolution_backward requires static 2D NCHW tensors"
        )
    stride = _pair(_argument(node, 4, "stride"), "stride")
    padding = _pair(_argument(node, 5, "padding"), "padding")
    dilation = _pair(_argument(node, 6, "dilation"), "dilation")
    transposed = bool(_argument(node, 7, "transposed"))
    output_padding = _pair(
        _argument(node, 8, "output_padding"), "output_padding"
    )
    groups = _argument(node, 9, "groups")
    mask = tuple(_argument(node, 10, "output_mask"))
    if len(mask) != 3 or any(not isinstance(item, bool) for item in mask):
        raise ValueError("output_mask must contain three static booleans")
    if not isinstance(groups, int) or groups <= 0:
        raise ValueError("groups must be a positive static integer")
    batch, cin, height, width = input_shape
    gout_batch, cout, out_h, out_w = grad_shape
    kh, kw = weight_shape[-2:]
    if any(
        v <= 0
        for v in (
            cin,
            cout,
            height,
            width,
            out_h,
            out_w,
            kh,
            kw,
            *stride,
            *dilation,
        )
    ) or any(v < 0 for v in (*padding, *output_padding)):
        raise ValueError("invalid convolution_backward geometry")
    if batch != gout_batch or cin % groups or cout % groups:
        raise ValueError("incompatible convolution batch/channels/groups")
    cin_group, cout_group = cin // groups, cout // groups
    expected_weight = (
        [cin, cout_group, kh, kw] if transposed else [cout, cin_group, kh, kw]
    )
    if weight_shape != expected_weight:
        raise ValueError("weight shape does not match convolution groups")
    expected_spatial = []
    for extent, kernel, step, pad, dil, extra in zip(
        (height, width), (kh, kw), stride, padding, dilation, output_padding
    ):
        if transposed:
            if extra >= step and extra >= dil:
                raise ValueError(
                    "output_padding must be smaller than stride or dilation"
                )
            expected_spatial.append(
                (extent - 1) * step - 2 * pad + dil * (kernel - 1) + extra + 1
            )
        else:
            expected_spatial.append(
                (extent + 2 * pad - dil * (kernel - 1) - 1) // step + 1
            )
    if expected_spatial != [out_h, out_w]:
        raise ValueError("grad_output shape does not match convolution output")
    bias_sizes = _argument(node, 3, "bias_sizes")
    if bias_sizes is not None and list(bias_sizes) != [cout]:
        raise NotImplementedError(
            "bias_sizes must be None or the output-channel shape"
        )

    zero, one = _index(0), _index(1)
    sh, sw = map(_index, stride)
    ph, pw = map(_index, padding)
    dh, dw = map(_index, dilation)
    hbound, wbound = map(
        _index, (out_h, out_w) if transposed else (height, width)
    )
    ci_group, co_group = map(_index, (cin_group, cout_group))
    requested = [i for i in (0, 1) if mask[i]]
    states = [
        _zero_tensor(input_shape if i == 0 else weight_shape, dtype)
        for i in requested
    ]

    def distribute(indices, tensors):
        n, channel, row, column, other, kr, kc = indices
        divisor = ci_group if transposed else co_group
        group = arith.DivUIOp(channel, divisor).result
        other_channel = _binary(
            arith.AddIOp,
            _binary(arith.MulIOp, group, co_group if transposed else ci_group),
            other,
        )
        mapped_h = _binary(
            arith.AddIOp,
            _binary(arith.SubIOp, _binary(arith.MulIOp, row, sh), ph),
            _binary(arith.MulIOp, kr, dh),
        )
        mapped_w = _binary(
            arith.AddIOp,
            _binary(arith.SubIOp, _binary(arith.MulIOp, column, sw), pw),
            _binary(arith.MulIOp, kc, dw),
        )
        valid = _binary(
            arith.AndIOp,
            _inside(mapped_h, hbound, zero),
            _inside(mapped_w, wbound, zero),
        )
        if transposed:
            xposition = [n, channel, row, column]
            gposition = [n, other_channel, mapped_h, mapped_w]
        else:
            xposition = [n, other_channel, mapped_h, mapped_w]
            gposition = [n, channel, row, column]
        wposition = [channel, other, kr, kc]

        def update():
            gradient = tensor.ExtractOp(grad, gposition).result
            values = []
            for output, current in zip(requested, tensors):
                operand = tensor.ExtractOp(
                    weight if output == 0 else source,
                    wposition if output == 0 else xposition,
                ).result
                product = arith.MulFOp(gradient, operand).result
                values.append(
                    _accumulate(
                        current,
                        xposition if output == 0 else wposition,
                        product,
                    )
                )
            return values

        return _conditional(valid, tensors, update)

    if requested:
        extents = (
            (batch, cin, height, width, cout_group, kh, kw)
            if transposed
            else (batch, cout, out_h, out_w, cin_group, kh, kw)
        )
        states = _loops(
            [(zero, _index(size), one) for size in extents], states, distribute
        )
    result = [None, None, None]
    for index, value in zip(requested, states):
        result[index] = value
    if mask[2]:
        initial = _zero_tensor([cout], dtype)

        def sum_bias(indices, tensors):
            n, channel, row, column = indices
            value = tensor.ExtractOp(grad, [n, channel, row, column]).result
            return [_accumulate(tensors[0], [channel], value)]

        extents = (batch, cout, out_h, out_w)
        result[2] = _loops(
            [(zero, _index(size), one) for size in extents], [initial], sum_bias
        )[0]
    return tuple(result)
