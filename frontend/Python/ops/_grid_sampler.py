# ===- _grid_sampler.py --------------------------------------------------------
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
# Exact CPU ATen grid_sampler_{2,3}d forward and backward lowerings.
#
# ===---------------------------------------------------------------------------

import buddy_mlir.ir as ir
from buddy_mlir.dialects import arith, math, tensor

from .utils import _argument, _index, _loops


def _fconst(fty, value: float):
    return arith.ConstantOp(fty, ir.FloatAttr.get(fty, float(value))).result


def _iconst64(value: int):
    i64 = ir.IntegerType.get_signless(64)
    return arith.ConstantOp(i64, ir.IntegerAttr.get(i64, int(value))).result


def _work_dtype(dtype):
    if str(dtype) in ("f16", "bf16", "f32"):
        return ir.F32Type.get()
    if str(dtype) == "f64":
        return ir.F64Type.get()
    raise NotImplementedError(f"Unsupported grid_sampler dtype: {dtype}")


def _to_work(val, dtype, fty):
    if dtype == fty:
        return val
    return arith.ExtFOp(fty, val).result


def _from_work(val, dtype, fty):
    if dtype == fty:
        return val
    return arith.TruncFOp(dtype, val).result


def _cast_tensor(src, shape, src_dtype, dst_dtype):
    if src_dtype == dst_dtype:
        return src
    if 0 in shape:
        return tensor.EmptyOp(shape, dst_dtype).result
    init = tensor.EmptyOp(shape, dst_dtype).result
    zero, one = _index(0), _index(1)

    def body(idx, state):
        v = tensor.ExtractOp(src, list(idx)).result
        if ir.FloatType(dst_dtype).width > ir.FloatType(src_dtype).width:
            c = arith.ExtFOp(dst_dtype, v).result
        else:
            c = arith.TruncFOp(dst_dtype, v).result
        return [tensor.InsertOp(c, state[0], list(idx)).result]

    return _loops([(zero, _index(s), one) for s in shape], [init], body)[0]


def _zero_tensor(shape, dtype):
    if 0 in shape:
        return tensor.EmptyOp(shape, dtype).result
    z = _fconst(dtype, 0.0)
    return tensor.SplatOp(ir.RankedTensorType.get(shape, dtype), z, []).result


def _safe_fptosi64(x, fty):
    lo = _fconst(fty, -2147483648.0)
    hi = _fconst(fty, 2147483646.0)
    ge_lo = arith.CmpFOp(arith.CmpFPredicate.OGE, x, lo).result
    le_hi = arith.CmpFOp(arith.CmpFPredicate.OLE, x, hi).result
    ok = arith.AndIOp(ge_lo, le_hi).result
    safe = arith.SelectOp(ok, x, _fconst(fty, -100.0)).result
    return arith.FPToSIOp(ir.IntegerType.get_signless(64), safe).result


def _nearbyint(x, fty):
    half = _fconst(fty, 0.5)
    one = _fconst(fty, 1.0)
    xp = arith.AddFOp(x, half).result
    fl = math.FloorOp(xp).result
    is_tie = arith.CmpFOp(arith.CmpFPredicate.OEQ, xp, fl).result
    fl_i = _safe_fptosi64(fl, fty)
    is_odd = arith.CmpIOp(
        arith.CmpIPredicate.ne,
        arith.AndIOp(fl_i, _iconst64(1)).result,
        _iconst64(0),
    ).result
    sub_one = arith.AndIOp(is_tie, is_odd).result
    return arith.SelectOp(sub_one, arith.SubFOp(fl, one).result, fl).result


def _unnormalize_with_mask(coord, size: int, align_corners: bool, fty):
    one = _fconst(fty, 1.0)
    half = _fconst(fty, 0.5)
    if align_corners:
        mult = _fconst(fty, (size - 1) / 2.0)
        val = arith.MulFOp(
            arith.MulFOp(arith.AddFOp(coord, one).result, half).result,
            _fconst(fty, float(size - 1)),
        ).result
        return val, mult
    mult = _fconst(fty, size / 2.0)
    val = arith.MulFOp(
        arith.SubFOp(
            arith.MulFOp(
                arith.AddFOp(coord, one).result, _fconst(fty, float(size))
            ).result,
            one,
        ).result,
        half,
    ).result
    return val, mult


def _clip_coordinates_set_grad(val, size: int, fty):
    zero = _fconst(fty, 0.0)
    one = _fconst(fty, 1.0)
    hi = _fconst(fty, float(size - 1))
    le_zero = arith.CmpFOp(arith.CmpFPredicate.OLE, val, zero).result
    ge_hi = arith.CmpFOp(arith.CmpFPredicate.OGE, val, hi).result
    clipped_hi = arith.SelectOp(ge_hi, hi, val).result
    grad_hi = arith.SelectOp(ge_hi, zero, one).result
    out_val = arith.SelectOp(le_zero, zero, clipped_hi).result
    out_grad = arith.SelectOp(le_zero, zero, grad_hi).result
    return out_val, out_grad


def _reflect_coordinates_set_grad(val, twice_low: int, twice_high: int, fty):
    zero = _fconst(fty, 0.0)
    if twice_low == twice_high:
        return zero, zero
    one = _fconst(fty, 1.0)
    neg_one = _fconst(fty, -1.0)
    min_val = _fconst(fty, twice_low / 2.0)
    span = _fconst(fty, (twice_high - twice_low) / 2.0)
    shifted = arith.SubFOp(val, min_val).result
    lt_zero = arith.CmpFOp(arith.CmpFPredicate.OLT, shifted, zero).result
    grad_sign = arith.SelectOp(lt_zero, neg_one, one).result
    pos = arith.SelectOp(lt_zero, arith.NegFOp(shifted).result, shifted).result
    extra = arith.RemFOp(pos, span).result
    flips_f = math.FloorOp(arith.DivFOp(pos, span).result).result
    flips_i = _safe_fptosi64(flips_f, fty)
    is_odd = arith.CmpIOp(
        arith.CmpIPredicate.ne,
        arith.AndIOp(flips_i, _iconst64(1)).result,
        _iconst64(0),
    ).result
    even_val = arith.AddFOp(extra, min_val).result
    odd_val = arith.AddFOp(arith.SubFOp(span, extra).result, min_val).result
    out_val = arith.SelectOp(is_odd, odd_val, even_val).result
    out_grad = arith.SelectOp(
        is_odd, arith.NegFOp(grad_sign).result, grad_sign
    ).result
    return out_val, out_grad


def _compute_source_index_set_grad(
    coord, size: int, padding_mode: int, align_corners: bool, fty
):
    val, mult = _unnormalize_with_mask(coord, size, align_corners, fty)
    if padding_mode == 1:  # border
        val, dclip = _clip_coordinates_set_grad(val, size, fty)
        mult = arith.MulFOp(mult, dclip).result
    elif padding_mode == 2:  # reflection
        if align_corners:
            val, drefl = _reflect_coordinates_set_grad(
                val, 0, 2 * (size - 1), fty
            )
        else:
            val, drefl = _reflect_coordinates_set_grad(
                val, -1, 2 * size - 1, fty
            )
        val, dclip = _clip_coordinates_set_grad(val, size, fty)
        mult = arith.MulFOp(arith.MulFOp(mult, drefl).result, dclip).result
    # Safe downgrade check matching ATen safe_downgrade_to_int_range
    lo = _fconst(fty, -2147483648.0)
    hi = _fconst(fty, 2147483646.0)
    ok = arith.AndIOp(
        arith.CmpFOp(arith.CmpFPredicate.OGE, val, lo).result,
        arith.CmpFOp(arith.CmpFPredicate.OLE, val, hi).result,
    ).result
    val = arith.SelectOp(ok, val, _fconst(fty, -100.0)).result
    return val, mult


def _bounded_coord_float(
    val, size: int, padding_mode: int, align_corners: bool, fty
):
    if padding_mode == 1:
        v, _ = _clip_coordinates_set_grad(val, size, fty)
        return v
    if padding_mode == 2:
        if align_corners:
            v, _ = _reflect_coordinates_set_grad(val, 0, 2 * (size - 1), fty)
        else:
            v, _ = _reflect_coordinates_set_grad(val, -1, 2 * size - 1, fty)
        v, _ = _clip_coordinates_set_grad(v, size, fty)
        return v
    return val


def _within_bounds_i64(coords_with_sizes):
    cond = arith.ConstantOp(ir.IntegerType.get_signless(1), 1).result
    zero64 = _iconst64(0)
    for c64, sz in coords_with_sizes:
        ge0 = arith.CmpIOp(arith.CmpIPredicate.sge, c64, zero64).result
        lt = arith.CmpIOp(arith.CmpIPredicate.slt, c64, _iconst64(sz)).result
        cond = arith.AndIOp(cond, arith.AndIOp(ge0, lt).result).result
    return cond


def _i64_to_index(c64):
    return arith.IndexCastOp(ir.IndexType.get(), c64).result


def _cubic_conv1(t, fty):
    # ((A + 2) * t - (A + 3)) * t * t + 1, A = -0.75 => (1.25 * t - 2.25) * t^2 + 1
    t2 = arith.MulFOp(t, t).result
    inner = arith.SubFOp(
        arith.MulFOp(_fconst(fty, 1.25), t).result, _fconst(fty, 2.25)
    ).result
    return arith.AddFOp(
        arith.MulFOp(inner, t2).result, _fconst(fty, 1.0)
    ).result


def _cubic_conv2(t, fty):
    # ((A * t - 5A) * t + 8A) * t - 4A, A = -0.75 => ((-0.75 * t + 3.75) * t - 6.0) * t + 3.0
    p1 = arith.AddFOp(
        arith.MulFOp(_fconst(fty, -0.75), t).result, _fconst(fty, 3.75)
    ).result
    p2 = arith.SubFOp(arith.MulFOp(p1, t).result, _fconst(fty, 6.0)).result
    return arith.AddFOp(arith.MulFOp(p2, t).result, _fconst(fty, 3.0)).result


def _dcubic_conv1(t, fty):
    # (3 * (A + 2) * t - 2 * (A + 3)) * t, A = -0.75 => (3.75 * t - 4.5) * t
    inner = arith.SubFOp(
        arith.MulFOp(_fconst(fty, 3.75), t).result, _fconst(fty, 4.5)
    ).result
    return arith.MulFOp(inner, t).result


def _dcubic_conv2(t, fty):
    # (3A * t - 10A) * t + 8A, A = -0.75 => (-2.25 * t + 7.5) * t - 6.0
    inner = arith.AddFOp(
        arith.MulFOp(_fconst(fty, -2.25), t).result, _fconst(fty, 7.5)
    ).result
    return arith.SubFOp(arith.MulFOp(inner, t).result, _fconst(fty, 6.0)).result


def _cubic_coeffs(t, fty):
    one = _fconst(fty, 1.0)
    two = _fconst(fty, 2.0)
    c0 = _cubic_conv2(arith.AddFOp(t, one).result, fty)
    c1 = _cubic_conv1(t, fty)
    c2 = _cubic_conv1(arith.SubFOp(one, t).result, fty)
    c3 = _cubic_conv2(arith.SubFOp(two, t).result, fty)
    return [c0, c1, c2, c3]


def _cubic_dcoeffs(t, fty):
    one = _fconst(fty, 1.0)
    two = _fconst(fty, 2.0)
    d0 = _dcubic_conv2(arith.AddFOp(t, one).result, fty)
    d1 = _dcubic_conv1(t, fty)
    d2 = arith.NegFOp(_dcubic_conv1(arith.SubFOp(one, t).result, fty)).result
    d3 = arith.NegFOp(_dcubic_conv2(arith.SubFOp(two, t).result, fty)).result
    return [d0, d1, d2, d3]


def _sample_if_in_bounds(inp_work, prefix_indices, coords_with_sizes, fty):
    cond = _within_bounds_i64(coords_with_sizes)
    zero_idx = _index(0)
    safe_idx = list(prefix_indices) + [
        arith.SelectOp(cond, _i64_to_index(c64), zero_idx).result
        for c64, _ in coords_with_sizes
    ]
    return arith.SelectOp(
        cond,
        tensor.ExtractOp(inp_work, safe_idx).result,
        _fconst(fty, 0.0),
    ).result


def _add_grad_if_in_bounds(grad_in, prefix_indices, coords_with_sizes, delta):
    cond = _within_bounds_i64(coords_with_sizes)
    zero_idx = _index(0)
    safe_idx = list(prefix_indices) + [
        arith.SelectOp(cond, _i64_to_index(c64), zero_idx).result
        for c64, _ in coords_with_sizes
    ]
    prev = tensor.ExtractOp(grad_in, safe_idx).result
    updated = arith.SelectOp(
        cond, arith.AddFOp(prev, delta).result, prev
    ).result
    return tensor.InsertOp(updated, grad_in, safe_idx).result


def grid_sampler_2d_op(node, symbol_table):
    inp = symbol_table[(str(node.args[0]), 0)]
    grid = symbol_table[(str(node.args[1]), 0)]
    interp = int(_argument(node, 2, "interpolation_mode"))
    pad_mode = int(_argument(node, 3, "padding_mode"))
    align_corners = bool(_argument(node, 4, "align_corners"))

    in_ty = ir.RankedTensorType(inp.type)
    grid_ty = ir.RankedTensorType(grid.type)
    in_shape = list(in_ty.shape)
    grid_shape = list(grid_ty.shape)
    dtype = in_ty.element_type
    grid_dtype = grid_ty.element_type
    n_sz, c_sz, ih, iw = in_shape
    _, oh, ow, _ = grid_shape
    out_shape = [n_sz, c_sz, oh, ow]
    if 0 in out_shape:
        return tensor.EmptyOp(out_shape, dtype).result
    if ih == 0 or iw == 0:
        return _zero_tensor(out_shape, dtype)

    fty = _work_dtype(dtype)
    inp_w = _cast_tensor(inp, in_shape, dtype, fty)
    out_init = tensor.EmptyOp(out_shape, fty).result
    zero, one = _index(0), _index(1)

    def outer_body(n_h_w, outer_state):
        n_idx, h_idx, w_idx = n_h_w
        gx = _to_work(
            tensor.ExtractOp(grid, [n_idx, h_idx, w_idx, zero]).result,
            grid_dtype,
            fty,
        )
        gy = _to_work(
            tensor.ExtractOp(grid, [n_idx, h_idx, w_idx, one]).result,
            grid_dtype,
            fty,
        )

        if interp == 2:  # bicubic
            ix, _ = _unnormalize_with_mask(gx, iw, align_corners, fty)
            iy, _ = _unnormalize_with_mask(gy, ih, align_corners, fty)
            ix_nw = math.FloorOp(ix).result
            iy_nw = math.FloorOp(iy).result
            tx = arith.SubFOp(ix, ix_nw).result
            ty = arith.SubFOp(iy, iy_nw).result
            cx = _cubic_coeffs(tx, fty)
            cy = _cubic_coeffs(ty, fty)
            xs64 = [
                _safe_fptosi64(
                    _bounded_coord_float(
                        arith.AddFOp(ix_nw, _fconst(fty, float(i - 1))).result,
                        iw,
                        pad_mode,
                        align_corners,
                        fty,
                    ),
                    fty,
                )
                for i in range(4)
            ]
            ys64 = [
                _safe_fptosi64(
                    _bounded_coord_float(
                        arith.AddFOp(iy_nw, _fconst(fty, float(j - 1))).result,
                        ih,
                        pad_mode,
                        align_corners,
                        fty,
                    ),
                    fty,
                )
                for j in range(4)
            ]

            def chan_body(c_loop, c_state):
                (c_idx,) = c_loop
                acc = _fconst(fty, 0.0)
                for j in range(4):
                    row_acc = _fconst(fty, 0.0)
                    for i in range(4):
                        v = _sample_if_in_bounds(
                            inp_w,
                            [n_idx, c_idx],
                            [(ys64[j], ih), (xs64[i], iw)],
                            fty,
                        )
                        row_acc = arith.AddFOp(
                            row_acc, arith.MulFOp(v, cx[i]).result
                        ).result
                    acc = arith.AddFOp(
                        acc, arith.MulFOp(row_acc, cy[j]).result
                    ).result
                return [
                    tensor.InsertOp(
                        acc, c_state[0], [n_idx, c_idx, h_idx, w_idx]
                    ).result
                ]

            return _loops([(zero, _index(c_sz), one)], outer_state, chan_body)

        ix, _ = _compute_source_index_set_grad(
            gx, iw, pad_mode, align_corners, fty
        )
        iy, _ = _compute_source_index_set_grad(
            gy, ih, pad_mode, align_corners, fty
        )
        if interp == 1:  # nearest
            ix_n = _safe_fptosi64(_nearbyint(ix, fty), fty)
            iy_n = _safe_fptosi64(_nearbyint(iy, fty), fty)

            def chan_body(c_loop, c_state):
                (c_idx,) = c_loop
                v = _sample_if_in_bounds(
                    inp_w, [n_idx, c_idx], [(iy_n, ih), (ix_n, iw)], fty
                )
                return [
                    tensor.InsertOp(
                        v, c_state[0], [n_idx, c_idx, h_idx, w_idx]
                    ).result
                ]

            return _loops([(zero, _index(c_sz), one)], outer_state, chan_body)

        # interp == 0: bilinear
        ix_nw_f = math.FloorOp(ix).result
        iy_nw_f = math.FloorOp(iy).result
        ix_nw = _safe_fptosi64(ix_nw_f, fty)
        iy_nw = _safe_fptosi64(iy_nw_f, fty)
        ix_ne = arith.AddIOp(ix_nw, _iconst64(1)).result
        iy_ne = iy_nw
        ix_sw = ix_nw
        iy_sw = arith.AddIOp(iy_nw, _iconst64(1)).result
        ix_se = ix_ne
        iy_se = iy_sw

        ix_se_f = arith.AddFOp(ix_nw_f, _fconst(fty, 1.0)).result
        iy_se_f = arith.AddFOp(iy_nw_f, _fconst(fty, 1.0)).result
        dx_e = arith.SubFOp(ix_se_f, ix).result
        dx_w = arith.SubFOp(ix, ix_nw_f).result
        dy_s = arith.SubFOp(iy_se_f, iy).result
        dy_n = arith.SubFOp(iy, iy_nw_f).result

        w_nw = arith.MulFOp(dx_e, dy_s).result
        w_ne = arith.MulFOp(dx_w, dy_s).result
        w_sw = arith.MulFOp(dx_e, dy_n).result
        w_se = arith.MulFOp(dx_w, dy_n).result
        corners = [
            (iy_nw, ix_nw, w_nw),
            (iy_ne, ix_ne, w_ne),
            (iy_sw, ix_sw, w_sw),
            (iy_se, ix_se, w_se),
        ]

        def chan_body(c_loop, c_state):
            (c_idx,) = c_loop
            acc = _fconst(fty, 0.0)
            for cy64, cx64, weight in corners:
                v = _sample_if_in_bounds(
                    inp_w, [n_idx, c_idx], [(cy64, ih), (cx64, iw)], fty
                )
                acc = arith.AddFOp(acc, arith.MulFOp(v, weight).result).result
            return [
                tensor.InsertOp(
                    acc, c_state[0], [n_idx, c_idx, h_idx, w_idx]
                ).result
            ]

        return _loops([(zero, _index(c_sz), one)], outer_state, chan_body)

    out_w = _loops(
        [
            (zero, _index(n_sz), one),
            (zero, _index(oh), one),
            (zero, _index(ow), one),
        ],
        [out_init],
        outer_body,
    )[0]
    return _cast_tensor(out_w, out_shape, fty, dtype)


def grid_sampler_2d_backward_op(node, symbol_table):
    grad_out = symbol_table[(str(node.args[0]), 0)]
    inp = symbol_table[(str(node.args[1]), 0)]
    grid = symbol_table[(str(node.args[2]), 0)]
    interp = int(_argument(node, 3, "interpolation_mode"))
    pad_mode = int(_argument(node, 4, "padding_mode"))
    align_corners = bool(_argument(node, 5, "align_corners"))
    mask_arg = _argument(node, 6, "output_mask")
    need_input = True if mask_arg is None else bool(mask_arg[0])

    in_ty = ir.RankedTensorType(inp.type)
    grid_ty = ir.RankedTensorType(grid.type)
    go_ty = ir.RankedTensorType(grad_out.type)
    in_shape = list(in_ty.shape)
    grid_shape = list(grid_ty.shape)
    go_shape = list(go_ty.shape)
    dtype = in_ty.element_type
    grid_dtype = grid_ty.element_type
    n_sz, c_sz, ih, iw = in_shape
    _, oh, ow, _ = grid_shape

    if 0 in in_shape or 0 in grid_shape or 0 in go_shape:
        gi = _zero_tensor(in_shape, dtype) if need_input else None
        gg = _zero_tensor(grid_shape, grid_dtype)
        return gi, gg

    fty = _work_dtype(dtype)
    inp_w = _cast_tensor(inp, in_shape, dtype, fty)
    go_w = _cast_tensor(grad_out, go_shape, dtype, fty)
    gi_init = _zero_tensor(in_shape, fty) if need_input else None
    gg_init = _zero_tensor(grid_shape, fty)
    zero, one = _index(0), _index(1)

    init_states = [gi_init, gg_init] if need_input else [gg_init]

    def outer_body(n_h_w, outer_state):
        n_idx, h_idx, w_idx = n_h_w
        gx = _to_work(
            tensor.ExtractOp(grid, [n_idx, h_idx, w_idx, zero]).result,
            grid_dtype,
            fty,
        )
        gy = _to_work(
            tensor.ExtractOp(grid, [n_idx, h_idx, w_idx, one]).result,
            grid_dtype,
            fty,
        )

        if interp == 2:  # bicubic
            ix, gmx = _unnormalize_with_mask(gx, iw, align_corners, fty)
            iy, gmy = _unnormalize_with_mask(gy, ih, align_corners, fty)
            ix_nw = math.FloorOp(ix).result
            iy_nw = math.FloorOp(iy).result
            tx = arith.SubFOp(ix, ix_nw).result
            ty = arith.SubFOp(iy, iy_nw).result
            cx = _cubic_coeffs(tx, fty)
            cy = _cubic_coeffs(ty, fty)
            dcx = _cubic_dcoeffs(tx, fty)
            dcy = _cubic_dcoeffs(ty, fty)
            xs64 = [
                _safe_fptosi64(
                    _bounded_coord_float(
                        arith.AddFOp(ix_nw, _fconst(fty, float(i - 1))).result,
                        iw,
                        pad_mode,
                        align_corners,
                        fty,
                    ),
                    fty,
                )
                for i in range(4)
            ]
            ys64 = [
                _safe_fptosi64(
                    _bounded_coord_float(
                        arith.AddFOp(iy_nw, _fconst(fty, float(j - 1))).result,
                        ih,
                        pad_mode,
                        align_corners,
                        fty,
                    ),
                    fty,
                )
                for j in range(4)
            ]

            c_init = (
                [outer_state[0], _fconst(fty, 0.0), _fconst(fty, 0.0)]
                if need_input
                else [_fconst(fty, 0.0), _fconst(fty, 0.0)]
            )

            def chan_body(c_loop, c_state):
                (c_idx,) = c_loop
                gval = tensor.ExtractOp(
                    go_w, [n_idx, c_idx, h_idx, w_idx]
                ).result
                if need_input:
                    gi_cur, gix_acc, giy_acc = c_state
                else:
                    gix_acc, giy_acc = c_state
                for j in range(4):
                    for i in range(4):
                        coords = [(ys64[j], ih), (xs64[i], iw)]
                        if need_input:
                            w_ij = arith.MulFOp(cy[j], cx[i]).result
                            gi_cur = _add_grad_if_in_bounds(
                                gi_cur,
                                [n_idx, c_idx],
                                coords,
                                arith.MulFOp(gval, w_ij).result,
                            )
                        val = _sample_if_in_bounds(
                            inp_w, [n_idx, c_idx], coords, fty
                        )
                        vg = arith.MulFOp(val, gval).result
                        gix_acc = arith.AddFOp(
                            gix_acc,
                            arith.MulFOp(
                                vg, arith.MulFOp(cy[j], dcx[i]).result
                            ).result,
                        ).result
                        giy_acc = arith.AddFOp(
                            giy_acc,
                            arith.MulFOp(
                                vg, arith.MulFOp(dcy[j], cx[i]).result
                            ).result,
                        ).result
                return (
                    [gi_cur, gix_acc, giy_acc]
                    if need_input
                    else [gix_acc, giy_acc]
                )

            c_res = _loops([(zero, _index(c_sz), one)], c_init, chan_body)
            if need_input:
                gi_next, gix_tot, giy_tot = c_res
                gg_cur = outer_state[1]
            else:
                gix_tot, giy_tot = c_res
                gg_cur = outer_state[0]
            gg_cur = tensor.InsertOp(
                arith.MulFOp(gix_tot, gmx).result,
                gg_cur,
                [n_idx, h_idx, w_idx, zero],
            ).result
            gg_cur = tensor.InsertOp(
                arith.MulFOp(giy_tot, gmy).result,
                gg_cur,
                [n_idx, h_idx, w_idx, one],
            ).result
            return [gi_next, gg_cur] if need_input else [gg_cur]

        ix, gmx = _compute_source_index_set_grad(
            gx, iw, pad_mode, align_corners, fty
        )
        iy, gmy = _compute_source_index_set_grad(
            gy, ih, pad_mode, align_corners, fty
        )
        if interp == 1:  # nearest (grad_grid is always 0)
            if not need_input:
                return outer_state
            ix_n = _safe_fptosi64(_nearbyint(ix, fty), fty)
            iy_n = _safe_fptosi64(_nearbyint(iy, fty), fty)

            def chan_body(c_loop, c_state):
                (c_idx,) = c_loop
                gval = tensor.ExtractOp(
                    go_w, [n_idx, c_idx, h_idx, w_idx]
                ).result
                gi_cur = _add_grad_if_in_bounds(
                    c_state[0], [n_idx, c_idx], [(iy_n, ih), (ix_n, iw)], gval
                )
                return [gi_cur]

            (gi_next,) = _loops(
                [(zero, _index(c_sz), one)], [outer_state[0]], chan_body
            )
            return [gi_next, outer_state[1]]

        # interp == 0: bilinear
        ix_nw_f = math.FloorOp(ix).result
        iy_nw_f = math.FloorOp(iy).result
        ix_nw = _safe_fptosi64(ix_nw_f, fty)
        iy_nw = _safe_fptosi64(iy_nw_f, fty)
        ix_ne = arith.AddIOp(ix_nw, _iconst64(1)).result
        iy_ne = iy_nw
        ix_sw = ix_nw
        iy_sw = arith.AddIOp(iy_nw, _iconst64(1)).result
        ix_se = ix_ne
        iy_se = iy_sw

        ix_se_f = arith.AddFOp(ix_nw_f, _fconst(fty, 1.0)).result
        iy_se_f = arith.AddFOp(iy_nw_f, _fconst(fty, 1.0)).result
        dx_e = arith.SubFOp(ix_se_f, ix).result
        dx_w = arith.SubFOp(ix, ix_nw_f).result
        dy_s = arith.SubFOp(iy_se_f, iy).result
        dy_n = arith.SubFOp(iy, iy_nw_f).result

        w_nw = arith.MulFOp(dx_e, dy_s).result
        w_ne = arith.MulFOp(dx_w, dy_s).result
        w_sw = arith.MulFOp(dx_e, dy_n).result
        w_se = arith.MulFOp(dx_w, dy_n).result
        neg_dy_s = arith.NegFOp(dy_s).result
        neg_dy_n = arith.NegFOp(dy_n).result
        neg_dx_e = arith.NegFOp(dx_e).result
        neg_dx_w = arith.NegFOp(dx_w).result
        corners = [
            (iy_nw, ix_nw, w_nw, neg_dy_s, neg_dx_e),
            (iy_ne, ix_ne, w_ne, dy_s, neg_dx_w),
            (iy_sw, ix_sw, w_sw, neg_dy_n, dx_e),
            (iy_se, ix_se, w_se, dy_n, dx_w),
        ]
        c_init = (
            [outer_state[0], _fconst(fty, 0.0), _fconst(fty, 0.0)]
            if need_input
            else [_fconst(fty, 0.0), _fconst(fty, 0.0)]
        )

        def chan_body(c_loop, c_state):
            (c_idx,) = c_loop
            gval = tensor.ExtractOp(go_w, [n_idx, c_idx, h_idx, w_idx]).result
            if need_input:
                gi_cur, gix_acc, giy_acc = c_state
            else:
                gix_acc, giy_acc = c_state
            for cy64, cx64, weight, dw_dx, dw_dy in corners:
                coords = [(cy64, ih), (cx64, iw)]
                if need_input:
                    gi_cur = _add_grad_if_in_bounds(
                        gi_cur,
                        [n_idx, c_idx],
                        coords,
                        arith.MulFOp(gval, weight).result,
                    )
                val = _sample_if_in_bounds(inp_w, [n_idx, c_idx], coords, fty)
                vg = arith.MulFOp(val, gval).result
                gix_acc = arith.AddFOp(
                    gix_acc, arith.MulFOp(vg, dw_dx).result
                ).result
                giy_acc = arith.AddFOp(
                    giy_acc, arith.MulFOp(vg, dw_dy).result
                ).result
            return (
                [gi_cur, gix_acc, giy_acc] if need_input else [gix_acc, giy_acc]
            )

        c_res = _loops([(zero, _index(c_sz), one)], c_init, chan_body)
        if need_input:
            gi_next, gix_tot, giy_tot = c_res
            gg_cur = outer_state[1]
        else:
            gix_tot, giy_tot = c_res
            gg_cur = outer_state[0]
        gg_cur = tensor.InsertOp(
            arith.MulFOp(gix_tot, gmx).result,
            gg_cur,
            [n_idx, h_idx, w_idx, zero],
        ).result
        gg_cur = tensor.InsertOp(
            arith.MulFOp(giy_tot, gmy).result,
            gg_cur,
            [n_idx, h_idx, w_idx, one],
        ).result
        return [gi_next, gg_cur] if need_input else [gg_cur]

    res = _loops(
        [
            (zero, _index(n_sz), one),
            (zero, _index(oh), one),
            (zero, _index(ow), one),
        ],
        init_states,
        outer_body,
    )
    if need_input:
        gi_w, gg_w = res
        return (
            _cast_tensor(gi_w, in_shape, fty, dtype),
            _cast_tensor(gg_w, grid_shape, fty, grid_dtype),
        )
    return None, _cast_tensor(res[0], grid_shape, fty, grid_dtype)


def grid_sampler_3d_op(node, symbol_table):
    inp = symbol_table[(str(node.args[0]), 0)]
    grid = symbol_table[(str(node.args[1]), 0)]
    interp = int(_argument(node, 2, "interpolation_mode"))
    pad_mode = int(_argument(node, 3, "padding_mode"))
    align_corners = bool(_argument(node, 4, "align_corners"))

    in_ty = ir.RankedTensorType(inp.type)
    grid_ty = ir.RankedTensorType(grid.type)
    in_shape = list(in_ty.shape)
    grid_shape = list(grid_ty.shape)
    dtype = in_ty.element_type
    grid_dtype = grid_ty.element_type
    n_sz, c_sz, id_sz, ih, iw = in_shape
    _, od, oh, ow, _ = grid_shape
    out_shape = [n_sz, c_sz, od, oh, ow]
    if 0 in out_shape:
        return tensor.EmptyOp(out_shape, dtype).result
    if id_sz == 0 or ih == 0 or iw == 0:
        return _zero_tensor(out_shape, dtype)

    fty = _work_dtype(dtype)
    inp_w = _cast_tensor(inp, in_shape, dtype, fty)
    out_init = tensor.EmptyOp(out_shape, fty).result
    zero, one, two = _index(0), _index(1), _index(2)

    def outer_body(n_d_h_w, outer_state):
        n_idx, d_idx, h_idx, w_idx = n_d_h_w
        gx = _to_work(
            tensor.ExtractOp(grid, [n_idx, d_idx, h_idx, w_idx, zero]).result,
            grid_dtype,
            fty,
        )
        gy = _to_work(
            tensor.ExtractOp(grid, [n_idx, d_idx, h_idx, w_idx, one]).result,
            grid_dtype,
            fty,
        )
        gz = _to_work(
            tensor.ExtractOp(grid, [n_idx, d_idx, h_idx, w_idx, two]).result,
            grid_dtype,
            fty,
        )
        ix, _ = _compute_source_index_set_grad(
            gx, iw, pad_mode, align_corners, fty
        )
        iy, _ = _compute_source_index_set_grad(
            gy, ih, pad_mode, align_corners, fty
        )
        iz, _ = _compute_source_index_set_grad(
            gz, id_sz, pad_mode, align_corners, fty
        )

        if interp == 1:  # nearest
            ix_n = _safe_fptosi64(_nearbyint(ix, fty), fty)
            iy_n = _safe_fptosi64(_nearbyint(iy, fty), fty)
            iz_n = _safe_fptosi64(_nearbyint(iz, fty), fty)

            def chan_body(c_loop, c_state):
                (c_idx,) = c_loop
                v = _sample_if_in_bounds(
                    inp_w,
                    [n_idx, c_idx],
                    [(iz_n, id_sz), (iy_n, ih), (ix_n, iw)],
                    fty,
                )
                return [
                    tensor.InsertOp(
                        v, c_state[0], [n_idx, c_idx, d_idx, h_idx, w_idx]
                    ).result
                ]

            return _loops([(zero, _index(c_sz), one)], outer_state, chan_body)

        # interp == 0: trilinear
        ix0_f = math.FloorOp(ix).result
        iy0_f = math.FloorOp(iy).result
        iz0_f = math.FloorOp(iz).result
        ix0 = _safe_fptosi64(ix0_f, fty)
        iy0 = _safe_fptosi64(iy0_f, fty)
        iz0 = _safe_fptosi64(iz0_f, fty)
        ix1 = arith.AddIOp(ix0, _iconst64(1)).result
        iy1 = arith.AddIOp(iy0, _iconst64(1)).result
        iz1 = arith.AddIOp(iz0, _iconst64(1)).result

        ix1_f = arith.AddFOp(ix0_f, _fconst(fty, 1.0)).result
        iy1_f = arith.AddFOp(iy0_f, _fconst(fty, 1.0)).result
        iz1_f = arith.AddFOp(iz0_f, _fconst(fty, 1.0)).result
        dx_e = arith.SubFOp(ix1_f, ix).result
        dx_w = arith.SubFOp(ix, ix0_f).result
        dy_s = arith.SubFOp(iy1_f, iy).result
        dy_n = arith.SubFOp(iy, iy0_f).result
        dz_b = arith.SubFOp(iz1_f, iz).result
        dz_t = arith.SubFOp(iz, iz0_f).result

        corners = []
        for kz, cz64, wz in ((0, iz0, dz_b), (1, iz1, dz_t)):
            for ky, cy64, wy in ((0, iy0, dy_s), (1, iy1, dy_n)):
                wzy = arith.MulFOp(wz, wy).result
                for kx, cx64, wx in ((0, ix0, dx_e), (1, ix1, dx_w)):
                    corners.append(
                        (cz64, cy64, cx64, arith.MulFOp(wzy, wx).result)
                    )

        def chan_body(c_loop, c_state):
            (c_idx,) = c_loop
            acc = _fconst(fty, 0.0)
            for cz64, cy64, cx64, weight in corners:
                v = _sample_if_in_bounds(
                    inp_w,
                    [n_idx, c_idx],
                    [(cz64, id_sz), (cy64, ih), (cx64, iw)],
                    fty,
                )
                acc = arith.AddFOp(acc, arith.MulFOp(v, weight).result).result
            return [
                tensor.InsertOp(
                    acc, c_state[0], [n_idx, c_idx, d_idx, h_idx, w_idx]
                ).result
            ]

        return _loops([(zero, _index(c_sz), one)], outer_state, chan_body)

    out_w = _loops(
        [
            (zero, _index(n_sz), one),
            (zero, _index(od), one),
            (zero, _index(oh), one),
            (zero, _index(ow), one),
        ],
        [out_init],
        outer_body,
    )[0]
    return _cast_tensor(out_w, out_shape, fty, dtype)


def grid_sampler_3d_backward_op(node, symbol_table):
    grad_out = symbol_table[(str(node.args[0]), 0)]
    inp = symbol_table[(str(node.args[1]), 0)]
    grid = symbol_table[(str(node.args[2]), 0)]
    interp = int(_argument(node, 3, "interpolation_mode"))
    pad_mode = int(_argument(node, 4, "padding_mode"))
    align_corners = bool(_argument(node, 5, "align_corners"))
    mask_arg = _argument(node, 6, "output_mask")
    need_input = True if mask_arg is None else bool(mask_arg[0])

    in_ty = ir.RankedTensorType(inp.type)
    grid_ty = ir.RankedTensorType(grid.type)
    go_ty = ir.RankedTensorType(grad_out.type)
    in_shape = list(in_ty.shape)
    grid_shape = list(grid_ty.shape)
    go_shape = list(go_ty.shape)
    dtype = in_ty.element_type
    grid_dtype = grid_ty.element_type
    n_sz, c_sz, id_sz, ih, iw = in_shape
    _, od, oh, ow, _ = grid_shape

    if 0 in in_shape or 0 in grid_shape or 0 in go_shape:
        gi = _zero_tensor(in_shape, dtype) if need_input else None
        gg = _zero_tensor(grid_shape, grid_dtype)
        return gi, gg

    fty = _work_dtype(dtype)
    inp_w = _cast_tensor(inp, in_shape, dtype, fty)
    go_w = _cast_tensor(grad_out, go_shape, dtype, fty)
    gi_init = _zero_tensor(in_shape, fty) if need_input else None
    gg_init = _zero_tensor(grid_shape, fty)
    zero, one, two = _index(0), _index(1), _index(2)
    init_states = [gi_init, gg_init] if need_input else [gg_init]

    def outer_body(n_d_h_w, outer_state):
        n_idx, d_idx, h_idx, w_idx = n_d_h_w
        gx = _to_work(
            tensor.ExtractOp(grid, [n_idx, d_idx, h_idx, w_idx, zero]).result,
            grid_dtype,
            fty,
        )
        gy = _to_work(
            tensor.ExtractOp(grid, [n_idx, d_idx, h_idx, w_idx, one]).result,
            grid_dtype,
            fty,
        )
        gz = _to_work(
            tensor.ExtractOp(grid, [n_idx, d_idx, h_idx, w_idx, two]).result,
            grid_dtype,
            fty,
        )
        ix, gmx = _compute_source_index_set_grad(
            gx, iw, pad_mode, align_corners, fty
        )
        iy, gmy = _compute_source_index_set_grad(
            gy, ih, pad_mode, align_corners, fty
        )
        iz, gmz = _compute_source_index_set_grad(
            gz, id_sz, pad_mode, align_corners, fty
        )

        if interp == 1:  # nearest (grad_grid is always 0)
            if not need_input:
                return outer_state
            ix_n = _safe_fptosi64(_nearbyint(ix, fty), fty)
            iy_n = _safe_fptosi64(_nearbyint(iy, fty), fty)
            iz_n = _safe_fptosi64(_nearbyint(iz, fty), fty)

            def chan_body(c_loop, c_state):
                (c_idx,) = c_loop
                gval = tensor.ExtractOp(
                    go_w, [n_idx, c_idx, d_idx, h_idx, w_idx]
                ).result
                gi_cur = _add_grad_if_in_bounds(
                    c_state[0],
                    [n_idx, c_idx],
                    [(iz_n, id_sz), (iy_n, ih), (ix_n, iw)],
                    gval,
                )
                return [gi_cur]

            (gi_next,) = _loops(
                [(zero, _index(c_sz), one)], [outer_state[0]], chan_body
            )
            return [gi_next, outer_state[1]]

        # interp == 0: trilinear
        ix0_f = math.FloorOp(ix).result
        iy0_f = math.FloorOp(iy).result
        iz0_f = math.FloorOp(iz).result
        ix0 = _safe_fptosi64(ix0_f, fty)
        iy0 = _safe_fptosi64(iy0_f, fty)
        iz0 = _safe_fptosi64(iz0_f, fty)
        ix1 = arith.AddIOp(ix0, _iconst64(1)).result
        iy1 = arith.AddIOp(iy0, _iconst64(1)).result
        iz1 = arith.AddIOp(iz0, _iconst64(1)).result

        ix1_f = arith.AddFOp(ix0_f, _fconst(fty, 1.0)).result
        iy1_f = arith.AddFOp(iy0_f, _fconst(fty, 1.0)).result
        iz1_f = arith.AddFOp(iz0_f, _fconst(fty, 1.0)).result
        dx_e = arith.SubFOp(ix1_f, ix).result
        dx_w = arith.SubFOp(ix, ix0_f).result
        dy_s = arith.SubFOp(iy1_f, iy).result
        dy_n = arith.SubFOp(iy, iy0_f).result
        dz_b = arith.SubFOp(iz1_f, iz).result
        dz_t = arith.SubFOp(iz, iz0_f).result

        neg_one = _fconst(fty, -1.0)
        pos_one = _fconst(fty, 1.0)
        corners = []
        for cz64, wz, sz_sgn in ((iz0, dz_b, neg_one), (iz1, dz_t, pos_one)):
            for cy64, wy, sy_sgn in (
                (iy0, dy_s, neg_one),
                (iy1, dy_n, pos_one),
            ):
                wzy = arith.MulFOp(wz, wy).result
                for cx64, wx, sx_sgn in (
                    (ix0, dx_e, neg_one),
                    (ix1, dx_w, pos_one),
                ):
                    weight = arith.MulFOp(wzy, wx).result
                    dw_dx = arith.MulFOp(sx_sgn, wzy).result
                    dw_dy = arith.MulFOp(
                        sy_sgn, arith.MulFOp(wz, wx).result
                    ).result
                    dw_dz = arith.MulFOp(
                        sz_sgn, arith.MulFOp(wy, wx).result
                    ).result
                    corners.append(
                        (cz64, cy64, cx64, weight, dw_dx, dw_dy, dw_dz)
                    )

        c_init = (
            [
                outer_state[0],
                _fconst(fty, 0.0),
                _fconst(fty, 0.0),
                _fconst(fty, 0.0),
            ]
            if need_input
            else [_fconst(fty, 0.0), _fconst(fty, 0.0), _fconst(fty, 0.0)]
        )

        def chan_body(c_loop, c_state):
            (c_idx,) = c_loop
            gval = tensor.ExtractOp(
                go_w, [n_idx, c_idx, d_idx, h_idx, w_idx]
            ).result
            if need_input:
                gi_cur, gix_acc, giy_acc, giz_acc = c_state
            else:
                gix_acc, giy_acc, giz_acc = c_state
            for cz64, cy64, cx64, weight, dw_dx, dw_dy, dw_dz in corners:
                coords = [(cz64, id_sz), (cy64, ih), (cx64, iw)]
                if need_input:
                    gi_cur = _add_grad_if_in_bounds(
                        gi_cur,
                        [n_idx, c_idx],
                        coords,
                        arith.MulFOp(gval, weight).result,
                    )
                val = _sample_if_in_bounds(inp_w, [n_idx, c_idx], coords, fty)
                vg = arith.MulFOp(val, gval).result
                gix_acc = arith.AddFOp(
                    gix_acc, arith.MulFOp(vg, dw_dx).result
                ).result
                giy_acc = arith.AddFOp(
                    giy_acc, arith.MulFOp(vg, dw_dy).result
                ).result
                giz_acc = arith.AddFOp(
                    giz_acc, arith.MulFOp(vg, dw_dz).result
                ).result
            return (
                [gi_cur, gix_acc, giy_acc, giz_acc]
                if need_input
                else [gix_acc, giy_acc, giz_acc]
            )

        c_res = _loops([(zero, _index(c_sz), one)], c_init, chan_body)
        if need_input:
            gi_next, gix_tot, giy_tot, giz_tot = c_res
            gg_cur = outer_state[1]
        else:
            gix_tot, giy_tot, giz_tot = c_res
            gg_cur = outer_state[0]
        gg_cur = tensor.InsertOp(
            arith.MulFOp(gix_tot, gmx).result,
            gg_cur,
            [n_idx, d_idx, h_idx, w_idx, zero],
        ).result
        gg_cur = tensor.InsertOp(
            arith.MulFOp(giy_tot, gmy).result,
            gg_cur,
            [n_idx, d_idx, h_idx, w_idx, one],
        ).result
        gg_cur = tensor.InsertOp(
            arith.MulFOp(giz_tot, gmz).result,
            gg_cur,
            [n_idx, d_idx, h_idx, w_idx, two],
        ).result
        return [gi_next, gg_cur] if need_input else [gg_cur]

    res = _loops(
        [
            (zero, _index(n_sz), one),
            (zero, _index(od), one),
            (zero, _index(oh), one),
            (zero, _index(ow), one),
        ],
        init_states,
        outer_body,
    )
    if need_input:
        gi_w, gg_w = res
        return (
            _cast_tensor(gi_w, in_shape, fty, dtype),
            _cast_tensor(gg_w, grid_shape, fty, grid_dtype),
        )
    return None, _cast_tensor(res[0], grid_shape, fty, grid_dtype)
