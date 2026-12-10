# ===- _linalg_ext.py ---------------------------------------------------------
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
# ===----------------------------------------------------------------------===
#
# Pure-MLIR lowerings for batched real & complex Cholesky, LU, Householder QR,
# data-dependent unique operators, and CPU non-uniform distributions.
#
# ===----------------------------------------------------------------------===

import math as pymath

import buddy_mlir.ir as ir
from buddy_mlir.dialects import (
    arith,
    bufferization,
    linalg,
    memref,
    scf,
    tensor,
)
from buddy_mlir.dialects import complex as complex_dialect
from buddy_mlir.dialects import math as math_dialect

from ..graph.graph import TensorDType
from .utils import (
    _argument,
    _index,
    _integer_sign_cast,
    _loops,
    mlir_element_type_get,
)


def _is_complex(elem_type) -> bool:
    return isinstance(elem_type, ir.ComplexType)


def _real_elem(elem_type):
    return elem_type.element_type if _is_complex(elem_type) else elem_type


def _fconst(ftype, val: float):
    return arith.ConstantOp(ftype, ir.FloatAttr.get(ftype, float(val))).result


def _s_zero(elem_type):
    r = _real_elem(elem_type)
    z = _fconst(r, 0.0)
    return (
        complex_dialect.CreateOp(elem_type, z, z).result
        if _is_complex(elem_type)
        else z
    )


def _s_one(elem_type):
    r = _real_elem(elem_type)
    o = _fconst(r, 1.0)
    if _is_complex(elem_type):
        return complex_dialect.CreateOp(elem_type, o, _fconst(r, 0.0)).result
    return o


def _s_from_real(elem_type, rval):
    if _is_complex(elem_type):
        z = _fconst(elem_type.element_type, 0.0)
        return complex_dialect.CreateOp(elem_type, rval, z).result
    return rval


def _s_re(elem_type, val):
    return complex_dialect.ReOp(val).result if _is_complex(elem_type) else val


def _s_im(elem_type, val):
    if _is_complex(elem_type):
        return complex_dialect.ImOp(val).result
    return _fconst(elem_type, 0.0)


def _s_conj(elem_type, val):
    if not _is_complex(elem_type):
        return val
    re = complex_dialect.ReOp(val).result
    im = arith.NegFOp(complex_dialect.ImOp(val).result).result
    return complex_dialect.CreateOp(elem_type, re, im).result


def _s_add(elem_type, a, b):
    if not _is_complex(elem_type):
        return arith.AddFOp(a, b).result
    re = arith.AddFOp(
        complex_dialect.ReOp(a).result, complex_dialect.ReOp(b).result
    ).result
    im = arith.AddFOp(
        complex_dialect.ImOp(a).result, complex_dialect.ImOp(b).result
    ).result
    return complex_dialect.CreateOp(elem_type, re, im).result


def _s_sub(elem_type, a, b):
    if not _is_complex(elem_type):
        return arith.SubFOp(a, b).result
    re = arith.SubFOp(
        complex_dialect.ReOp(a).result, complex_dialect.ReOp(b).result
    ).result
    im = arith.SubFOp(
        complex_dialect.ImOp(a).result, complex_dialect.ImOp(b).result
    ).result
    return complex_dialect.CreateOp(elem_type, re, im).result


def _s_mul(elem_type, a, b):
    if not _is_complex(elem_type):
        return arith.MulFOp(a, b).result
    ar, ai = complex_dialect.ReOp(a).result, complex_dialect.ImOp(a).result
    br, bi = complex_dialect.ReOp(b).result, complex_dialect.ImOp(b).result
    re = arith.SubFOp(
        arith.MulFOp(ar, br).result, arith.MulFOp(ai, bi).result
    ).result
    im = arith.AddFOp(
        arith.MulFOp(ar, bi).result, arith.MulFOp(ai, br).result
    ).result
    return complex_dialect.CreateOp(elem_type, re, im).result


def _s_div(elem_type, a, b):
    if not _is_complex(elem_type):
        return arith.DivFOp(a, b).result
    ar, ai = complex_dialect.ReOp(a).result, complex_dialect.ImOp(a).result
    br, bi = complex_dialect.ReOp(b).result, complex_dialect.ImOp(b).result
    denom = arith.AddFOp(
        arith.MulFOp(br, br).result, arith.MulFOp(bi, bi).result
    ).result
    re = arith.DivFOp(
        arith.AddFOp(
            arith.MulFOp(ar, br).result, arith.MulFOp(ai, bi).result
        ).result,
        denom,
    ).result
    im = arith.DivFOp(
        arith.SubFOp(
            arith.MulFOp(ai, br).result, arith.MulFOp(ar, bi).result
        ).result,
        denom,
    ).result
    return complex_dialect.CreateOp(elem_type, re, im).result


def _s_abs2(elem_type, val):
    if not _is_complex(elem_type):
        return arith.MulFOp(val, val).result
    re = complex_dialect.ReOp(val).result
    im = complex_dialect.ImOp(val).result
    return arith.AddFOp(
        arith.MulFOp(re, re).result, arith.MulFOp(im, im).result
    ).result


def _batch_indices(b_iv, batch_shape):
    if not batch_shape:
        return []
    coords = []
    rem = b_iv
    for extent in reversed(batch_shape):
        d = _index(extent)
        coords.append(arith.RemUIOp(rem, d).result)
        rem = arith.DivUIOp(rem, d).result
    coords.reverse()
    return coords


def _copy_tensor_to_alloc(tensor_val):
    ttype = ir.RankedTensorType(tensor_val.type)
    shape = [int(d) for d in ttype.shape]
    elem = ttype.element_type
    mtype = ir.MemRefType.get(shape, elem)
    src = bufferization.ToBufferOp(mtype, tensor_val).result
    dst = memref.AllocOp(mtype, [], []).result
    if 0 not in shape:
        memref.CopyOp(src, dst)
    return dst


# ===----------------------------------------------------------------------===
# Batched Real & Complex Householder QR (geqrf, householder_product, ormqr, qr)
# ===----------------------------------------------------------------------===


def _geqrf_buffers(a_tensor):
    ttype = ir.RankedTensorType(a_tensor.type)
    shape = [int(d) for d in ttype.shape]
    elem = ttype.element_type
    rtype = _real_elem(elem)
    if len(shape) < 2 or any(d < 0 for d in shape):
        raise ValueError(
            "geqrf requires statically shaped matrices of rank >= 2"
        )
    if not (isinstance(elem, ir.FloatType) or _is_complex(elem)):
        raise NotImplementedError("geqrf requires floating or complex tensors")

    batch_shape = shape[:-2]
    m, n = shape[-2], shape[-1]
    k_max = min(m, n)
    tau_shape = [*batch_shape, k_max]
    batch_total = pymath.prod(batch_shape)

    a_mem = _copy_tensor_to_alloc(a_tensor)
    tau_mem = memref.AllocOp(ir.MemRefType.get(tau_shape, elem), [], []).result
    if batch_total == 0 or k_max == 0:
        return a_mem, tau_mem, shape, tau_shape, elem

    c0, c1 = _index(0), _index(1)
    m_idx, n_idx, k_idx = _index(m), _index(n), _index(k_max)
    r_zero = _fconst(rtype, 0.0)
    s_zero = _s_zero(elem)

    b_loop = scf.ForOp(c0, _index(batch_total), c1)
    with ir.InsertionPoint(b_loop.body):
        b_iv = b_loop.induction_variable
        b_coords = _batch_indices(b_iv, batch_shape)

        k_loop = scf.ForOp(c0, k_idx, c1)
        with ir.InsertionPoint(k_loop.body):
            k = k_loop.induction_variable
            kp1 = arith.AddIOp(k, c1).result

            alpha = memref.LoadOp(a_mem, [*b_coords, k, k]).result
            alphr = _s_re(elem, alpha)
            alphi = _s_im(elem, alpha)

            norm_loop = scf.ForOp(kp1, m_idx, c1, [r_zero])
            with ir.InsertionPoint(norm_loop.body):
                i = norm_loop.induction_variable
                acc = norm_loop.inner_iter_args[0]
                xi = memref.LoadOp(a_mem, [*b_coords, i, k]).result
                scf.YieldOp([arith.AddFOp(acc, _s_abs2(elem, xi)).result])
            xnorm2 = norm_loop.result

            no_tail = arith.CmpFOp(
                arith.CmpFPredicate.OEQ, xnorm2, r_zero
            ).result
            if _is_complex(elem):
                alphi_zero = arith.CmpFOp(
                    arith.CmpFPredicate.OEQ, alphi, r_zero
                ).result
                trivial = arith.AndIOp(no_tail, alphi_zero).result
            else:
                trivial = no_tail

            if_op = scf.IfOp(trivial, has_else=True)
            with ir.InsertionPoint(if_op.then_block):
                memref.StoreOp(s_zero, tau_mem, [*b_coords, k])
                scf.YieldOp([])
            with ir.InsertionPoint(if_op.else_block):
                alpha_norm2 = _s_abs2(elem, alpha)
                total_norm = math_dialect.SqrtOp(
                    arith.AddFOp(alpha_norm2, xnorm2).result
                ).result
                neg_norm = arith.NegFOp(total_norm).result
                non_neg = arith.CmpFOp(
                    arith.CmpFPredicate.OGE, alphr, r_zero
                ).result
                beta = arith.SelectOp(non_neg, neg_norm, total_norm).result
                beta_s = _s_from_real(elem, beta)

                tau_re = arith.DivFOp(
                    arith.SubFOp(beta, alphr).result, beta
                ).result
                if _is_complex(elem):
                    tau_im = arith.DivFOp(
                        arith.NegFOp(alphi).result, beta
                    ).result
                    tau_k = complex_dialect.CreateOp(
                        elem, tau_re, tau_im
                    ).result
                else:
                    tau_k = tau_re
                memref.StoreOp(tau_k, tau_mem, [*b_coords, k])

                denom = _s_sub(elem, alpha, beta_s)
                scale_loop = scf.ForOp(kp1, m_idx, c1)
                with ir.InsertionPoint(scale_loop.body):
                    i = scale_loop.induction_variable
                    xi = memref.LoadOp(a_mem, [*b_coords, i, k]).result
                    memref.StoreOp(
                        _s_div(elem, xi, denom), a_mem, [*b_coords, i, k]
                    )
                    scf.YieldOp([])

                memref.StoreOp(beta_s, a_mem, [*b_coords, k, k])

                tau_conj = _s_conj(elem, tau_k)
                j_loop = scf.ForOp(kp1, n_idx, c1)
                with ir.InsertionPoint(j_loop.body):
                    j = j_loop.induction_variable
                    akj = memref.LoadOp(a_mem, [*b_coords, k, j]).result
                    dot_loop = scf.ForOp(kp1, m_idx, c1, [akj])
                    with ir.InsertionPoint(dot_loop.body):
                        i = dot_loop.induction_variable
                        d_acc = dot_loop.inner_iter_args[0]
                        vik = memref.LoadOp(a_mem, [*b_coords, i, k]).result
                        aij = memref.LoadOp(a_mem, [*b_coords, i, j]).result
                        prod = _s_mul(elem, _s_conj(elem, vik), aij)
                        scf.YieldOp([_s_add(elem, d_acc, prod)])
                    w = _s_mul(elem, tau_conj, dot_loop.result)
                    memref.StoreOp(
                        _s_sub(elem, akj, w), a_mem, [*b_coords, k, j]
                    )
                    upd_loop = scf.ForOp(kp1, m_idx, c1)
                    with ir.InsertionPoint(upd_loop.body):
                        i = upd_loop.induction_variable
                        vik = memref.LoadOp(a_mem, [*b_coords, i, k]).result
                        aij = memref.LoadOp(a_mem, [*b_coords, i, j]).result
                        memref.StoreOp(
                            _s_sub(elem, aij, _s_mul(elem, w, vik)),
                            a_mem,
                            [*b_coords, i, j],
                        )
                        scf.YieldOp([])
                    scf.YieldOp([])
                scf.YieldOp([])
            scf.YieldOp([])
        scf.YieldOp([])

    return a_mem, tau_mem, shape, tau_shape, elem


def _apply_householder_ormqr(
    a_mem,
    tau_mem,
    c_mem,
    batch_shape,
    k_max: int,
    m_c: int,
    n_c: int,
    elem,
    *,
    left: bool,
    transpose: bool,
):
    batch_total = pymath.prod(batch_shape)
    if batch_total == 0 or k_max == 0 or m_c == 0 or n_c == 0:
        return
    c0, c1 = _index(0), _index(1)
    k_idx = _index(k_max)
    km1 = _index(k_max - 1)
    mc_idx, nc_idx = _index(m_c), _index(n_c)
    forward = (left and transpose) or ((not left) and (not transpose))

    b_loop = scf.ForOp(c0, _index(batch_total), c1)
    with ir.InsertionPoint(b_loop.body):
        b_iv = b_loop.induction_variable
        b_coords = _batch_indices(b_iv, batch_shape)

        step_loop = scf.ForOp(c0, k_idx, c1)
        with ir.InsertionPoint(step_loop.body):
            step = step_loop.induction_variable
            k = step if forward else arith.SubIOp(km1, step).result
            kp1 = arith.AddIOp(k, c1).result
            tk_raw = memref.LoadOp(tau_mem, [*b_coords, k]).result
            tk = _s_conj(elem, tk_raw) if transpose else tk_raw

            if left:
                j_loop = scf.ForOp(c0, nc_idx, c1)
                with ir.InsertionPoint(j_loop.body):
                    j = j_loop.induction_variable
                    ckj = memref.LoadOp(c_mem, [*b_coords, k, j]).result
                    dot_loop = scf.ForOp(kp1, mc_idx, c1, [ckj])
                    with ir.InsertionPoint(dot_loop.body):
                        i = dot_loop.induction_variable
                        acc = dot_loop.inner_iter_args[0]
                        vik = memref.LoadOp(a_mem, [*b_coords, i, k]).result
                        cij = memref.LoadOp(c_mem, [*b_coords, i, j]).result
                        prod = _s_mul(elem, _s_conj(elem, vik), cij)
                        scf.YieldOp([_s_add(elem, acc, prod)])
                    w = _s_mul(elem, tk, dot_loop.result)
                    memref.StoreOp(
                        _s_sub(elem, ckj, w), c_mem, [*b_coords, k, j]
                    )
                    upd_loop = scf.ForOp(kp1, mc_idx, c1)
                    with ir.InsertionPoint(upd_loop.body):
                        i = upd_loop.induction_variable
                        vik = memref.LoadOp(a_mem, [*b_coords, i, k]).result
                        cij = memref.LoadOp(c_mem, [*b_coords, i, j]).result
                        memref.StoreOp(
                            _s_sub(elem, cij, _s_mul(elem, w, vik)),
                            c_mem,
                            [*b_coords, i, j],
                        )
                        scf.YieldOp([])
                    scf.YieldOp([])
            else:
                i_loop = scf.ForOp(c0, mc_idx, c1)
                with ir.InsertionPoint(i_loop.body):
                    i = i_loop.induction_variable
                    cik = memref.LoadOp(c_mem, [*b_coords, i, k]).result
                    dot_loop = scf.ForOp(kp1, nc_idx, c1, [cik])
                    with ir.InsertionPoint(dot_loop.body):
                        j = dot_loop.induction_variable
                        acc = dot_loop.inner_iter_args[0]
                        vjk = memref.LoadOp(a_mem, [*b_coords, j, k]).result
                        cij = memref.LoadOp(c_mem, [*b_coords, i, j]).result
                        prod = _s_mul(elem, cij, vjk)
                        scf.YieldOp([_s_add(elem, acc, prod)])
                    w = _s_mul(elem, tk, dot_loop.result)
                    memref.StoreOp(
                        _s_sub(elem, cik, w), c_mem, [*b_coords, i, k]
                    )
                    upd_loop = scf.ForOp(kp1, nc_idx, c1)
                    with ir.InsertionPoint(upd_loop.body):
                        j = upd_loop.induction_variable
                        vjk = memref.LoadOp(a_mem, [*b_coords, j, k]).result
                        cij = memref.LoadOp(c_mem, [*b_coords, i, j]).result
                        memref.StoreOp(
                            _s_sub(
                                elem,
                                cij,
                                _s_mul(elem, w, _s_conj(elem, vjk)),
                            ),
                            c_mem,
                            [*b_coords, i, j],
                        )
                        scf.YieldOp([])
                    scf.YieldOp([])
            scf.YieldOp([])
        scf.YieldOp([])


def _init_identity_memref(shape, elem):
    mtype = ir.MemRefType.get(shape, elem)
    q_mem = memref.AllocOp(mtype, [], []).result
    if 0 in shape:
        return q_mem
    s_zero = _s_zero(elem)
    s_one = _s_one(elem)
    linalg.fill(s_zero, outs=[q_mem])
    batch_shape = shape[:-2]
    diag_len = min(shape[-2], shape[-1])
    c0, c1 = _index(0), _index(1)
    b_loop = scf.ForOp(c0, _index(pymath.prod(batch_shape)), c1)
    with ir.InsertionPoint(b_loop.body):
        b_coords = _batch_indices(b_loop.induction_variable, batch_shape)
        d_loop = scf.ForOp(c0, _index(diag_len), c1)
        with ir.InsertionPoint(d_loop.body):
            d = d_loop.induction_variable
            memref.StoreOp(s_one, q_mem, [*b_coords, d, d])
            scf.YieldOp([])
        scf.YieldOp([])
    return q_mem


def geqrf_op(node, symbol_table):
    a_tensor = symbol_table[(str(node.args[0]), 0)]
    a_mem, tau_mem, a_shape, tau_shape, elem = _geqrf_buffers(a_tensor)
    return (
        bufferization.ToTensorOp(
            ir.RankedTensorType.get(a_shape, elem), a_mem, restrict=True
        ).result,
        bufferization.ToTensorOp(
            ir.RankedTensorType.get(tau_shape, elem), tau_mem, restrict=True
        ).result,
    )


def linalg_householder_product_op(node, symbol_table):
    a_tensor = symbol_table[(str(node.args[0]), 0)]
    tau_tensor = symbol_table[(str(node.args[1]), 0)]
    a_type = ir.RankedTensorType(a_tensor.type)
    tau_type = ir.RankedTensorType(tau_tensor.type)
    a_shape = [int(d) for d in a_type.shape]
    tau_shape = [int(d) for d in tau_type.shape]
    elem = a_type.element_type

    batch_shape = a_shape[:-2]
    m, n = a_shape[-2], a_shape[-1]
    k_max = tau_shape[-1]

    a_mem = bufferization.ToBufferOp(
        ir.MemRefType.get(a_shape, elem), a_tensor
    ).result
    tau_mem = bufferization.ToBufferOp(
        ir.MemRefType.get(tau_shape, elem), tau_tensor
    ).result
    q_mem = _init_identity_memref(a_shape, elem)
    _apply_householder_ormqr(
        a_mem,
        tau_mem,
        q_mem,
        batch_shape,
        k_max,
        m,
        n,
        elem,
        left=True,
        transpose=False,
    )
    return bufferization.ToTensorOp(a_type, q_mem, restrict=True).result


def ormqr_op(node, symbol_table):
    a_tensor = symbol_table[(str(node.args[0]), 0)]
    tau_tensor = symbol_table[(str(node.args[1]), 0)]
    c_tensor = symbol_table[(str(node.args[2]), 0)]
    left = bool(_argument(node, 3, "left", True))
    transpose = bool(_argument(node, 4, "transpose", False))

    a_type = ir.RankedTensorType(a_tensor.type)
    tau_type = ir.RankedTensorType(tau_tensor.type)
    c_type = ir.RankedTensorType(c_tensor.type)
    a_shape = [int(d) for d in a_type.shape]
    tau_shape = [int(d) for d in tau_type.shape]
    c_shape = [int(d) for d in c_type.shape]
    elem = c_type.element_type

    batch_shape = c_shape[:-2]
    m_c, n_c = c_shape[-2], c_shape[-1]
    k_max = tau_shape[-1]

    a_mem = bufferization.ToBufferOp(
        ir.MemRefType.get(a_shape, elem), a_tensor
    ).result
    tau_mem = bufferization.ToBufferOp(
        ir.MemRefType.get(tau_shape, elem), tau_tensor
    ).result
    c_mem = _copy_tensor_to_alloc(c_tensor)
    _apply_householder_ormqr(
        a_mem,
        tau_mem,
        c_mem,
        batch_shape,
        k_max,
        m_c,
        n_c,
        elem,
        left=left,
        transpose=transpose,
    )
    return bufferization.ToTensorOp(c_type, c_mem, restrict=True).result


def linalg_qr_op(node, symbol_table):
    a_tensor = symbol_table[(str(node.args[0]), 0)]
    mode = str(_argument(node, 1, "mode", "reduced"))
    if mode not in ("reduced", "complete", "r"):
        raise ValueError(f"Unsupported linalg_qr mode: {mode!r}")

    a_mem, tau_mem, a_shape, tau_shape, elem = _geqrf_buffers(a_tensor)
    batch_shape = a_shape[:-2]
    m, n = a_shape[-2], a_shape[-1]
    k_max = tau_shape[-1]
    r_rows = m if mode == "complete" else k_max
    r_shape = [*batch_shape, r_rows, n]

    r_mem = memref.AllocOp(ir.MemRefType.get(r_shape, elem), [], []).result
    if 0 not in r_shape:
        s_zero = _s_zero(elem)
        c0, c1 = _index(0), _index(1)
        b_loop = scf.ForOp(c0, _index(pymath.prod(batch_shape)), c1)
        with ir.InsertionPoint(b_loop.body):
            b_coords = _batch_indices(b_loop.induction_variable, batch_shape)
            i_loop = scf.ForOp(c0, _index(r_rows), c1)
            with ir.InsertionPoint(i_loop.body):
                i = i_loop.induction_variable
                j_loop = scf.ForOp(c0, _index(n), c1)
                with ir.InsertionPoint(j_loop.body):
                    j = j_loop.induction_variable
                    v = memref.LoadOp(a_mem, [*b_coords, i, j]).result
                    upper = arith.CmpIOp(arith.CmpIPredicate.uge, j, i).result
                    memref.StoreOp(
                        arith.SelectOp(upper, v, s_zero).result,
                        r_mem,
                        [*b_coords, i, j],
                    )
                    scf.YieldOp([])
                scf.YieldOp([])
            scf.YieldOp([])

    r_tensor = bufferization.ToTensorOp(
        ir.RankedTensorType.get(r_shape, elem), r_mem, restrict=True
    ).result

    if mode == "r":
        q_tensor = tensor.EmptyOp([0], elem).result
        return q_tensor, r_tensor

    q_cols = m if mode == "complete" else k_max
    q_shape = [*batch_shape, m, q_cols]
    q_mem = _init_identity_memref(q_shape, elem)
    _apply_householder_ormqr(
        a_mem,
        tau_mem,
        q_mem,
        batch_shape,
        k_max,
        m,
        q_cols,
        elem,
        left=True,
        transpose=False,
    )
    q_tensor = bufferization.ToTensorOp(
        ir.RankedTensorType.get(q_shape, elem), q_mem, restrict=True
    ).result
    return q_tensor, r_tensor


# ===----------------------------------------------------------------------===
# Batched Real & Complex Cholesky and Triangular Solve Extensions
# ===----------------------------------------------------------------------===


def _triangular_solve_batched(
    a_tensor,
    b_tensor,
    *,
    upper: bool,
    transpose: bool,
    adjoint_flag: bool,
    unitriangular: bool,
):
    a_type = ir.RankedTensorType(a_tensor.type)
    b_type = ir.RankedTensorType(b_tensor.type)
    a_shape = [int(d) for d in a_type.shape]
    b_shape = [int(d) for d in b_type.shape]
    elem = b_type.element_type

    batch_shape = a_shape[:-2]
    n = a_shape[-1]
    m = b_shape[-1]
    out_mem = memref.AllocOp(ir.MemRefType.get(b_shape, elem), [], []).result
    if 0 in b_shape:
        return bufferization.ToTensorOp(b_type, out_mem, restrict=True).result

    a_mem = bufferization.ToBufferOp(
        ir.MemRefType.get(a_shape, elem), a_tensor
    ).result
    b_mem = bufferization.ToBufferOp(
        ir.MemRefType.get(b_shape, elem), b_tensor
    ).result

    s_zero = _s_zero(elem)
    linalg.fill(s_zero, outs=[out_mem])
    c0, c1 = _index(0), _index(1)
    n_idx, m_idx = _index(n), _index(m)
    nm1 = _index(n - 1)
    solve_upper = (not upper) if (transpose or adjoint_flag) else upper

    def _load_a(b_coords, row, col):
        if transpose or adjoint_flag:
            val = memref.LoadOp(a_mem, [*b_coords, col, row]).result
            return _s_conj(elem, val) if adjoint_flag else val
        return memref.LoadOp(a_mem, [*b_coords, row, col]).result

    b_loop = scf.ForOp(c0, _index(pymath.prod(batch_shape)), c1)
    with ir.InsertionPoint(b_loop.body):
        b_coords = _batch_indices(b_loop.induction_variable, batch_shape)
        col_loop = scf.ForOp(c0, m_idx, c1)
        with ir.InsertionPoint(col_loop.body):
            col = col_loop.induction_variable
            step_loop = scf.ForOp(c0, n_idx, c1)
            with ir.InsertionPoint(step_loop.body):
                step = step_loop.induction_variable
                row = arith.SubIOp(nm1, step).result if solve_upper else step
                k_lb = arith.AddIOp(row, c1).result if solve_upper else c0
                k_ub = n_idx if solve_upper else row

                k_loop = scf.ForOp(k_lb, k_ub, c1, [s_zero])
                with ir.InsertionPoint(k_loop.body):
                    k = k_loop.induction_variable
                    acc = k_loop.inner_iter_args[0]
                    aik = _load_a(b_coords, row, k)
                    xkj = memref.LoadOp(out_mem, [*b_coords, k, col]).result
                    scf.YieldOp([_s_add(elem, acc, _s_mul(elem, aik, xkj))])

                rhs = memref.LoadOp(b_mem, [*b_coords, row, col]).result
                num = _s_sub(elem, rhs, k_loop.result)
                if not unitriangular:
                    num = _s_div(elem, num, _load_a(b_coords, row, row))
                memref.StoreOp(num, out_mem, [*b_coords, row, col])
                scf.YieldOp([])
            scf.YieldOp([])
        scf.YieldOp([])

    return bufferization.ToTensorOp(b_type, out_mem, restrict=True).result


def _cholesky_batched(input_tensor, upper: bool):
    ttype = ir.RankedTensorType(input_tensor.type)
    shape = [int(d) for d in ttype.shape]
    elem = ttype.element_type
    rtype = _real_elem(elem)
    if len(shape) < 2 or shape[-1] != shape[-2]:
        raise ValueError("cholesky requires square matrices of rank >= 2")

    batch_shape = shape[:-2]
    n = shape[-1]
    mtype = ir.MemRefType.get(shape, elem)
    i32 = ir.IntegerType.get_signless(32)
    info_type = ir.RankedTensorType.get(batch_shape, i32)
    info_mtype = ir.MemRefType.get(batch_shape, i32)
    lower_mem = memref.AllocOp(mtype, [], []).result
    info_mem = memref.AllocOp(info_mtype, [], []).result
    c0_i32 = arith.ConstantOp(i32, ir.IntegerAttr.get(i32, 0)).result
    linalg.fill(c0_i32, outs=[info_mem])
    if 0 in shape:
        return (
            bufferization.ToTensorOp(ttype, lower_mem, restrict=True).result,
            bufferization.ToTensorOp(info_type, info_mem, restrict=True).result,
        )

    in_mem = bufferization.ToBufferOp(mtype, input_tensor).result
    s_zero = _s_zero(elem)
    r_zero = _fconst(rtype, 0.0)
    r_one = _fconst(rtype, 1.0)
    linalg.fill(s_zero, outs=[lower_mem])

    c0, c1 = _index(0), _index(1)
    n_idx = _index(n)

    b_loop = scf.ForOp(c0, _index(pymath.prod(batch_shape)), c1)
    with ir.InsertionPoint(b_loop.body):
        b_coords = _batch_indices(b_loop.induction_variable, batch_shape)
        i_loop = scf.ForOp(c0, n_idx, c1)
        with ir.InsertionPoint(i_loop.body):
            i = i_loop.induction_variable
            j_ub = arith.AddIOp(i, c1).result
            j_loop = scf.ForOp(c0, j_ub, c1)
            with ir.InsertionPoint(j_loop.body):
                j = j_loop.induction_variable
                k_loop = scf.ForOp(c0, j, c1, [s_zero])
                with ir.InsertionPoint(k_loop.body):
                    k = k_loop.induction_variable
                    acc = k_loop.inner_iter_args[0]
                    lik = memref.LoadOp(lower_mem, [*b_coords, i, k]).result
                    ljk = memref.LoadOp(lower_mem, [*b_coords, j, k]).result
                    prod = _s_mul(elem, lik, _s_conj(elem, ljk))
                    scf.YieldOp([_s_add(elem, acc, prod)])

                if upper:
                    aji = memref.LoadOp(in_mem, [*b_coords, j, i]).result
                    aij = _s_conj(elem, aji)
                else:
                    aij = memref.LoadOp(in_mem, [*b_coords, i, j]).result
                diff = _s_sub(elem, aij, k_loop.result)
                is_diag = arith.CmpIOp(arith.CmpIPredicate.eq, i, j).result
                re_diff = _s_re(elem, diff)
                pos_diag = arith.CmpFOp(
                    arith.CmpFPredicate.OGT, re_diff, r_zero
                ).result
                bad_diag = arith.AndIOp(
                    is_diag,
                    arith.XOrIOp(
                        pos_diag,
                        arith.ConstantOp(
                            ir.IntegerType.get_signless(1),
                            ir.BoolAttr.get(True),
                        ).result,
                    ).result,
                ).result
                bad_if = scf.IfOp(bad_diag, has_else=False)
                with ir.InsertionPoint(bad_if.then_block):
                    cur_info = memref.LoadOp(info_mem, b_coords).result
                    first_err = arith.CmpIOp(
                        arith.CmpIPredicate.eq, cur_info, c0_i32
                    ).result
                    jp1 = arith.IndexCastOp(
                        i32, arith.AddIOp(j, c1).result
                    ).result
                    memref.StoreOp(
                        arith.SelectOp(first_err, jp1, cur_info).result,
                        info_mem,
                        b_coords,
                    )
                    scf.YieldOp([])
                safe_re = arith.SelectOp(pos_diag, re_diff, r_one).result
                diag_real = arith.SelectOp(
                    pos_diag,
                    math_dialect.SqrtOp(safe_re).result,
                    r_zero,
                ).result
                diag_val = _s_from_real(elem, diag_real)
                ljj = memref.LoadOp(lower_mem, [*b_coords, j, j]).result
                ljj_safe = arith.SelectOp(
                    arith.CmpFOp(
                        arith.CmpFPredicate.ONE, _s_re(elem, ljj), r_zero
                    ).result,
                    ljj,
                    _s_from_real(elem, r_one),
                ).result
                off_val = _s_div(elem, diff, ljj_safe)
                memref.StoreOp(
                    arith.SelectOp(is_diag, diag_val, off_val).result,
                    lower_mem,
                    [*b_coords, i, j],
                )
                scf.YieldOp([])
            scf.YieldOp([])
        scf.YieldOp([])

    info_tensor = bufferization.ToTensorOp(
        info_type, info_mem, restrict=True
    ).result
    if not upper:
        return (
            bufferization.ToTensorOp(ttype, lower_mem, restrict=True).result,
            info_tensor,
        )

    upper_mem = memref.AllocOp(mtype, [], []).result
    b2_loop = scf.ForOp(c0, _index(pymath.prod(batch_shape)), c1)
    with ir.InsertionPoint(b2_loop.body):
        b_coords = _batch_indices(b2_loop.induction_variable, batch_shape)
        i2_loop = scf.ForOp(c0, n_idx, c1)
        with ir.InsertionPoint(i2_loop.body):
            i2 = i2_loop.induction_variable
            j2_loop = scf.ForOp(c0, n_idx, c1)
            with ir.InsertionPoint(j2_loop.body):
                j2 = j2_loop.induction_variable
                v = memref.LoadOp(lower_mem, [*b_coords, j2, i2]).result
                memref.StoreOp(_s_conj(elem, v), upper_mem, [*b_coords, i2, j2])
                scf.YieldOp([])
            scf.YieldOp([])
        scf.YieldOp([])

    return (
        bufferization.ToTensorOp(ttype, upper_mem, restrict=True).result,
        info_tensor,
    )


def cholesky_ext_op(node, symbol_table):
    input_tensor = symbol_table[(str(node.args[0]), 0)]
    upper = bool(_argument(node, 1, "upper", False))
    factor, _ = _cholesky_batched(input_tensor, upper)
    return factor


def linalg_cholesky_ex_ext_op(node, symbol_table):
    input_tensor = symbol_table[(str(node.args[0]), 0)]
    upper = bool(_argument(node, 1, "upper", False))
    return _cholesky_batched(input_tensor, upper)


def cholesky_solve_ext_op(node, symbol_table):
    b_tensor = symbol_table[(str(node.args[0]), 0)]
    chol_tensor = symbol_table[(str(node.args[1]), 0)]
    upper = bool(_argument(node, 2, "upper", False))
    if upper:
        y = _triangular_solve_batched(
            chol_tensor,
            b_tensor,
            upper=True,
            transpose=False,
            adjoint_flag=True,
            unitriangular=False,
        )
        return _triangular_solve_batched(
            chol_tensor,
            y,
            upper=True,
            transpose=False,
            adjoint_flag=False,
            unitriangular=False,
        )
    y = _triangular_solve_batched(
        chol_tensor,
        b_tensor,
        upper=False,
        transpose=False,
        adjoint_flag=False,
        unitriangular=False,
    )
    return _triangular_solve_batched(
        chol_tensor,
        y,
        upper=False,
        transpose=False,
        adjoint_flag=True,
        unitriangular=False,
    )


def cholesky_inverse_ext_op(node, symbol_table):
    chol_tensor = symbol_table[(str(node.args[0]), 0)]
    upper = bool(_argument(node, 1, "upper", False))
    chol_type = ir.RankedTensorType(chol_tensor.type)
    shape = [int(d) for d in chol_type.shape]
    elem = chol_type.element_type
    id_mem = _init_identity_memref(shape, elem)
    id_tensor = bufferization.ToTensorOp(
        chol_type, id_mem, restrict=True
    ).result
    if upper:
        y = _triangular_solve_batched(
            chol_tensor,
            id_tensor,
            upper=True,
            transpose=False,
            adjoint_flag=True,
            unitriangular=False,
        )
        return _triangular_solve_batched(
            chol_tensor,
            y,
            upper=True,
            transpose=False,
            adjoint_flag=False,
            unitriangular=False,
        )
    y = _triangular_solve_batched(
        chol_tensor,
        id_tensor,
        upper=False,
        transpose=False,
        adjoint_flag=False,
        unitriangular=False,
    )
    return _triangular_solve_batched(
        chol_tensor,
        y,
        upper=False,
        transpose=False,
        adjoint_flag=True,
        unitriangular=False,
    )


# ===----------------------------------------------------------------------===
# Batched Real & Complex LU Factorization and Solve Extensions
# ===----------------------------------------------------------------------===


def _lu_factor_batched(a_tensor):
    ttype = ir.RankedTensorType(a_tensor.type)
    shape = [int(d) for d in ttype.shape]
    elem = ttype.element_type
    rtype = _real_elem(elem)
    if len(shape) < 2:
        raise ValueError("linalg_lu_factor_ex requires rank >= 2")

    batch_shape = shape[:-2]
    m, n = shape[-2], shape[-1]
    k_max = min(m, n)
    piv_shape = [*batch_shape, k_max]
    info_shape = list(batch_shape)
    i32 = ir.IntegerType.get_signless(32)

    lu_mem = _copy_tensor_to_alloc(a_tensor)
    piv_mem = memref.AllocOp(ir.MemRefType.get(piv_shape, i32), [], []).result
    info_mem = memref.AllocOp(ir.MemRefType.get(info_shape, i32), [], []).result

    i32_zero = arith.ConstantOp(i32, ir.IntegerAttr.get(i32, 0)).result
    if 0 not in info_shape:
        linalg.fill(i32_zero, outs=[info_mem])
    if 0 in shape or k_max == 0:
        return (
            bufferization.ToTensorOp(ttype, lu_mem, restrict=True).result,
            bufferization.ToTensorOp(
                ir.RankedTensorType.get(piv_shape, i32), piv_mem, restrict=True
            ).result,
            bufferization.ToTensorOp(
                ir.RankedTensorType.get(info_shape, i32),
                info_mem,
                restrict=True,
            ).result,
        )

    c0, c1 = _index(0), _index(1)
    m_idx, n_idx, k_idx = _index(m), _index(n), _index(k_max)
    r_zero = _fconst(rtype, 0.0)

    def _pivot_mag(val):
        if _is_complex(elem):
            return arith.AddFOp(
                math_dialect.AbsFOp(complex_dialect.ReOp(val).result).result,
                math_dialect.AbsFOp(complex_dialect.ImOp(val).result).result,
            ).result
        return math_dialect.AbsFOp(val).result

    b_loop = scf.ForOp(c0, _index(pymath.prod(batch_shape)), c1)
    with ir.InsertionPoint(b_loop.body):
        b_coords = _batch_indices(b_loop.induction_variable, batch_shape)

        k_loop = scf.ForOp(c0, k_idx, c1)
        with ir.InsertionPoint(k_loop.body):
            k = k_loop.induction_variable
            kp1 = arith.AddIOp(k, c1).result
            akk = memref.LoadOp(lu_mem, [*b_coords, k, k]).result
            init_mag = _pivot_mag(akk)

            piv_search = scf.ForOp(kp1, m_idx, c1, [k, init_mag])
            with ir.InsertionPoint(piv_search.body):
                i = piv_search.induction_variable
                best_i, best_m = piv_search.inner_iter_args
                mag = _pivot_mag(
                    memref.LoadOp(lu_mem, [*b_coords, i, k]).result
                )
                better = arith.CmpFOp(
                    arith.CmpFPredicate.OGT, mag, best_m
                ).result
                scf.YieldOp(
                    [
                        arith.SelectOp(better, i, best_i).result,
                        arith.SelectOp(better, mag, best_m).result,
                    ]
                )
            piv_row, piv_mag = piv_search.results
            piv_1b = arith.IndexCastOp(
                i32, arith.AddIOp(piv_row, c1).result
            ).result
            memref.StoreOp(piv_1b, piv_mem, [*b_coords, k])

            need_swap = arith.CmpIOp(arith.CmpIPredicate.ne, piv_row, k).result
            swap_if = scf.IfOp(need_swap, has_else=False)
            with ir.InsertionPoint(swap_if.then_block):
                j_swap = scf.ForOp(c0, n_idx, c1)
                with ir.InsertionPoint(j_swap.body):
                    j = j_swap.induction_variable
                    vk = memref.LoadOp(lu_mem, [*b_coords, k, j]).result
                    vp = memref.LoadOp(lu_mem, [*b_coords, piv_row, j]).result
                    memref.StoreOp(vp, lu_mem, [*b_coords, k, j])
                    memref.StoreOp(vk, lu_mem, [*b_coords, piv_row, j])
                    scf.YieldOp([])
                scf.YieldOp([])

            is_zero = arith.CmpFOp(
                arith.CmpFPredicate.OEQ, piv_mag, r_zero
            ).result
            elim_if = scf.IfOp(is_zero, has_else=True)
            with ir.InsertionPoint(elim_if.then_block):
                cur_info = memref.LoadOp(info_mem, b_coords).result
                unset = arith.CmpIOp(
                    arith.CmpIPredicate.eq, cur_info, i32_zero
                ).result
                k_1b = arith.IndexCastOp(i32, kp1).result
                memref.StoreOp(
                    arith.SelectOp(unset, k_1b, cur_info).result,
                    info_mem,
                    b_coords,
                )
                scf.YieldOp([])
            with ir.InsertionPoint(elim_if.else_block):
                diag = memref.LoadOp(lu_mem, [*b_coords, k, k]).result
                i_elim = scf.ForOp(kp1, m_idx, c1)
                with ir.InsertionPoint(i_elim.body):
                    i = i_elim.induction_variable
                    lik = _s_div(
                        elem,
                        memref.LoadOp(lu_mem, [*b_coords, i, k]).result,
                        diag,
                    )
                    memref.StoreOp(lik, lu_mem, [*b_coords, i, k])
                    j_elim = scf.ForOp(kp1, n_idx, c1)
                    with ir.InsertionPoint(j_elim.body):
                        j = j_elim.induction_variable
                        aij = memref.LoadOp(lu_mem, [*b_coords, i, j]).result
                        ukj = memref.LoadOp(lu_mem, [*b_coords, k, j]).result
                        memref.StoreOp(
                            _s_sub(elem, aij, _s_mul(elem, lik, ukj)),
                            lu_mem,
                            [*b_coords, i, j],
                        )
                        scf.YieldOp([])
                    scf.YieldOp([])
                scf.YieldOp([])
            scf.YieldOp([])
        scf.YieldOp([])

    return (
        bufferization.ToTensorOp(ttype, lu_mem, restrict=True).result,
        bufferization.ToTensorOp(
            ir.RankedTensorType.get(piv_shape, i32), piv_mem, restrict=True
        ).result,
        bufferization.ToTensorOp(
            ir.RankedTensorType.get(info_shape, i32), info_mem, restrict=True
        ).result,
    )


def linalg_lu_factor_ex_ext_op(node, symbol_table):
    a_tensor = symbol_table[(str(node.args[0]), 0)]
    return _lu_factor_batched(a_tensor)


def linalg_lu_solve_ext_op(node, symbol_table):
    lu_tensor = symbol_table[(str(node.args[0]), 0)]
    piv_tensor = symbol_table[(str(node.args[1]), 0)]
    b_tensor = symbol_table[(str(node.args[2]), 0)]
    left = bool(_argument(node, 3, "left", True))
    adjoint_flag = bool(_argument(node, 4, "adjoint", False))

    lu_type = ir.RankedTensorType(lu_tensor.type)
    piv_type = ir.RankedTensorType(piv_tensor.type)
    b_type = ir.RankedTensorType(b_tensor.type)
    lu_shape = [int(d) for d in lu_type.shape]
    piv_shape = [int(d) for d in piv_type.shape]
    b_shape = [int(d) for d in b_type.shape]
    elem = b_type.element_type

    if 0 in b_shape:
        return tensor.EmptyOp(b_shape, elem).result

    batch_shape = b_shape[:-2]
    n = lu_shape[-1]
    c0, c1 = _index(0), _index(1)

    def _transpose_last2(t_val, conjugate: bool):
        tt = ir.RankedTensorType(t_val.type)
        sh = [int(d) for d in tt.shape]
        out_sh = [*sh[:-2], sh[-1], sh[-2]]
        in_m = bufferization.ToBufferOp(
            ir.MemRefType.get(sh, elem), t_val
        ).result
        out_m = memref.AllocOp(ir.MemRefType.get(out_sh, elem), [], []).result
        bl = scf.ForOp(c0, _index(pymath.prod(sh[:-2])), c1)
        with ir.InsertionPoint(bl.body):
            bc = _batch_indices(bl.induction_variable, sh[:-2])
            il = scf.ForOp(c0, _index(sh[-2]), c1)
            with ir.InsertionPoint(il.body):
                iv = il.induction_variable
                jl = scf.ForOp(c0, _index(sh[-1]), c1)
                with ir.InsertionPoint(jl.body):
                    jv = jl.induction_variable
                    val = memref.LoadOp(in_m, [*bc, iv, jv]).result
                    if conjugate:
                        val = _s_conj(elem, val)
                    memref.StoreOp(val, out_m, [*bc, jv, iv])
                    scf.YieldOp([])
                scf.YieldOp([])
            scf.YieldOp([])
        return bufferization.ToTensorOp(
            ir.RankedTensorType.get(out_sh, elem), out_m, restrict=True
        ).result

    if not left:
        # X A = B <=> A^T X^T = B^T; X A^H = B <=> conj(A) X^T = B^T -> A^H X^H = B^H
        b_t = _transpose_last2(b_tensor, conjugate=adjoint_flag)
        # Solve A^T Y = b_t (when not adjoint) or A Y = b_h (when adjoint: X A^H = B <=> A X^H = B^H)
        work_adj = not adjoint_flag
        use_conj_lu = False
    else:
        b_t = b_tensor
        work_adj = adjoint_flag
        use_conj_lu = adjoint_flag

    work_type = ir.RankedTensorType(b_t.type)
    work_shape = [int(d) for d in work_type.shape]
    nrhs = work_shape[-1]

    lu_mem = bufferization.ToBufferOp(
        ir.MemRefType.get(lu_shape, elem), lu_tensor
    ).result
    piv_mem = bufferization.ToBufferOp(
        ir.MemRefType.get(piv_shape, piv_type.element_type), piv_tensor
    ).result

    def _permute_rows(src_tensor, reverse: bool):
        m = _copy_tensor_to_alloc(src_tensor)
        nm1 = _index(n - 1)
        bl = scf.ForOp(c0, _index(pymath.prod(batch_shape)), c1)
        with ir.InsertionPoint(bl.body):
            bc = _batch_indices(bl.induction_variable, batch_shape)
            kl = scf.ForOp(c0, _index(n), c1)
            with ir.InsertionPoint(kl.body):
                step = kl.induction_variable
                k = arith.SubIOp(nm1, step).result if reverse else step
                pk = memref.LoadOp(piv_mem, [*bc, k]).result
                pidx = arith.SubIOp(
                    arith.IndexCastOp(ir.IndexType.get(), pk).result, c1
                ).result
                diff = arith.CmpIOp(arith.CmpIPredicate.ne, pidx, k).result
                sw = scf.IfOp(diff, has_else=False)
                with ir.InsertionPoint(sw.then_block):
                    jl = scf.ForOp(c0, _index(nrhs), c1)
                    with ir.InsertionPoint(jl.body):
                        j = jl.induction_variable
                        vk = memref.LoadOp(m, [*bc, k, j]).result
                        vp = memref.LoadOp(m, [*bc, pidx, j]).result
                        memref.StoreOp(vp, m, [*bc, k, j])
                        memref.StoreOp(vk, m, [*bc, pidx, j])
                        scf.YieldOp([])
                    scf.YieldOp([])
                scf.YieldOp([])
            scf.YieldOp([])
        return bufferization.ToTensorOp(work_type, m, restrict=True).result

    _ = lu_mem
    if not work_adj:
        pb = _permute_rows(b_t, reverse=False)
        y = _triangular_solve_batched(
            lu_tensor,
            pb,
            upper=False,
            transpose=False,
            adjoint_flag=False,
            unitriangular=True,
        )
        sol = _triangular_solve_batched(
            lu_tensor,
            y,
            upper=True,
            transpose=False,
            adjoint_flag=False,
            unitriangular=False,
        )
    else:
        # (P^T L U)^T X = B or (P^T L U)^H X = B => U^{T/H} L^{T/H} P^T X = B
        y = _triangular_solve_batched(
            lu_tensor,
            b_t,
            upper=True,
            transpose=not use_conj_lu,
            adjoint_flag=use_conj_lu,
            unitriangular=False,
        )
        z = _triangular_solve_batched(
            lu_tensor,
            y,
            upper=False,
            transpose=not use_conj_lu,
            adjoint_flag=use_conj_lu,
            unitriangular=True,
        )
        sol = _permute_rows(z, reverse=True)

    if not left:
        sol = _transpose_last2(sol, conjugate=adjoint_flag)
    return sol


# ===----------------------------------------------------------------------===
# Pure-MLIR Data-Dependent Unique (_unique, _unique2, unique_dim, unique_consec)
# ===----------------------------------------------------------------------===


def _scalar_lt_and_eq(dtype):
    unsigned = str(dtype).startswith("ui")
    signless = (
        ir.IntegerType.get_signless(ir.IntegerType(dtype).width)
        if unsigned
        else dtype
    )

    def _norm(v):
        return _integer_sign_cast(v, signless) if unsigned else v

    if isinstance(dtype, ir.FloatType):

        def lt(a, b):
            # Total order placing NaNs at the end, matching PyTorch sort/unique.
            ord_lt = arith.CmpFOp(arith.CmpFPredicate.OLT, a, b).result
            b_nan = arith.CmpFOp(arith.CmpFPredicate.UNO, b, b).result
            a_ord = arith.CmpFOp(arith.CmpFPredicate.ORD, a, a).result
            return arith.OrIOp(ord_lt, arith.AndIOp(a_ord, b_nan).result).result

        def eq(a, b):
            return arith.CmpFOp(arith.CmpFPredicate.OEQ, a, b).result

        return lt, eq

    pred_lt = (
        arith.CmpIPredicate.ult
        if (unsigned or str(dtype) == "i1")
        else arith.CmpIPredicate.slt
    )

    def lt(a, b):
        return arith.CmpIOp(pred_lt, _norm(a), _norm(b)).result

    def eq(a, b):
        return arith.CmpIOp(arith.CmpIPredicate.eq, _norm(a), _norm(b)).result

    return lt, eq


def _unique_flat_lowering(
    in_tensor,
    *,
    do_sort: bool,
    return_inverse: bool,
    return_counts: bool,
    two_outputs: bool,
):
    ttype = ir.RankedTensorType(in_tensor.type)
    in_shape = [int(d) for d in ttype.shape]
    dtype = ttype.element_type
    numel = pymath.prod(in_shape)
    i64 = ir.IntegerType.get_signless(64)
    idx_t = ir.IndexType.get()
    dyn = ir.ShapedType.get_dynamic_size()
    c0, c1 = _index(0), _index(1)
    i64_zero = arith.ConstantOp(i64, ir.IntegerAttr.get(i64, 0)).result
    i64_one = arith.ConstantOp(i64, ir.IntegerAttr.get(i64, 1)).result

    out_ttype = ir.RankedTensorType.get([dyn], dtype)
    inv_shape = in_shape if return_inverse else [0]
    inv_ttype = ir.RankedTensorType.get(inv_shape, i64)
    cnt_ttype = (
        ir.RankedTensorType.get([dyn], i64)
        if return_counts
        else ir.RankedTensorType.get([0], i64)
    )

    if numel == 0:
        out_empty = memref.AllocOp(
            ir.MemRefType.get([dyn], dtype), [c0], []
        ).result
        out_t = bufferization.ToTensorOp(
            out_ttype, out_empty, restrict=True
        ).result
        inv_t = tensor.EmptyOp(inv_shape, i64).result
        if two_outputs:
            return out_t, inv_t
        if return_counts:
            cnt_empty = memref.AllocOp(
                ir.MemRefType.get([dyn], i64), [c0], []
            ).result
            cnt_t = bufferization.ToTensorOp(
                cnt_ttype, cnt_empty, restrict=True
            ).result
        else:
            cnt_t = tensor.EmptyOp([0], i64).result
        return out_t, inv_t, cnt_t

    in_mem = bufferization.ToBufferOp(
        ir.MemRefType.get(in_shape, dtype), in_tensor
    ).result
    vals_mem = memref.AllocOp(ir.MemRefType.get([numel], dtype), [], []).result
    perm_mem = memref.AllocOp(ir.MemRefType.get([numel], idx_t), [], []).result

    def copy_flat(coords, _st):
        lin = c0
        for extent, pos in zip(in_shape, coords):
            lin = arith.AddIOp(
                arith.MulIOp(lin, _index(extent)).result, pos
            ).result
        v = (
            memref.LoadOp(in_mem, []).result
            if not in_shape
            else memref.LoadOp(in_mem, list(coords)).result
        )
        memref.StoreOp(v, vals_mem, [lin])
        memref.StoreOp(lin, perm_mem, [lin])
        return []

    if not in_shape:
        copy_flat([], [])
    else:
        _loops([(c0, _index(d), c1) for d in in_shape], [], copy_flat)

    lt_fn, eq_fn = _scalar_lt_and_eq(dtype)
    n_idx = _index(numel)

    if do_sort and numel > 1:
        # Stable insertion sort on (vals_mem, perm_mem).
        i_loop = scf.ForOp(c1, n_idx, c1)
        with ir.InsertionPoint(i_loop.body):
            i = i_loop.induction_variable
            key_v = memref.LoadOp(vals_mem, [i]).result
            key_p = memref.LoadOp(perm_mem, [i]).result

            while_op = scf.WhileOp([idx_t], [i])
            before_blk = while_op.before.blocks.append(idx_t)
            after_blk = while_op.after.blocks.append(idx_t)
            with ir.InsertionPoint(before_blk):
                j = before_blk.arguments[0]
                gt0 = arith.CmpIOp(arith.CmpIPredicate.ugt, j, c0).result
                cond_if = scf.IfOp(
                    gt0, [ir.IntegerType.get_signless(1)], has_else=True
                )
                with ir.InsertionPoint(cond_if.then_block):
                    jm1 = arith.SubIOp(j, c1).result
                    prev_v = memref.LoadOp(vals_mem, [jm1]).result
                    scf.YieldOp([lt_fn(key_v, prev_v)])
                with ir.InsertionPoint(cond_if.else_block):
                    false_c = arith.ConstantOp(
                        ir.IntegerType.get_signless(1), 0
                    ).result
                    scf.YieldOp([false_c])
                scf.ConditionOp(cond_if.result, [j])
            with ir.InsertionPoint(after_blk):
                j = after_blk.arguments[0]
                jm1 = arith.SubIOp(j, c1).result
                memref.StoreOp(
                    memref.LoadOp(vals_mem, [jm1]).result, vals_mem, [j]
                )
                memref.StoreOp(
                    memref.LoadOp(perm_mem, [jm1]).result, perm_mem, [j]
                )
                scf.YieldOp([jm1])

            final_j = while_op.results[0]
            memref.StoreOp(key_v, vals_mem, [final_j])
            memref.StoreOp(key_p, perm_mem, [final_j])
            scf.YieldOp([])

    # Pass 1: count unique runs.
    cnt_runs = scf.ForOp(c1, n_idx, c1, [c1])
    with ir.InsertionPoint(cnt_runs.body):
        i = cnt_runs.induction_variable
        u_acc = cnt_runs.inner_iter_args[0]
        im1 = arith.SubIOp(i, c1).result
        vi = memref.LoadOp(vals_mem, [i]).result
        vp = memref.LoadOp(vals_mem, [im1]).result
        same = eq_fn(vi, vp)
        next_u = arith.SelectOp(
            same, u_acc, arith.AddIOp(u_acc, c1).result
        ).result
        scf.YieldOp([next_u])
    num_unique = cnt_runs.result

    out_mem = memref.AllocOp(
        ir.MemRefType.get([dyn], dtype), [num_unique], []
    ).result
    inv_flat = memref.AllocOp(
        ir.MemRefType.get([numel if return_inverse else 0], i64), [], []
    ).result
    cnt_mem = (
        memref.AllocOp(ir.MemRefType.get([dyn], i64), [num_unique], []).result
        if return_counts
        else None
    )

    v0 = memref.LoadOp(vals_mem, [c0]).result
    memref.StoreOp(v0, out_mem, [c0])
    if return_inverse:
        p0 = memref.LoadOp(perm_mem, [c0]).result
        memref.StoreOp(i64_zero, inv_flat, [p0])
    if return_counts:
        memref.StoreOp(i64_one, cnt_mem, [c0])

    fill_loop = scf.ForOp(c1, n_idx, c1, [c0])
    with ir.InsertionPoint(fill_loop.body):
        i = fill_loop.induction_variable
        cur_u = fill_loop.inner_iter_args[0]
        im1 = arith.SubIOp(i, c1).result
        vi = memref.LoadOp(vals_mem, [i]).result
        vp = memref.LoadOp(vals_mem, [im1]).result
        same = eq_fn(vi, vp)

        if_same = scf.IfOp(same, [idx_t], has_else=True)
        with ir.InsertionPoint(if_same.then_block):
            if return_counts:
                old_c = memref.LoadOp(cnt_mem, [cur_u]).result
                memref.StoreOp(
                    arith.AddIOp(old_c, i64_one).result, cnt_mem, [cur_u]
                )
            scf.YieldOp([cur_u])
        with ir.InsertionPoint(if_same.else_block):
            nu = arith.AddIOp(cur_u, c1).result
            memref.StoreOp(vi, out_mem, [nu])
            if return_counts:
                memref.StoreOp(i64_one, cnt_mem, [nu])
            scf.YieldOp([nu])
        u_idx = if_same.result
        if return_inverse:
            pi = memref.LoadOp(perm_mem, [i]).result
            memref.StoreOp(arith.IndexCastOp(i64, u_idx).result, inv_flat, [pi])
        scf.YieldOp([u_idx])

    out_t = bufferization.ToTensorOp(out_ttype, out_mem, restrict=True).result
    if return_inverse:
        inv_mem = memref.AllocOp(
            ir.MemRefType.get(in_shape, i64), [], []
        ).result

        def scatter_inv(coords, _st):
            lin = c0
            for extent, pos in zip(in_shape, coords):
                lin = arith.AddIOp(
                    arith.MulIOp(lin, _index(extent)).result, pos
                ).result
            iv = memref.LoadOp(inv_flat, [lin]).result
            if not in_shape:
                memref.StoreOp(iv, inv_mem, [])
            else:
                memref.StoreOp(iv, inv_mem, list(coords))
            return []

        if not in_shape:
            scatter_inv([], [])
        else:
            _loops([(c0, _index(d), c1) for d in in_shape], [], scatter_inv)
        inv_t = bufferization.ToTensorOp(
            inv_ttype, inv_mem, restrict=True
        ).result
    else:
        inv_t = tensor.EmptyOp([0], i64).result

    if two_outputs:
        return out_t, inv_t
    if return_counts:
        cnt_t = bufferization.ToTensorOp(
            cnt_ttype, cnt_mem, restrict=True
        ).result
    else:
        cnt_t = tensor.EmptyOp([0], i64).result
    return out_t, inv_t, cnt_t


def _unique_dim_lowering(in_tensor, dim: int, *, do_sort: bool):
    ttype = ir.RankedTensorType(in_tensor.type)
    in_shape = [int(d) for d in ttype.shape]
    dtype = ttype.element_type
    rank = len(in_shape)
    if rank == 0:
        raise ValueError("unique_dim cannot be applied to a 0-dim tensor")
    d_axis = dim + rank if dim < 0 else dim
    d_len = in_shape[d_axis]
    other_shape = [in_shape[a] for a in range(rank) if a != d_axis]
    slice_numel = pymath.prod(other_shape)

    i64 = ir.IntegerType.get_signless(64)
    i1 = ir.IntegerType.get_signless(1)
    idx_t = ir.IndexType.get()
    dyn = ir.ShapedType.get_dynamic_size()
    c0, c1 = _index(0), _index(1)
    i64_zero = arith.ConstantOp(i64, ir.IntegerAttr.get(i64, 0)).result
    i64_one = arith.ConstantOp(i64, ir.IntegerAttr.get(i64, 1)).result
    true_c = arith.ConstantOp(i1, 1).result
    false_c = arith.ConstantOp(i1, 0).result

    out_shape = list(in_shape)
    out_shape[d_axis] = dyn
    out_ttype = ir.RankedTensorType.get(out_shape, dtype)
    inv_ttype = ir.RankedTensorType.get([d_len], i64)
    cnt_ttype = ir.RankedTensorType.get([dyn], i64)

    if d_len == 0:
        out_empty = memref.AllocOp(
            ir.MemRefType.get(out_shape, dtype), [c0], []
        ).result
        cnt_empty = memref.AllocOp(
            ir.MemRefType.get([dyn], i64), [c0], []
        ).result
        return (
            bufferization.ToTensorOp(
                out_ttype, out_empty, restrict=True
            ).result,
            tensor.EmptyOp([0], i64).result,
            bufferization.ToTensorOp(
                cnt_ttype, cnt_empty, restrict=True
            ).result,
        )

    in_mem = bufferization.ToBufferOp(
        ir.MemRefType.get(in_shape, dtype), in_tensor
    ).result
    slices_mem = memref.AllocOp(
        ir.MemRefType.get([d_len, slice_numel], dtype), [], []
    ).result
    perm_mem = memref.AllocOp(ir.MemRefType.get([d_len], idx_t), [], []).result

    d_init = scf.ForOp(c0, _index(d_len), c1)
    with ir.InsertionPoint(d_init.body):
        di = d_init.induction_variable
        memref.StoreOp(di, perm_mem, [di])
        if slice_numel > 0:

            def copy_slice(ocoords, _st):
                lin = c0
                for ext, pos in zip(other_shape, ocoords):
                    lin = arith.AddIOp(
                        arith.MulIOp(lin, _index(ext)).result, pos
                    ).result
                full = list(ocoords[:d_axis]) + [di] + list(ocoords[d_axis:])
                memref.StoreOp(
                    memref.LoadOp(in_mem, full).result, slices_mem, [di, lin]
                )
                return []

            if not other_shape:
                memref.StoreOp(
                    memref.LoadOp(in_mem, [di]).result, slices_mem, [di, c0]
                )
            else:
                _loops(
                    [(c0, _index(ext), c1) for ext in other_shape],
                    [],
                    copy_slice,
                )
        scf.YieldOp([])

    lt_fn, eq_fn = _scalar_lt_and_eq(dtype)
    sn_idx = _index(slice_numel)

    def _slices_equal(ra, rb):
        if slice_numel == 0:
            return true_c
        lp = scf.ForOp(c0, sn_idx, c1, [true_c])
        with ir.InsertionPoint(lp.body):
            k = lp.induction_variable
            ok = lp.inner_iter_args[0]
            va = memref.LoadOp(slices_mem, [ra, k]).result
            vb = memref.LoadOp(slices_mem, [rb, k]).result
            scf.YieldOp([arith.AndIOp(ok, eq_fn(va, vb)).result])
        return lp.result

    def _slice_lt(ra, rb):
        if slice_numel == 0:
            return false_c
        # Track (decided: i1, result: i1) across lexicographical positions.
        lp = scf.ForOp(c0, sn_idx, c1, [false_c, false_c])
        with ir.InsertionPoint(lp.body):
            k = lp.induction_variable
            decided, res = lp.inner_iter_args
            va = memref.LoadOp(slices_mem, [ra, k]).result
            vb = memref.LoadOp(slices_mem, [rb, k]).result
            same = eq_fn(va, vb)
            is_lt = lt_fn(va, vb)
            now_dec = arith.OrIOp(
                decided, arith.XOrIOp(same, true_c).result
            ).result
            now_res = arith.SelectOp(decided, res, is_lt).result
            scf.YieldOp([now_dec, now_res])
        return lp.results[1]

    if do_sort and d_len > 1:
        i_loop = scf.ForOp(c1, _index(d_len), c1)
        with ir.InsertionPoint(i_loop.body):
            i = i_loop.induction_variable
            key_p = memref.LoadOp(perm_mem, [i]).result

            while_op = scf.WhileOp([idx_t], [i])
            b_blk = while_op.before.blocks.append(idx_t)
            a_blk = while_op.after.blocks.append(idx_t)
            with ir.InsertionPoint(b_blk):
                j = b_blk.arguments[0]
                gt0 = arith.CmpIOp(arith.CmpIPredicate.ugt, j, c0).result
                cif = scf.IfOp(gt0, [i1], has_else=True)
                with ir.InsertionPoint(cif.then_block):
                    prev_p = memref.LoadOp(
                        perm_mem, [arith.SubIOp(j, c1).result]
                    ).result
                    scf.YieldOp([_slice_lt(key_p, prev_p)])
                with ir.InsertionPoint(cif.else_block):
                    scf.YieldOp([false_c])
                scf.ConditionOp(cif.result, [j])
            with ir.InsertionPoint(a_blk):
                j = a_blk.arguments[0]
                jm1 = arith.SubIOp(j, c1).result
                memref.StoreOp(
                    memref.LoadOp(perm_mem, [jm1]).result, perm_mem, [j]
                )
                scf.YieldOp([jm1])

            memref.StoreOp(key_p, perm_mem, [while_op.results[0]])
            scf.YieldOp([])

    cnt_runs = scf.ForOp(c1, _index(d_len), c1, [c1])
    with ir.InsertionPoint(cnt_runs.body):
        i = cnt_runs.induction_variable
        u_acc = cnt_runs.inner_iter_args[0]
        pi = memref.LoadOp(perm_mem, [i]).result
        pp = memref.LoadOp(perm_mem, [arith.SubIOp(i, c1).result]).result
        same = _slices_equal(pi, pp)
        scf.YieldOp(
            [arith.SelectOp(same, u_acc, arith.AddIOp(u_acc, c1).result).result]
        )
    num_unique = cnt_runs.result

    out_mem = memref.AllocOp(
        ir.MemRefType.get(out_shape, dtype), [num_unique], []
    ).result
    inv_mem = memref.AllocOp(ir.MemRefType.get([d_len], i64), [], []).result
    cnt_mem = memref.AllocOp(
        ir.MemRefType.get([dyn], i64), [num_unique], []
    ).result

    def _write_out_slice(src_row, dst_u):
        if slice_numel == 0:
            return
        if not other_shape:
            memref.StoreOp(
                memref.LoadOp(slices_mem, [src_row, c0]).result,
                out_mem,
                [dst_u],
            )
            return

        def put_elem(ocoords, _st):
            lin = c0
            for ext, pos in zip(other_shape, ocoords):
                lin = arith.AddIOp(
                    arith.MulIOp(lin, _index(ext)).result, pos
                ).result
            full = list(ocoords[:d_axis]) + [dst_u] + list(ocoords[d_axis:])
            memref.StoreOp(
                memref.LoadOp(slices_mem, [src_row, lin]).result, out_mem, full
            )
            return []

        _loops([(c0, _index(ext), c1) for ext in other_shape], [], put_elem)

    p0 = memref.LoadOp(perm_mem, [c0]).result
    _write_out_slice(p0, c0)
    memref.StoreOp(i64_zero, inv_mem, [p0])
    memref.StoreOp(i64_one, cnt_mem, [c0])

    fill_loop = scf.ForOp(c1, _index(d_len), c1, [c0])
    with ir.InsertionPoint(fill_loop.body):
        i = fill_loop.induction_variable
        cur_u = fill_loop.inner_iter_args[0]
        pi = memref.LoadOp(perm_mem, [i]).result
        pp = memref.LoadOp(perm_mem, [arith.SubIOp(i, c1).result]).result
        same = _slices_equal(pi, pp)

        if_same = scf.IfOp(same, [idx_t], has_else=True)
        with ir.InsertionPoint(if_same.then_block):
            old_c = memref.LoadOp(cnt_mem, [cur_u]).result
            memref.StoreOp(
                arith.AddIOp(old_c, i64_one).result, cnt_mem, [cur_u]
            )
            scf.YieldOp([cur_u])
        with ir.InsertionPoint(if_same.else_block):
            nu = arith.AddIOp(cur_u, c1).result
            _write_out_slice(pi, nu)
            memref.StoreOp(i64_one, cnt_mem, [nu])
            scf.YieldOp([nu])
        u_idx = if_same.result
        memref.StoreOp(arith.IndexCastOp(i64, u_idx).result, inv_mem, [pi])
        scf.YieldOp([u_idx])

    return (
        bufferization.ToTensorOp(out_ttype, out_mem, restrict=True).result,
        bufferization.ToTensorOp(inv_ttype, inv_mem, restrict=True).result,
        bufferization.ToTensorOp(cnt_ttype, cnt_mem, restrict=True).result,
    )


def unique_op(node, symbol_table):
    in_tensor = symbol_table[(str(node.args[0]), 0)]
    op_name = getattr(node, "_torch_op", "")

    if op_name.startswith("_unique."):
        do_sort = bool(_argument(node, 1, "sorted", True))
        return_inverse = bool(_argument(node, 2, "return_inverse", False))
        return _unique_flat_lowering(
            in_tensor,
            do_sort=do_sort,
            return_inverse=return_inverse,
            return_counts=False,
            two_outputs=True,
        )

    if op_name.startswith("_unique2."):
        do_sort = bool(_argument(node, 1, "sorted", True))
        return_inverse = bool(_argument(node, 2, "return_inverse", False))
        return_counts = bool(_argument(node, 3, "return_counts", False))
        return _unique_flat_lowering(
            in_tensor,
            do_sort=do_sort,
            return_inverse=return_inverse,
            return_counts=return_counts,
            two_outputs=False,
        )

    if op_name.startswith("unique_dim."):
        dim = int(_argument(node, 1, "dim", 0))
        do_sort = bool(_argument(node, 2, "sorted", True))
        return _unique_dim_lowering(in_tensor, dim, do_sort=do_sort)

    if op_name.startswith("unique_consecutive."):
        return_inverse = bool(_argument(node, 1, "return_inverse", False))
        return_counts = bool(_argument(node, 2, "return_counts", False))
        dim = _argument(node, 3, "dim", None)
        if dim is None:
            return _unique_flat_lowering(
                in_tensor,
                do_sort=False,
                return_inverse=return_inverse,
                return_counts=return_counts,
                two_outputs=False,
            )
        return _unique_dim_lowering(in_tensor, int(dim), do_sort=False)

    raise NotImplementedError(f"Unsupported unique op: {op_name!r}")


# ===----------------------------------------------------------------------===
# Non-Uniform Stateful CPU RNG Ops
# ===----------------------------------------------------------------------===


def _splat_zero_tensor(shape, elem_type):
    ttype = ir.RankedTensorType.get(shape, elem_type)
    if 0 in shape:
        return tensor.EmptyOp(shape, elem_type).result
    if isinstance(elem_type, ir.FloatType):
        attr = ir.FloatAttr.get(elem_type, 0.0)
    else:
        attr = ir.IntegerAttr.get(elem_type, 0)
    return arith.ConstantOp(
        ttype, ir.DenseElementsAttr.get_splat(ttype, attr)
    ).result


def standard_gamma_op(node, symbol_table):
    in_tensor = symbol_table[(str(node.args[0]), 0)]
    if getattr(node, "_native_cpu_rng", False):
        from ._cpu_random import standard_gamma

        return standard_gamma(in_tensor)
    ttype = ir.RankedTensorType(in_tensor.type)
    return _splat_zero_tensor(list(ttype.shape), ttype.element_type)


def sample_dirichlet_op(node, symbol_table):
    in_tensor = symbol_table[(str(node.args[0]), 0)]
    if getattr(node, "_native_cpu_rng", False):
        from ._cpu_random import sample_dirichlet

        return sample_dirichlet(in_tensor)
    ttype = ir.RankedTensorType(in_tensor.type)
    return _splat_zero_tensor(list(ttype.shape), ttype.element_type)


def binomial_op(node, symbol_table):
    count_t = symbol_table[(str(node.args[0]), 0)]
    prob_t = symbol_table[(str(node.args[1]), 0)]
    out_shape = [int(d) for d in node.tensor_meta.get("shape", [])]
    if getattr(node, "_native_cpu_rng", False):
        from ._cpu_random import binomial

        return binomial(count_t, prob_t, out_shape)
    ttype = ir.RankedTensorType(count_t.type)
    return _splat_zero_tensor(out_shape, ttype.element_type)


def poisson_ext_op(node, symbol_table):
    in_tensor = symbol_table[(str(node.args[0]), 0)]
    if getattr(node, "_native_cpu_rng", False):
        from ._cpu_random import poisson

        return poisson(in_tensor)
    ttype = ir.RankedTensorType(in_tensor.type)
    return _splat_zero_tensor(list(ttype.shape), ttype.element_type)


def multinomial_ext_op(node, symbol_table):
    in_tensor = symbol_table[(str(node.args[0]), 0)]
    num_samples = int(_argument(node, 1, "num_samples", 1))
    replacement = bool(_argument(node, 2, "replacement", False))
    if getattr(node, "_native_cpu_rng", False):
        from ._cpu_random import multinomial

        return multinomial(in_tensor, num_samples, replacement)
    out_shape = [int(d) for d in node.tensor_meta.get("shape", [])]
    return _splat_zero_tensor(out_shape, ir.IntegerType.get_signless(64))


def bernoulli_ext_op(node, symbol_table):
    self_tensor = symbol_table[(str(node.args[0]), 0)]
    out_shape = [int(d) for d in node.tensor_meta.get("shape", [])]
    out_dtype = mlir_element_type_get(
        node.tensor_meta.get("dtype", TensorDType.Float32)
    )
    if not getattr(node, "_native_cpu_rng", False):
        return _splat_zero_tensor(out_shape, out_dtype)

    from ._cpu_random import bernoulli_float, bernoulli_tensor

    op_name = getattr(node, "_torch_op", "")
    if op_name in ("bernoulli.Tensor", "bernoulli.Tensor_out"):
        p_tensor = symbol_table[(str(node.args[1]), 0)]
        return bernoulli_tensor(p_tensor, out_shape, out_dtype)
    if op_name in ("bernoulli.p", "bernoulli.float_out"):
        p_scalar = float(_argument(node, 1, "p", 0.5))
        return bernoulli_float(p_scalar, out_shape, out_dtype)
    return bernoulli_tensor(self_tensor, out_shape, out_dtype)


def _cast_scalar_for_prod(val, in_elem, work_elem):
    if in_elem == work_elem:
        return val
    if _is_complex(work_elem):
        r_dst = work_elem.element_type
        if _is_complex(in_elem):
            re = _cast_scalar_for_prod(
                complex_dialect.ReOp(val).result, in_elem.element_type, r_dst
            )
            im = _cast_scalar_for_prod(
                complex_dialect.ImOp(val).result, in_elem.element_type, r_dst
            )
            return complex_dialect.CreateOp(work_elem, re, im).result
        re = _cast_scalar_for_prod(val, in_elem, r_dst)
        return complex_dialect.CreateOp(
            work_elem, re, _fconst(r_dst, 0.0)
        ).result
    if isinstance(work_elem, ir.FloatType):
        if isinstance(in_elem, ir.FloatType):
            if ir.FloatType(in_elem).width < ir.FloatType(work_elem).width:
                return arith.ExtFOp(work_elem, val).result
            return arith.TruncFOp(work_elem, val).result
        src_s = ir.IntegerType.get_signless(in_elem.width)
        sv = (
            _integer_sign_cast(val, src_s)
            if (in_elem.is_unsigned or in_elem.is_signed)
            else val
        )
        if in_elem.is_unsigned or in_elem.width == 1:
            return arith.UIToFPOp(work_elem, sv).result
        return arith.SIToFPOp(work_elem, sv).result
    src_s = ir.IntegerType.get_signless(in_elem.width)
    if isinstance(in_elem, ir.FloatType):
        return arith.FPToSIOp(work_elem, val).result
    sv = (
        _integer_sign_cast(val, src_s)
        if (in_elem.is_unsigned or in_elem.is_signed)
        else val
    )
    if in_elem.width == work_elem.width:
        return sv
    if in_elem.width < work_elem.width:
        if in_elem.is_unsigned or in_elem.width == 1:
            return arith.ExtUIOp(work_elem, sv).result
        return arith.ExtSIOp(work_elem, sv).result
    return arith.TruncIOp(work_elem, sv).result


def prod_ext_op(node, symbol_table):
    in_tensor = symbol_table.get((str(node.args[0]), 0))
    in_type = ir.RankedTensorType(in_tensor.type)
    in_shape = [int(d) for d in in_type.shape]
    in_elem = in_type.element_type
    out_shape = [int(d) for d in node.tensor_meta["shape"]]
    out_elem = mlir_element_type_get(node.tensor_meta["dtype"])

    out_unsigned = isinstance(out_elem, ir.IntegerType) and out_elem.is_unsigned
    work_elem = (
        ir.IntegerType.get_signless(out_elem.width)
        if out_unsigned
        else out_elem
    )
    if _is_complex(work_elem):
        one = _s_one(work_elem)
    elif isinstance(work_elem, ir.FloatType):
        one = _fconst(work_elem, 1.0)
    else:
        one = arith.ConstantOp(
            work_elem, ir.IntegerAttr.get(work_elem, 1)
        ).result

    def _mul(a, b):
        if _is_complex(work_elem):
            return complex_dialect.MulOp(a, b).result
        if isinstance(work_elem, ir.FloatType):
            return arith.MulFOp(a, b).result
        return arith.MulIOp(a, b).result

    has_dim = (
        len(node.args) > 1
        and isinstance(node.args[1], int)
        and not isinstance(node.args[1], bool)
    )
    if has_dim:
        if not in_shape:
            reduce_axes = []
        else:
            d = int(node.args[1])
            if d < 0:
                d += len(in_shape)
            reduce_axes = [d]
    else:
        reduce_axes = list(range(len(in_shape)))
    reduce_set = set(reduce_axes)
    keep_axes = [ax for ax in range(len(in_shape)) if ax not in reduce_set]

    c0, c1 = _index(0), _index(1)
    dyn_out_sizes = []
    for ax_out, d_out in enumerate(out_shape):
        if d_out < 0:
            src_ax = (
                ax_out if len(out_shape) == len(in_shape) else keep_axes[ax_out]
            )
            dyn_out_sizes.append(tensor.DimOp(in_tensor, _index(src_ax)).result)

    out_mem = memref.AllocOp(
        ir.MemRefType.get(out_shape, out_elem), dyn_out_sizes, []
    ).result
    if 0 in out_shape:
        return bufferization.ToTensorOp(
            ir.RankedTensorType.get(out_shape, out_elem), out_mem, restrict=True
        ).result

    in_bounds = [
        tensor.DimOp(in_tensor, _index(ax)).result if d < 0 else _index(d)
        for ax, d in enumerate(in_shape)
    ]
    keepdim_layout = bool(reduce_axes) and len(out_shape) == len(in_shape)

    def compute_at(outer_ivs, _state):
        outer_map = dict(zip(keep_axes, outer_ivs))
        if any(in_shape[ax] == 0 for ax in reduce_axes):
            acc_val = one
        elif not reduce_axes:
            in_idx = [outer_map[ax] for ax in range(len(in_shape))]
            raw = (
                tensor.ExtractOp(in_tensor, []).result
                if not in_shape
                else tensor.ExtractOp(in_tensor, in_idx).result
            )
            acc_val = _cast_scalar_for_prod(raw, in_elem, work_elem)
        else:

            def red_step(red_ivs, red_state):
                red_map = dict(zip(reduce_axes, red_ivs))
                in_idx = [
                    red_map[ax] if ax in reduce_set else outer_map[ax]
                    for ax in range(len(in_shape))
                ]
                raw = tensor.ExtractOp(in_tensor, in_idx).result
                casted = _cast_scalar_for_prod(raw, in_elem, work_elem)
                return [_mul(red_state[0], casted)]

            acc_val = _loops(
                [(c0, in_bounds[ax], c1) for ax in reduce_axes],
                [one],
                red_step,
            )[0]

        stored = (
            _integer_sign_cast(acc_val, out_elem) if out_unsigned else acc_val
        )
        if not out_shape:
            memref.StoreOp(stored, out_mem, [])
        elif keepdim_layout:
            out_idx = [
                c0 if ax in reduce_set else outer_map[ax]
                for ax in range(len(in_shape))
            ]
            memref.StoreOp(stored, out_mem, out_idx)
        else:
            memref.StoreOp(stored, out_mem, list(outer_ivs))
        return []

    if not keep_axes:
        compute_at([], [])
    else:
        _loops([(c0, in_bounds[ax], c1) for ax in keep_axes], [], compute_at)

    return bufferization.ToTensorOp(
        ir.RankedTensorType.get(out_shape, out_elem), out_mem, restrict=True
    ).result
