# ===- _lapack.py -------------------------------------------------------------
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
# CPU LAPACK calls for statically shaped tensors.
#
# ===----------------------------------------------------------------------===

import math

import buddy_mlir.ir as ir
import torch
from buddy_mlir.dialects import arith, bufferization, func, memref, scf, tensor
from buddy_mlir.dialects import complex as complex_dialect

from .utils import _integer_sign_cast, _loops

_LAPACK_TYPES = {
    "f32": "f32",
    "f64": "f64",
    "complex<f32>": "c64",
    "complex<f64>": "c128",
}


def _index_const(value: int):
    index = ir.IndexType.get()
    return arith.ConstantOp(index, ir.IntegerAttr.get(index, int(value))).result


def _call_kernel(name, args, *, keep_alive=()):
    index = ir.IndexType.get()
    parent = ir.InsertionPoint.current.block.owner.operation
    while parent.name != "builtin.module":
        parent = parent.parent
    symbols = ir.SymbolTable(parent)
    if name not in symbols:
        with ir.InsertionPoint(parent.regions[0].blocks[0]):
            func.FuncOp(
                name,
                ir.FunctionType.get([index] * len(args), []),
                visibility="private",
            )
    func.call([], name, args)
    live = [
        buf
        for buf in keep_alive
        if all(int(d) > 0 for d in ir.MemRefType(buf.type).shape)
    ]
    if live and args:
        zero = _index_const(0)
        one = _index_const(1)
        is_null = arith.CmpIOp(arith.CmpIPredicate.eq, args[0], zero).result
        guard = scf.IfOp(is_null)
        with ir.InsertionPoint(guard.then_block):
            acc = zero
            for buf in live:
                mty = ir.MemRefType(buf.type)
                rank = len(mty.shape)
                ety = mty.element_type
                val = memref.LoadOp(buf, [zero] * rank).result
                if isinstance(ety, ir.ComplexType):
                    re = complex_dialect.ReOp(val).result
                    rty = ety.element_type
                    rz = arith.ConstantOp(
                        rty, ir.FloatAttr.get(rty, 0.0)
                    ).result
                    cond = arith.CmpFOp(arith.CmpFPredicate.UNE, re, rz).result
                elif isinstance(ety, ir.FloatType):
                    fz = arith.ConstantOp(
                        ety, ir.FloatAttr.get(ety, 0.0)
                    ).result
                    cond = arith.CmpFOp(arith.CmpFPredicate.UNE, val, fz).result
                else:
                    sty = ir.IntegerType.get_signless(ety.width)
                    sval = (
                        _integer_sign_cast(val, sty)
                        if (ety.is_unsigned or ety.is_signed)
                        else val
                    )
                    iz = arith.ConstantOp(
                        sty, ir.IntegerAttr.get(sty, 0)
                    ).result
                    cond = arith.CmpIOp(arith.CmpIPredicate.ne, sval, iz).result
                term = arith.SelectOp(cond, one, zero).result
                acc = arith.AddIOp(acc, term).result
            func.call([], name, [acc] + [zero] * (len(args) - 1))
            scf.YieldOp([])


def _to_broadcast_memref(value, target_shape: list[int], elem):
    v_shape = [int(d) for d in ir.RankedTensorType(value.type).shape]
    mem_type = ir.MemRefType.get(target_shape, elem)
    if v_shape == target_shape:
        return bufferization.ToBufferOp(mem_type, value).result
    buf = memref.AllocOp(mem_type, [], []).result
    if 0 in target_shape:
        return buf
    pad = len(target_shape) - len(v_shape)
    padded = [1] * pad + v_shape
    zero, step = _index_const(0), _index_const(1)

    def copy_elem(indices, _state):
        src_idx = [
            zero if dim_sz == 1 else indices[axis]
            for axis, dim_sz in enumerate(padded)
        ]
        val = tensor.ExtractOp(value, src_idx[pad:]).result
        memref.StoreOp(val, buf, list(indices))
        return []

    _loops([(zero, _index_const(d), step) for d in target_shape], [], copy_elem)
    return buf


def matrix_sqrth(node, symbol_table):
    x = symbol_table[(str(node.args[0]), 0)]
    tensor_type = ir.RankedTensorType(x.type)
    shape = list(tensor_type.shape)
    elem = tensor_type.element_type
    if str(elem) not in _LAPACK_TYPES:
        raise NotImplementedError(
            "matrix_sqrth requires float32/64 or complex64/128"
        )
    if len(shape) < 2 or shape[-1] != shape[-2] or any(n < 0 for n in shape):
        raise ValueError("matrix_sqrth needs statically shaped square matrices")
    if all(shape) and 1 + 6 * shape[-1] + 2 * shape[-1] ** 2 > 2**31 - 1:
        raise NotImplementedError(
            "matrix exceeds the LP64 syevd work array limit"
        )
    storage = ir.MemRefType.get(shape, elem)
    source = bufferization.ToBufferOp(storage, x).result
    output = memref.AllocOp(storage, [], []).result
    ptrs = [
        memref.ExtractAlignedPointerAsIndexOp(m).result
        for m in (source, output)
    ]
    dims = [_index_const(math.prod(shape[:-2])), _index_const(shape[-1])]
    name = "buddy_sqrth_" + _LAPACK_TYPES[str(elem)]
    _call_kernel(name, ptrs + dims, keep_alive=[source, output])
    return bufferization.ToTensorOp(tensor_type, output, restrict=True)


def polar(node, symbol_table):
    x = symbol_table[(str(node.args[0]), 0)]
    tensor_type = ir.RankedTensorType(x.type)
    shape = list(tensor_type.shape)
    elem = tensor_type.element_type
    if str(elem) not in _LAPACK_TYPES:
        raise NotImplementedError("polar requires float32/64 or complex64/128")
    if len(shape) < 2 or shape[-2] < shape[-1] or any(n < 0 for n in shape):
        raise ValueError("polar requires static matrices with rows >= columns")
    rows, cols = shape[-2:]
    # GESDD with JOBZ='S' uses quadratic work arrays. Complex GESDD also
    # partitions a real work array using LAPACK INTEGER offsets.
    if str(elem).startswith("complex"):
        work = cols * max(5 * cols + 7, 2 * rows + 2 * cols + 1)
    else:
        work = 4 * cols * cols + 7 * cols
    if all(shape) and max(rows * cols, work) > 2**31 - 1:
        raise NotImplementedError(
            "polar exceeds the LP64 GESDD workspace limit"
        )
    hshape = [*shape[:-2], cols, cols]
    utype = ir.MemRefType.get(shape, elem)
    source = bufferization.ToBufferOp(utype, x).result
    u = memref.AllocOp(utype, [], []).result
    h = memref.AllocOp(ir.MemRefType.get(hshape, elem), [], []).result
    args = [
        memref.ExtractAlignedPointerAsIndexOp(v).result for v in (source, u, h)
    ]
    args.extend(_index_const(n) for n in (math.prod(shape[:-2]), rows, cols))
    _call_kernel(
        "buddy_polar_" + _LAPACK_TYPES[str(elem)],
        args,
        keep_alive=[source, u, h],
    )
    return (
        bufferization.ToTensorOp(tensor_type, u, restrict=True),
        bufferization.ToTensorOp(
            ir.RankedTensorType.get(hshape, elem), h, restrict=True
        ),
    )


def ldl_factor_ex(node, symbol_table):
    x = symbol_table[(str(node.args[0]), 0)]
    tensor_type = ir.RankedTensorType(x.type)
    shape = list(tensor_type.shape)
    elem = tensor_type.element_type
    if str(elem) not in _LAPACK_TYPES:
        raise NotImplementedError(
            "linalg_ldl_factor_ex requires float32/64 or complex64/128"
        )
    if len(shape) < 2 or shape[-1] != shape[-2] or any(n < 0 for n in shape):
        raise ValueError(
            "linalg_ldl_factor_ex needs statically shaped square matrices"
        )
    kwargs = node.kwargs or {}
    hermitian = bool(
        kwargs.get("hermitian", node.args[1] if len(node.args) > 1 else False)
    )
    n = shape[-1]
    batch = math.prod(shape[:-2])
    piv_shape = [*shape[:-2], n]
    info_shape = list(shape[:-2])
    i32 = ir.IntegerType.get_signless(32)

    ld_mem_type = ir.MemRefType.get(shape, elem)
    piv_mem_type = ir.MemRefType.get(piv_shape, i32)
    info_mem_type = ir.MemRefType.get(info_shape, i32)

    source = bufferization.ToBufferOp(ld_mem_type, x).result
    ld_buf = memref.AllocOp(ld_mem_type, [], []).result
    piv_buf = memref.AllocOp(piv_mem_type, [], []).result
    info_buf = memref.AllocOp(info_mem_type, [], []).result

    args = [
        memref.ExtractAlignedPointerAsIndexOp(v).result
        for v in (source, ld_buf, piv_buf, info_buf)
    ]
    args.extend(_index_const(v) for v in (batch, n, int(hermitian)))
    _call_kernel(
        "buddy_ldl_factor_" + _LAPACK_TYPES[str(elem)],
        args,
        keep_alive=[source, ld_buf, piv_buf, info_buf],
    )

    return (
        bufferization.ToTensorOp(tensor_type, ld_buf, restrict=True),
        bufferization.ToTensorOp(
            ir.RankedTensorType.get(piv_shape, i32), piv_buf, restrict=True
        ),
        bufferization.ToTensorOp(
            ir.RankedTensorType.get(info_shape, i32), info_buf, restrict=True
        ),
    )


def ldl_solve(node, symbol_table):
    ld = symbol_table[(str(node.args[0]), 0)]
    piv = symbol_table[(str(node.args[1]), 0)]
    b = symbol_table[(str(node.args[2]), 0)]

    ld_type = ir.RankedTensorType(ld.type)
    piv_type = ir.RankedTensorType(piv.type)
    b_type = ir.RankedTensorType(b.type)

    ld_shape = list(ld_type.shape)
    piv_shape = list(piv_type.shape)
    b_shape = list(b_type.shape)
    elem = ld_type.element_type

    if str(elem) not in _LAPACK_TYPES:
        raise NotImplementedError(
            "linalg_ldl_solve requires float32/64 or complex64/128"
        )
    if (
        len(ld_shape) < 2
        or ld_shape[-1] != ld_shape[-2]
        or any(v < 0 for v in ld_shape + piv_shape + b_shape)
    ):
        raise ValueError(
            "linalg_ldl_solve needs statically shaped square LD factors"
        )
    n = ld_shape[-1]
    if len(piv_shape) < 1 or piv_shape[-1] != n:
        raise ValueError("linalg_ldl_solve pivots shape mismatch")
    if len(b_shape) >= 2 and b_shape[-2] == n:
        nrhs = b_shape[-1]
        b_batch = b_shape[:-2]
        vec_rhs = False
    elif len(b_shape) == 1 and b_shape[0] == n:
        nrhs = 1
        b_batch = []
        vec_rhs = True
    else:
        raise ValueError("linalg_ldl_solve RHS shape mismatch")

    try:
        batch_dims = [
            int(d)
            for d in torch.broadcast_shapes(
                tuple(ld_shape[:-2]), tuple(piv_shape[:-1]), tuple(b_batch)
            )
        ]
    except RuntimeError as err:
        raise ValueError("linalg_ldl_solve batch shape mismatch") from err

    kwargs = node.kwargs or {}
    hermitian = bool(
        kwargs.get("hermitian", node.args[3] if len(node.args) > 3 else False)
    )
    batch = math.prod(batch_dims)

    ld_target = [*batch_dims, n, n]
    piv_target = [*batch_dims, n]
    out_shape = [*batch_dims, n] if vec_rhs else [*batch_dims, n, nrhs]

    ld_buf = _to_broadcast_memref(ld, ld_target, elem)
    piv_buf = _to_broadcast_memref(piv, piv_target, piv_type.element_type)
    b_buf = _to_broadcast_memref(b, out_shape, elem)
    out_mem_type = ir.MemRefType.get(out_shape, elem)
    out_buf = memref.AllocOp(out_mem_type, [], []).result

    args = [
        memref.ExtractAlignedPointerAsIndexOp(v).result
        for v in (ld_buf, piv_buf, b_buf, out_buf)
    ]
    args.extend(_index_const(v) for v in (batch, n, nrhs, int(hermitian)))
    _call_kernel(
        "buddy_ldl_solve_" + _LAPACK_TYPES[str(elem)],
        args,
        keep_alive=[ld_buf, piv_buf, b_buf, out_buf],
    )

    return bufferization.ToTensorOp(
        ir.RankedTensorType.get(out_shape, elem), out_buf, restrict=True
    )


def linalg_eig(node, symbol_table):
    x = symbol_table[(str(node.args[0]), 0)]
    tensor_type = ir.RankedTensorType(x.type)
    shape = list(tensor_type.shape)
    elem = tensor_type.element_type
    if str(elem) not in _LAPACK_TYPES:
        raise NotImplementedError(
            "linalg_eig requires float32/64 or complex64/128"
        )
    if len(shape) < 2 or shape[-1] != shape[-2] or any(n < 0 for n in shape):
        raise ValueError("linalg_eig needs statically shaped square matrices")
    n = shape[-1]
    batch = math.prod(shape[:-2])
    celem = (
        ir.ComplexType.get(ir.F32Type.get())
        if str(elem) in ("f32", "complex<f32>")
        else ir.ComplexType.get(ir.F64Type.get())
    )
    only_vals = getattr(node, "_torch_op", "") in (
        "linalg_eigvals.default",
        "linalg_eigvals.out",
    ) or not isinstance(node.tensor_meta.get("dtype"), tuple)
    vals_shape = [*shape[:-2], n]
    vecs_shape = [1] if only_vals else shape

    source = bufferization.ToBufferOp(ir.MemRefType.get(shape, elem), x).result
    vals_buf = memref.AllocOp(
        ir.MemRefType.get(vals_shape, celem), [], []
    ).result
    vecs_buf = memref.AllocOp(
        ir.MemRefType.get(vecs_shape, celem), [], []
    ).result

    args = [
        memref.ExtractAlignedPointerAsIndexOp(v).result
        for v in (source, vals_buf, vecs_buf)
    ]
    args.extend(_index_const(v) for v in (batch, n, 0 if only_vals else 1))
    _call_kernel(
        "buddy_eig_" + _LAPACK_TYPES[str(elem)],
        args,
        keep_alive=[source, vals_buf, vecs_buf],
    )

    vals_tensor = bufferization.ToTensorOp(
        ir.RankedTensorType.get(vals_shape, celem), vals_buf, restrict=True
    )
    if only_vals:
        return vals_tensor
    vecs_tensor = bufferization.ToTensorOp(
        ir.RankedTensorType.get(shape, celem), vecs_buf, restrict=True
    )
    return vals_tensor, vecs_tensor
