# ===- _matmul_lowering.py -----------------------------------------------------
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

import math

import buddy_mlir.ir as ir
from buddy_mlir.dialects import arith, memref, scf, vector
from buddy_mlir.dialects import math as mlir_math


def _contiguous_strides(shape: list[int]) -> list[int]:
    strides = [1] * len(shape)
    running = 1
    for idx in range(len(shape) - 1, -1, -1):
        strides[idx] = running
        running *= shape[idx]
    return strides


def _has_unit_last_stride(memref_ty: ir.MemRefType) -> bool:
    if not memref_ty.has_static_shape or memref_ty.rank < 2:
        return False
    strides, _ = memref_ty.get_strides_and_offset()
    return bool(strides) and strides[-1] == 1


def _root_buffer(val: ir.Value) -> ir.Value:
    cur = val
    while True:
        down = cur.maybe_downcast()
        if not isinstance(down, ir.OpResult):
            return cur
        owner = getattr(down.owner, "operation", down.owner)
        if (
            owner.name
            in (
                "memref.reinterpret_cast",
                "memref.subview",
                "memref.cast",
                "memref.collapse_shape",
                "memref.expand_shape",
            )
            and len(owner.operands) >= 1
        ):
            cur = owner.operands[0]
            continue
        return cur


def _has_default_contraction_maps(op) -> bool:
    if "indexing_maps" not in op.attributes:
        return True
    maps_attr = ir.ArrayAttr(op.attributes["indexing_maps"])
    if len(maps_attr) != 3:
        return False
    ctx = op.context
    if op.name == "linalg.matmul":
        d0 = ir.AffineDimExpr.get(0, ctx)
        d1 = ir.AffineDimExpr.get(1, ctx)
        d2 = ir.AffineDimExpr.get(2, ctx)
        expected = [
            ir.AffineMap.get(3, 0, [d0, d2], ctx),
            ir.AffineMap.get(3, 0, [d2, d1], ctx),
            ir.AffineMap.get(3, 0, [d0, d1], ctx),
        ]
    elif op.name == "linalg.batch_matmul":
        d0 = ir.AffineDimExpr.get(0, ctx)
        d1 = ir.AffineDimExpr.get(1, ctx)
        d2 = ir.AffineDimExpr.get(2, ctx)
        d3 = ir.AffineDimExpr.get(3, ctx)
        expected = [
            ir.AffineMap.get(4, 0, [d0, d1, d3], ctx),
            ir.AffineMap.get(4, 0, [d0, d3, d2], ctx),
            ir.AffineMap.get(4, 0, [d0, d1, d2], ctx),
        ]
    else:
        return False
    actual = [ir.AffineMapAttr(maps_attr[i]).value for i in range(3)]
    return actual == expected


def _is_zero_attr(attr) -> bool:
    if isinstance(attr, ir.FloatAttr):
        return float(attr.value) == 0.0
    if isinstance(attr, ir.IntegerAttr):
        return int(attr.value) == 0
    return False


def _lookup_memref_global(module_op, sym_name: str):
    for region in module_op.regions:
        for block in region.blocks:
            for child in block.operations:
                op = child.operation
                if (
                    op.name == "memref.global"
                    and "sym_name" in op.attributes
                    and ir.StringAttr(op.attributes["sym_name"]).value
                    == sym_name
                ):
                    return op
    return None


def _is_zero_global_memref(val: ir.Value, module_op) -> bool:
    down = val.maybe_downcast()
    if not isinstance(down, ir.OpResult):
        return False
    owner = getattr(down.owner, "operation", down.owner)
    if owner.name != "memref.get_global" or "name" not in owner.attributes:
        return False
    sym = ir.FlatSymbolRefAttr(owner.attributes["name"]).value
    global_op = _lookup_memref_global(module_op, sym)
    if global_op is None or "initial_value" not in global_op.attributes:
        return False
    init_attr = global_op.attributes["initial_value"]
    if (
        not isinstance(init_attr, ir.DenseElementsAttr)
        or not init_attr.is_splat
    ):
        return False
    return _is_zero_attr(init_attr.get_splat_value())


def _is_zero_scalar_constant(val: ir.Value) -> bool:
    down = val.maybe_downcast()
    if not isinstance(down, ir.OpResult):
        return False
    owner = getattr(down.owner, "operation", down.owner)
    if owner.name != "arith.constant" or "value" not in owner.attributes:
        return False
    return _is_zero_attr(owner.attributes["value"])


def _same_full_zero_offset_buffer(lhs: ir.Value, rhs: ir.Value) -> bool:
    if lhs == rhs:
        return True
    if _root_buffer(lhs) != _root_buffer(rhs):
        return False
    if not (
        isinstance(lhs.type, ir.MemRefType)
        and isinstance(rhs.type, ir.MemRefType)
    ):
        return False
    lhs_ty = ir.MemRefType(lhs.type)
    rhs_ty = ir.MemRefType(rhs.type)
    if (
        not lhs_ty.has_static_shape
        or not rhs_ty.has_static_shape
        or lhs_ty.element_type != rhs_ty.element_type
        or math.prod(lhs_ty.shape) != math.prod(rhs_ty.shape)
    ):
        return False
    for val in (lhs, rhs):
        cur = val
        while True:
            ty = ir.MemRefType(cur.type)
            strides, offset = ty.get_strides_and_offset()
            if offset != 0 or list(strides) != _contiguous_strides(
                list(ty.shape)
            ):
                return False
            down = cur.maybe_downcast()
            if not isinstance(down, ir.OpResult):
                break
            owner = getattr(down.owner, "operation", down.owner)
            if owner.name in (
                "memref.reinterpret_cast",
                "memref.cast",
                "memref.collapse_shape",
                "memref.expand_shape",
            ):
                cur = owner.operands[0]
                continue
            break
    return True


def _find_zero_init_op(
    c_val: ir.Value, block_ops: list, consumer_idx: int, module_op
):
    c_root = _root_buffer(c_val)
    for idx in range(consumer_idx - 1, -1, -1):
        op = block_ops[idx]
        touches_c = any(_root_buffer(v) == c_root for v in op.operands) or any(
            v == c_root for v in op.results
        )
        if not touches_c:
            continue
        if (
            op.name
            in (
                "memref.reinterpret_cast",
                "memref.cast",
                "memref.collapse_shape",
                "memref.expand_shape",
            )
            and len(op.results) == 1
            and _same_full_zero_offset_buffer(op.results[0], c_val)
        ):
            continue
        if (
            op.name == "memref.copy"
            and len(op.operands) == 2
            and _same_full_zero_offset_buffer(op.operands[1], c_val)
            and _is_zero_global_memref(op.operands[0], module_op)
        ):
            return op
        if (
            op.name == "linalg.fill"
            and len(op.operands) == 2
            and _same_full_zero_offset_buffer(op.operands[1], c_val)
            and _is_zero_scalar_constant(op.operands[0])
        ):
            return op
        return None
    return None


def _erase_zero_init_op(zero_op) -> None:
    if zero_op is None:
        return
    src = zero_op.operands[0] if len(zero_op.operands) >= 1 else None
    zero_op.erase()
    if src is not None:
        down = src.maybe_downcast()
        if isinstance(down, ir.OpResult):
            owner = getattr(down.owner, "operation", down.owner)
            if owner.name == "memref.get_global" and not list(
                owner.results[0].uses
            ):
                owner.erase()


def sweep_unused_private_memref_globals(module_op) -> None:
    """Erase private memref.global constants with no remaining symbol uses."""
    referenced: set[str] = set()
    globals_to_check = []

    def visit(op):
        if op.name == "memref.global" and "sym_name" in op.attributes:
            vis = (
                ir.StringAttr(op.attributes["sym_visibility"]).value
                if "sym_visibility" in op.attributes
                else ""
            )
            if vis == "private":
                globals_to_check.append(op)
        elif op.name == "memref.get_global" and "name" in op.attributes:
            referenced.add(ir.FlatSymbolRefAttr(op.attributes["name"]).value)
        for region in op.regions:
            for block in region.blocks:
                for child in block.operations:
                    visit(child.operation)

    visit(module_op)
    for g_op in globals_to_check:
        sym = ir.StringAttr(g_op.attributes["sym_name"]).value
        if sym not in referenced:
            g_op.erase()


def _op_may_write_root(op, root: ir.Value) -> bool:
    if op.name in (
        "memref.extract_strided_metadata",
        "memref.reinterpret_cast",
        "memref.subview",
        "memref.cast",
        "memref.dim",
        "memref.alloc",
        "memref.get_global",
    ):
        return False
    if op.name == "memref.copy" and len(op.operands) == 2:
        return _root_buffer(op.operands[1]) == root
    if op.name == "linalg.fill" and len(op.operands) == 2:
        return _root_buffer(op.operands[1]) == root
    if op.name == "linalg.transpose" and len(op.operands) == 2:
        return _root_buffer(op.operands[1]) == root
    return any(_root_buffer(v) == root for v in op.operands)


def _match_ephemeral_transpose_rhs(
    b_val: ir.Value,
    matmul_op,
    block_ops: list,
    matmul_idx: int,
    *,
    is_batched: bool,
    batch: int,
    k_dim: int,
    n_dim: int,
    elem_ty: ir.Type,
):
    pos_map = {op: i for i, op in enumerate(block_ops)}
    down = b_val.maybe_downcast()
    if not isinstance(down, ir.OpResult):
        return None
    owner = getattr(down.owner, "operation", down.owner)

    rc_op = None
    alloc_op = None
    if owner.name == "memref.alloc" and owner in pos_map:
        alloc_op = owner
    elif (
        owner.name == "memref.reinterpret_cast"
        and owner in pos_map
        and len(owner.operands) == 1
    ):
        rc_ty = ir.MemRefType(b_val.type)
        rc_strides, rc_offset = rc_ty.get_strides_and_offset()
        expected_rc_strides = (
            [k_dim * n_dim, n_dim, 1] if is_batched else [n_dim, 1]
        )
        if (
            rc_offset != 0
            or list(rc_strides) != expected_rc_strides
            or len(list(b_val.uses)) != 1
        ):
            return None
        src_down = owner.operands[0].maybe_downcast()
        if not isinstance(src_down, ir.OpResult):
            return None
        cand_alloc = getattr(src_down.owner, "operation", src_down.owner)
        if cand_alloc.name != "memref.alloc" or cand_alloc not in pos_map:
            return None
        alloc_ty = ir.MemRefType(cand_alloc.results[0].type)
        al_strides, al_offset = alloc_ty.get_strides_and_offset()
        if (
            not alloc_ty.has_static_shape
            or alloc_ty.rank < 2
            or al_offset != 0
            or list(al_strides) != _contiguous_strides(list(alloc_ty.shape))
            or alloc_ty.shape[-2] != k_dim
            or alloc_ty.shape[-1] != n_dim
            or math.prod(alloc_ty.shape[:-2]) != batch
        ):
            return None
        rc_op = owner
        alloc_op = cand_alloc
    else:
        return None

    alloc_val = alloc_op.results[0]
    transpose_op = None
    dealloc_ops = []
    for use in alloc_val.uses:
        user = getattr(use.owner, "operation", use.owner)
        if user not in pos_map:
            return None
        if user == matmul_op:
            if rc_op is not None or use.operand_number != 1:
                return None
        elif rc_op is not None and user == rc_op:
            if use.operand_number != 0:
                return None
        elif user.name == "linalg.transpose":
            if (
                transpose_op is not None
                or len(user.operands) != 2
                or use.operand_number != 1
                or pos_map[user] >= matmul_idx
            ):
                return None
            transpose_op = user
        elif user.name == "memref.dealloc":
            if pos_map[user] <= matmul_idx:
                return None
            dealloc_ops.append(user)
        else:
            return None

    if transpose_op is None or "permutation" not in transpose_op.attributes:
        return None
    perm_attr = ir.DenseI64ArrayAttr(transpose_op.attributes["permutation"])
    perm = [int(perm_attr[i]) for i in range(len(perm_attr))]

    b_orig = transpose_op.operands[0]
    if not isinstance(b_orig.type, ir.MemRefType):
        return None
    b_orig_ty = ir.MemRefType(b_orig.type)
    if (
        not _has_unit_last_stride(b_orig_ty)
        or b_orig_ty.element_type != elem_ty
    ):
        return None
    rank = b_orig_ty.rank
    if rank < 2 or (is_batched and rank < 3):
        return None
    if perm != [*range(rank - 2), rank - 1, rank - 2]:
        return None
    if b_orig_ty.shape[-2] != n_dim or b_orig_ty.shape[-1] != k_dim:
        return None
    batch_dims = list(b_orig_ty.shape[:-2])
    if math.prod(batch_dims) != batch:
        return None

    b_root = _root_buffer(b_orig)
    t_idx = pos_map[transpose_op]
    for mid_idx in range(t_idx + 1, matmul_idx):
        if _op_may_write_root(block_ops[mid_idx], b_root):
            return None

    return {
        "b_orig": b_orig,
        "batch_dims": batch_dims,
        "alloc_op": alloc_op,
        "rc_op": rc_op,
        "transpose_op": transpose_op,
        "dealloc_ops": dealloc_ops,
    }


class _KernelBuilder:
    def __init__(
        self, elem_ty: ir.Type, vector_size: int, vector_type: str
    ) -> None:
        self.top_ip = ir.InsertionPoint.current
        self.index_ty = ir.IndexType.get()
        self.elem_ty = elem_ty
        self.scalable = vector_type == "scalable"
        if self.scalable:
            self.vec_ty = ir.VectorType.get(
                [vector_size], elem_ty, scalable=[True]
            )
        else:
            self.vec_ty = ir.VectorType.get([vector_size], elem_ty)
        self.vector_size = vector_size
        self.zero_scalar = arith.ConstantOp(
            elem_ty, ir.FloatAttr.get(elem_ty, 0.0)
        ).result
        self.zero_vec = arith.ConstantOp(
            self.vec_ty,
            ir.DenseElementsAttr.get_splat(
                self.vec_ty, ir.FloatAttr.get(elem_ty, 0.0)
            ),
        ).result
        self._idx_cache: dict[int, ir.Value] = {}
        self.c0 = self.idx(0)
        self.c1 = self.idx(1)
        vec_c = self.idx(vector_size)
        if self.scalable:
            vscale = ir.Operation.create(
                "vector.vscale", results=[self.index_ty]
            ).results[0]
            self.vl = arith.MulIOp(vec_c, vscale).result
        else:
            self.vl = vec_c
        self.add_kind = ir.Attribute.parse("#vector.kind<add>")
        self.reassoc = ir.Attribute.parse("#arith.fastmath<reassoc>")

    def idx(self, val: int) -> ir.Value:
        cached = self._idx_cache.get(val)
        if cached is None:
            with self.top_ip:
                cached = arith.ConstantOp(
                    self.index_ty, ir.IntegerAttr.get(self.index_ty, int(val))
                ).result
            self._idx_cache[val] = cached
        return cached


def _unflatten_batch(
    kb: _KernelBuilder, b_idx: ir.Value, batch_dims: list[int]
) -> list[ir.Value]:
    if not batch_dims:
        return []
    if len(batch_dims) == 1:
        return [kb.c0 if batch_dims[0] == 1 else b_idx]
    coords = [kb.c0] * len(batch_dims)
    rem = b_idx
    for pos in range(len(batch_dims) - 1, -1, -1):
        dim = batch_dims[pos]
        if dim == 1:
            coords[pos] = kb.c0
        elif pos == 0:
            coords[pos] = rem
        else:
            dim_c = kb.idx(dim)
            coords[pos] = arith.RemUIOp(rem, dim_c).result
            rem = arith.DivUIOp(rem, dim_c).result
    return coords


def _emit_transposed_dot_tile(
    kb: _KernelBuilder,
    a_val: ir.Value,
    b_orig: ir.Value,
    c_val: ir.Value,
    a_batch: list[ir.Value],
    b_batch: list[ir.Value],
    c_batch: list[ir.Value],
    m_rows: list[ir.Value],
    n_cols: list[ir.Value],
    k_vec_end: ir.Value,
    k_total: ir.Value,
    *,
    zero_init: bool,
) -> None:
    mr = len(m_rows)
    nr = len(n_cols)
    num_acc = mr * nr
    vec_loop = scf.ForOp(kb.c0, k_vec_end, kb.vl, [kb.zero_vec] * num_acc)
    with ir.InsertionPoint(vec_loop.body):
        k_iv = vec_loop.induction_variable
        accs = list(vec_loop.inner_iter_args)
        a_vecs = [
            vector.LoadOp(kb.vec_ty, a_val, [*a_batch, m_r, k_iv]).result
            for m_r in m_rows
        ]
        b_vecs = [
            vector.LoadOp(kb.vec_ty, b_orig, [*b_batch, n_c, k_iv]).result
            for n_c in n_cols
        ]
        next_accs = []
        for i in range(mr):
            for j in range(nr):
                next_accs.append(
                    vector.FMAOp(a_vecs[i], b_vecs[j], accs[i * nr + j]).result
                )
        scf.YieldOp(next_accs)

    sums = []
    for i in range(mr):
        for j in range(nr):
            red = vector.ReductionOp(
                kb.elem_ty,
                kb.add_kind,
                vec_loop.results[i * nr + j],
                fastmath=kb.reassoc,
            ).result
            if not zero_init:
                prev = memref.LoadOp(
                    c_val, [*c_batch, m_rows[i], n_cols[j]]
                ).result
                red = arith.AddFOp(red, prev).result
            sums.append(red)

    tail_loop = scf.ForOp(k_vec_end, k_total, kb.c1, sums)
    with ir.InsertionPoint(tail_loop.body):
        kt_iv = tail_loop.induction_variable
        t_accs = list(tail_loop.inner_iter_args)
        a_sc = [
            memref.LoadOp(a_val, [*a_batch, m_r, kt_iv]).result
            for m_r in m_rows
        ]
        b_sc = [
            memref.LoadOp(b_orig, [*b_batch, n_c, kt_iv]).result
            for n_c in n_cols
        ]
        next_t = []
        for i in range(mr):
            for j in range(nr):
                next_t.append(
                    mlir_math.FmaOp(a_sc[i], b_sc[j], t_accs[i * nr + j]).result
                )
        scf.YieldOp(next_t)

    for i in range(mr):
        for j in range(nr):
            memref.StoreOp(
                tail_loop.results[i * nr + j],
                c_val,
                [*c_batch, m_rows[i], n_cols[j]],
            )


def _emit_fused_transpose_b_matmul(
    a_val: ir.Value,
    b_orig: ir.Value,
    c_val: ir.Value,
    *,
    is_batched: bool,
    batch: int,
    b_batch_dims: list[int],
    m_dim: int,
    k_dim: int,
    n_dim: int,
    elem_ty: ir.Type,
    vector_size: int,
    vector_type: str,
    zero_init: bool,
) -> None:
    kb = _KernelBuilder(elem_ty, vector_size, vector_type)
    mr = 2 if isinstance(elem_ty, ir.F32Type) and m_dim >= 2 else 1
    nr = 4 if n_dim >= 4 else 1

    mc = 1 if m_dim == 1 else (16 if m_dim <= 128 else 32)
    nc = 16 if m_dim == 1 else 32
    m_blocks = (m_dim + mc - 1) // mc
    n_blocks = (n_dim + nc - 1) // nc
    mn_blocks = m_blocks * n_blocks
    total_tiles = batch * mn_blocks
    total_flops = 2 * batch * m_dim * k_dim * n_dim
    use_parallel = total_tiles > 1 and total_flops >= 131072

    c_m = kb.idx(m_dim)
    c_k = kb.idx(k_dim)
    c_n = kb.idx(n_dim)
    c_mc = kb.idx(mc)
    c_nc = kb.idx(nc)
    c_mr = kb.idx(mr)
    c_nr = kb.idx(nr)
    k_vec_end = arith.MulIOp(arith.DivUIOp(c_k, kb.vl).result, kb.vl).result

    if use_parallel:
        par_op = scf.ParallelOp([], [kb.c0], [kb.idx(total_tiles)], [kb.c1], [])
        kb.top_ip = ir.InsertionPoint(par_op)
        tile_body = par_op.region.blocks.append(kb.index_ty)
        tile_iv = tile_body.arguments[0]
    else:
        seq_op = scf.ForOp(kb.c0, kb.idx(total_tiles), kb.c1)
        kb.top_ip = ir.InsertionPoint(seq_op)
        tile_body = seq_op.body
        tile_iv = seq_op.induction_variable

    with ir.InsertionPoint(tile_body):
        if is_batched:
            c_mn_blocks = kb.idx(mn_blocks)
            b_iv = arith.DivUIOp(tile_iv, c_mn_blocks).result
            rem_iv = arith.RemUIOp(tile_iv, c_mn_blocks).result
            a_batch = [b_iv]
            b_batch = _unflatten_batch(kb, b_iv, b_batch_dims)
            c_batch = [b_iv]
        else:
            rem_iv = tile_iv
            a_batch = []
            b_batch = _unflatten_batch(kb, kb.c0, b_batch_dims)
            c_batch = []

        c_n_blocks = kb.idx(n_blocks)
        mb_iv = arith.DivUIOp(rem_iv, c_n_blocks).result
        nb_iv = arith.RemUIOp(rem_iv, c_n_blocks).result

        m_start = arith.MulIOp(mb_iv, c_mc).result
        m_end = arith.MinUIOp(arith.AddIOp(m_start, c_mc).result, c_m).result
        n_start = arith.MulIOp(nb_iv, c_nc).result
        n_end = arith.MinUIOp(arith.AddIOp(n_start, c_nc).result, c_n).result

        m_span = arith.SubIOp(m_end, m_start).result
        m_full_end = arith.AddIOp(
            m_start,
            arith.MulIOp(arith.DivUIOp(m_span, c_mr).result, c_mr).result,
        ).result
        n_span = arith.SubIOp(n_end, n_start).result
        n_full_end = arith.AddIOp(
            n_start,
            arith.MulIOp(arith.DivUIOp(n_span, c_nr).result, c_nr).result,
        ).result

        if nr > 1:
            n_loop = scf.ForOp(n_start, n_full_end, c_nr)
            with ir.InsertionPoint(n_loop.body):
                n0 = n_loop.induction_variable
                n_cols = [
                    n0 if j == 0 else arith.AddIOp(n0, kb.idx(j)).result
                    for j in range(nr)
                ]
                m_loop = scf.ForOp(m_start, m_full_end, c_mr)
                with ir.InsertionPoint(m_loop.body):
                    m0 = m_loop.induction_variable
                    m_rows = [
                        m0 if i == 0 else arith.AddIOp(m0, kb.idx(i)).result
                        for i in range(mr)
                    ]
                    _emit_transposed_dot_tile(
                        kb,
                        a_val,
                        b_orig,
                        c_val,
                        a_batch,
                        b_batch,
                        c_batch,
                        m_rows,
                        n_cols,
                        k_vec_end,
                        c_k,
                        zero_init=zero_init,
                    )
                    scf.YieldOp([])

                if mr > 1 and (m_dim % mr != 0 or mc % mr != 0):
                    mt_loop = scf.ForOp(m_full_end, m_end, kb.c1)
                    with ir.InsertionPoint(mt_loop.body):
                        _emit_transposed_dot_tile(
                            kb,
                            a_val,
                            b_orig,
                            c_val,
                            a_batch,
                            b_batch,
                            c_batch,
                            [mt_loop.induction_variable],
                            n_cols,
                            k_vec_end,
                            c_k,
                            zero_init=zero_init,
                        )
                        scf.YieldOp([])
                scf.YieldOp([])

        if nr == 1 or n_dim % nr != 0 or nc % nr != 0:
            nt_start = n_start if nr == 1 else n_full_end
            nt_loop = scf.ForOp(nt_start, n_end, kb.c1)
            with ir.InsertionPoint(nt_loop.body):
                n_col = nt_loop.induction_variable
                mt2_loop = scf.ForOp(m_start, m_end, kb.c1)
                with ir.InsertionPoint(mt2_loop.body):
                    _emit_transposed_dot_tile(
                        kb,
                        a_val,
                        b_orig,
                        c_val,
                        a_batch,
                        b_batch,
                        c_batch,
                        [mt2_loop.induction_variable],
                        [n_col],
                        k_vec_end,
                        c_k,
                        zero_init=zero_init,
                    )
                    scf.YieldOp([])
                scf.YieldOp([])

        if use_parallel:
            scf.ReduceOp([], 0)
        else:
            scf.YieldOp([])


def _emit_ordered_transpose_b_matmul(
    a_val: ir.Value,
    b_orig: ir.Value,
    c_val: ir.Value,
    *,
    is_batched: bool,
    batch: int,
    b_batch_dims: list[int],
    m_dim: int,
    k_dim: int,
    n_dim: int,
    elem_ty: ir.Type,
    vector_size: int,
    vector_type: str,
    effective_vl: int,
    zero_init: bool,
) -> None:
    """Fuse transposed RHS into L1 stack panels while preserving K FMA order."""
    kb = _KernelBuilder(elem_ty, vector_size, vector_type)
    kc = 64
    mc = 1 if m_dim == 1 else (64 if m_dim >= 256 else 32)
    n_mult = 4
    m_blocks = (m_dim + mc - 1) // mc
    est_nc = max(1, n_mult * effective_vl)
    est_n_blocks = (n_dim + est_nc - 1) // est_nc
    total_flops = 2 * batch * m_dim * k_dim * n_dim
    use_parallel = batch * m_blocks * est_n_blocks > 1 and total_flops >= 131072

    c_m = kb.idx(m_dim)
    c_k = kb.idx(k_dim)
    c_n = kb.idx(n_dim)
    c_mc = kb.idx(mc)
    nc_val = arith.MulIOp(kb.idx(n_mult), kb.vl).result
    n_blocks_val = arith.DivUIOp(
        arith.AddIOp(c_n, arith.SubIOp(nc_val, kb.c1).result).result,
        nc_val,
    ).result
    mn_blocks_val = arith.MulIOp(kb.idx(m_blocks), n_blocks_val).result
    total_tiles_val = (
        arith.MulIOp(kb.idx(batch), mn_blocks_val).result
        if is_batched
        else mn_blocks_val
    )

    if use_parallel:
        par_op = scf.ParallelOp([], [kb.c0], [total_tiles_val], [kb.c1], [])
        kb.top_ip = ir.InsertionPoint(par_op)
        tile_body = par_op.region.blocks.append(kb.index_ty)
        tile_iv = tile_body.arguments[0]
    else:
        seq_op = scf.ForOp(kb.c0, total_tiles_val, kb.c1)
        kb.top_ip = ir.InsertionPoint(seq_op)
        tile_body = seq_op.body
        tile_iv = seq_op.induction_variable

    single_k_block = k_dim <= kc

    def emit_slice(
        a_batch: list[ir.Value],
        b_batch: list[ir.Value],
        c_batch: list[ir.Value],
        m_start: ir.Value,
        m_end: ir.Value,
        n_start: ir.Value,
        n_vec_end: ir.Value,
        n_end: ir.Value,
        k0: ir.Value,
        k_end: ir.Value,
        first_k_zero: ir.Value | None,
        b_pack: ir.Value,
    ) -> None:
        k_len = arith.SubIOp(k_end, k0).result
        nv_loop = scf.ForOp(n_start, n_vec_end, kb.vl)
        with ir.InsertionPoint(nv_loop.body):
            n0 = nv_loop.induction_variable
            col_loop = scf.ForOp(kb.c0, kb.vl, kb.c1)
            with ir.InsertionPoint(col_loop.body):
                c_iv = col_loop.induction_variable
                n_src = arith.AddIOp(n0, c_iv).result
                kp_loop = scf.ForOp(kb.c0, k_len, kb.c1)
                with ir.InsertionPoint(kp_loop.body):
                    kp = kp_loop.induction_variable
                    k_src = (
                        kp if single_k_block else arith.AddIOp(k0, kp).result
                    )
                    b_el = memref.LoadOp(
                        b_orig, [*b_batch, n_src, k_src]
                    ).result
                    p_idx = arith.AddIOp(
                        arith.MulIOp(kp, kb.vl).result, c_iv
                    ).result
                    memref.StoreOp(b_el, b_pack, [p_idx])
                    scf.YieldOp([])
                scf.YieldOp([])

            m_loop = scf.ForOp(m_start, m_end, kb.c1)
            with ir.InsertionPoint(m_loop.body):
                m_r = m_loop.induction_variable
                if zero_init and single_k_block:
                    init_acc = kb.zero_vec
                elif zero_init and first_k_zero is not None:
                    if_op = scf.IfOp(first_k_zero, [kb.vec_ty], has_else=True)
                    with ir.InsertionPoint(if_op.then_block):
                        scf.YieldOp([kb.zero_vec])
                    with ir.InsertionPoint(if_op.else_block):
                        scf.YieldOp(
                            [
                                vector.LoadOp(
                                    kb.vec_ty, c_val, [*c_batch, m_r, n0]
                                ).result
                            ]
                        )
                    init_acc = if_op.results[0]
                else:
                    init_acc = vector.LoadOp(
                        kb.vec_ty, c_val, [*c_batch, m_r, n0]
                    ).result
                k_loop = scf.ForOp(kb.c0, k_len, kb.c1, [init_acc])
                with ir.InsertionPoint(k_loop.body):
                    kp = k_loop.induction_variable
                    k_iv = kp if single_k_block else arith.AddIOp(k0, kp).result
                    b_vec = vector.LoadOp(
                        kb.vec_ty,
                        b_pack,
                        [arith.MulIOp(kp, kb.vl).result],
                    ).result
                    a_bc = vector.BroadcastOp(
                        kb.vec_ty,
                        memref.LoadOp(a_val, [*a_batch, m_r, k_iv]).result,
                    ).result
                    scf.YieldOp(
                        [
                            vector.FMAOp(
                                a_bc, b_vec, k_loop.inner_iter_args[0]
                            ).result
                        ]
                    )
                vector.StoreOp(k_loop.results[0], c_val, [*c_batch, m_r, n0])
                scf.YieldOp([])
            scf.YieldOp([])

        nt_loop = scf.ForOp(n_vec_end, n_end, kb.c1)
        with ir.InsertionPoint(nt_loop.body):
            n_col = nt_loop.induction_variable
            ms_loop = scf.ForOp(m_start, m_end, kb.c1)
            with ir.InsertionPoint(ms_loop.body):
                m_r = ms_loop.induction_variable
                if zero_init and single_k_block:
                    init_s = kb.zero_scalar
                elif zero_init and first_k_zero is not None:
                    if_s = scf.IfOp(first_k_zero, [kb.elem_ty], has_else=True)
                    with ir.InsertionPoint(if_s.then_block):
                        scf.YieldOp([kb.zero_scalar])
                    with ir.InsertionPoint(if_s.else_block):
                        scf.YieldOp(
                            [
                                memref.LoadOp(
                                    c_val, [*c_batch, m_r, n_col]
                                ).result
                            ]
                        )
                    init_s = if_s.results[0]
                else:
                    init_s = memref.LoadOp(c_val, [*c_batch, m_r, n_col]).result
                ks_loop = scf.ForOp(k0, k_end, kb.c1, [init_s])
                with ir.InsertionPoint(ks_loop.body):
                    k_iv = ks_loop.induction_variable
                    a_s = memref.LoadOp(a_val, [*a_batch, m_r, k_iv]).result
                    b_s = memref.LoadOp(b_orig, [*b_batch, n_col, k_iv]).result
                    scf.YieldOp(
                        [
                            mlir_math.FmaOp(
                                a_s, b_s, ks_loop.inner_iter_args[0]
                            ).result
                        ]
                    )
                memref.StoreOp(
                    ks_loop.results[0], c_val, [*c_batch, m_r, n_col]
                )
                scf.YieldOp([])
            scf.YieldOp([])

    with ir.InsertionPoint(tile_body):
        if is_batched:
            b_iv = arith.DivUIOp(tile_iv, mn_blocks_val).result
            rem_iv = arith.RemUIOp(tile_iv, mn_blocks_val).result
            a_batch = [b_iv]
            b_batch = _unflatten_batch(kb, b_iv, b_batch_dims)
            c_batch = [b_iv]
        else:
            rem_iv = tile_iv
            a_batch = []
            b_batch = _unflatten_batch(kb, kb.c0, b_batch_dims)
            c_batch = []

        mb_iv = arith.DivUIOp(rem_iv, n_blocks_val).result
        nb_iv = arith.RemUIOp(rem_iv, n_blocks_val).result
        m_start = arith.MulIOp(mb_iv, c_mc).result
        m_end = arith.MinUIOp(arith.AddIOp(m_start, c_mc).result, c_m).result
        n_start = arith.MulIOp(nb_iv, nc_val).result
        n_end = arith.MinUIOp(arith.AddIOp(n_start, nc_val).result, c_n).result
        n_span = arith.SubIOp(n_end, n_start).result
        n_vec_end = arith.AddIOp(
            n_start,
            arith.MulIOp(arith.DivUIOp(n_span, kb.vl).result, kb.vl).result,
        ).result

        pack_ty = ir.MemRefType.get([ir.ShapedType.get_dynamic_size()], elem_ty)
        pack_elems = arith.MulIOp(kb.idx(min(kc, k_dim)), kb.vl).result
        b_pack = memref.AllocaOp(pack_ty, [pack_elems], [], alignment=64).result

        if single_k_block:
            emit_slice(
                a_batch,
                b_batch,
                c_batch,
                m_start,
                m_end,
                n_start,
                n_vec_end,
                n_end,
                kb.c0,
                c_k,
                None,
                b_pack,
            )
        else:
            c_kc = kb.idx(kc)
            k0_loop = scf.ForOp(kb.c0, c_k, c_kc)
            with ir.InsertionPoint(k0_loop.body):
                k0 = k0_loop.induction_variable
                k_end = arith.MinUIOp(arith.AddIOp(k0, c_kc).result, c_k).result
                first_k_zero = (
                    arith.CmpIOp(arith.CmpIPredicate.eq, k0, kb.c0).result
                    if zero_init
                    else None
                )
                emit_slice(
                    a_batch,
                    b_batch,
                    c_batch,
                    m_start,
                    m_end,
                    n_start,
                    n_vec_end,
                    n_end,
                    k0,
                    k_end,
                    first_k_zero,
                    b_pack,
                )
                scf.YieldOp([])

        if use_parallel:
            scf.ReduceOp([], 0)
        else:
            scf.YieldOp([])


def lower_transposed_and_zero_init_matmuls(
    module_op,
    *,
    vector_size: int,
    vector_type: str,
    effective_vl: int | None = None,
    matmul_vscale: int | None = None,
    allow_fp_reassoc: bool = False,
) -> None:
    """Fuse ephemeral transposed-RHS matmuls and elide zero-init stores."""
    del matmul_vscale
    if effective_vl is None:
        effective_vl = (
            vector_size * 2 if vector_type == "scalable" else vector_size
        )

    def visit_block(block):
        for child in list(block.operations):
            for region in child.operation.regions:
                for sub_block in region.blocks:
                    visit_block(sub_block)
        matmul_ops = [
            c.operation
            for c in block.operations
            if c.operation.name in ("linalg.matmul", "linalg.batch_matmul")
        ]
        for op in matmul_ops:
            if len(op.operands) < 3 or not _has_default_contraction_maps(op):
                continue
            a_val, b_val, c_val = op.operands[0], op.operands[1], op.operands[2]
            if not (
                isinstance(a_val.type, ir.MemRefType)
                and isinstance(b_val.type, ir.MemRefType)
                and isinstance(c_val.type, ir.MemRefType)
            ):
                continue
            a_ty = ir.MemRefType(a_val.type)
            b_ty = ir.MemRefType(b_val.type)
            c_ty = ir.MemRefType(c_val.type)
            elem_ty = c_ty.element_type
            if not (
                isinstance(elem_ty, (ir.F32Type, ir.F64Type))
                and a_ty.element_type == elem_ty
                and b_ty.element_type == elem_ty
                and _has_unit_last_stride(a_ty)
                and _has_unit_last_stride(c_ty)
                and b_ty.has_static_shape
            ):
                continue

            is_batched = op.name == "linalg.batch_matmul"
            if is_batched:
                if a_ty.rank != 3 or b_ty.rank != 3 or c_ty.rank != 3:
                    continue
                batch, m_dim, k_dim = a_ty.shape
                n_dim = c_ty.shape[2]
            else:
                if a_ty.rank != 2 or b_ty.rank != 2 or c_ty.rank != 2:
                    continue
                batch = 1
                m_dim, k_dim = a_ty.shape
                n_dim = c_ty.shape[1]

            if min(batch, m_dim, k_dim, n_dim) <= 0:
                continue

            block_ops = [c.operation for c in block.operations]
            try:
                idx = block_ops.index(op)
            except ValueError:
                continue

            matched = _match_ephemeral_transpose_rhs(
                b_val,
                op,
                block_ops,
                idx,
                is_batched=is_batched,
                batch=batch,
                k_dim=k_dim,
                n_dim=n_dim,
                elem_ty=elem_ty,
            )
            if matched is None:
                continue

            zero_op = _find_zero_init_op(c_val, block_ops, idx, module_op)
            with ir.InsertionPoint(op):
                if allow_fp_reassoc:
                    _emit_fused_transpose_b_matmul(
                        a_val,
                        matched["b_orig"],
                        c_val,
                        is_batched=is_batched,
                        batch=batch,
                        b_batch_dims=matched["batch_dims"],
                        m_dim=m_dim,
                        k_dim=k_dim,
                        n_dim=n_dim,
                        elem_ty=elem_ty,
                        vector_size=vector_size,
                        vector_type=vector_type,
                        zero_init=zero_op is not None,
                    )
                else:
                    _emit_ordered_transpose_b_matmul(
                        a_val,
                        matched["b_orig"],
                        c_val,
                        is_batched=is_batched,
                        batch=batch,
                        b_batch_dims=matched["batch_dims"],
                        m_dim=m_dim,
                        k_dim=k_dim,
                        n_dim=n_dim,
                        elem_ty=elem_ty,
                        vector_size=vector_size,
                        vector_type=vector_type,
                        effective_vl=effective_vl,
                        zero_init=zero_op is not None,
                    )

            op.erase()
            if matched["rc_op"] is not None:
                matched["rc_op"].erase()
            matched["transpose_op"].erase()
            for d_op in matched["dealloc_ops"]:
                d_op.erase()
            matched["alloc_op"].erase()
            _erase_zero_init_op(zero_op)

    for region in module_op.regions:
        for block in region.blocks:
            for child in block.operations:
                fn_op = child.operation
                if fn_op.name == "func.func":
                    for fn_region in fn_op.regions:
                        for fn_block in fn_region.blocks:
                            visit_block(fn_block)
