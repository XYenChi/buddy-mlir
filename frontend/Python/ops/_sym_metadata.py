# ===- _sym_metadata.py --------------------------------------------------------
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
# Lowering helpers for ATen symbolic tensor metadata operators.
#
# ===---------------------------------------------------------------------------

import functools
import operator

import buddy_mlir.ir as ir
import torch
from buddy_mlir.dialects import arith, bufferization, memref, tensor


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    running = 1
    strides = [1] * len(shape)
    for idx in range(len(shape) - 1, -1, -1):
        strides[idx] = running
        running *= max(int(shape[idx]), 1)
    return tuple(strides)


def _resolve_sym_input_layout(node, symbol_table):
    input_name = str(node.args[0])
    input_tensor = symbol_table.get((input_name, 0))
    shape = tuple(int(d) for d in ir.RankedTensorType(input_tensor.type).shape)

    graph = getattr(node, "_graph", None)
    parent = graph.node_table.get(input_name) if graph is not None else None
    parent_meta = (
        parent.tensor_meta
        if parent is not None
        and isinstance(getattr(parent, "tensor_meta", None), dict)
        else {}
    )

    raw_stride = parent_meta.get("stride")
    if raw_stride is not None:
        stride = tuple(int(s) for s in raw_stride)
    else:
        stride = _contiguous_strides(shape)
    storage_offset = int(parent_meta.get("storage_offset", 0))
    return input_tensor, shape, stride, storage_offset


def _normalize_dim(dim: int, rank: int) -> int:
    raw_dim = int(dim)
    if rank == 0:
        raise IndexError(
            f"Dimension specified as {raw_dim} but tensor has no dimensions"
        )
    norm_dim = raw_dim + rank if raw_dim < 0 else raw_dim
    if norm_dim < 0 or norm_dim >= rank:
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[{-rank}, {rank - 1}], but got {raw_dim})"
        )
    return norm_dim


def _scalar_i64_const(value: int):
    i64_type = ir.IntegerType.get_signless(64)
    result_type = ir.RankedTensorType.get([], i64_type)
    attr = ir.DenseElementsAttr.get_splat(
        result_type, ir.IntegerAttr.get(i64_type, int(value))
    )
    return arith.ConstantOp(result_type, attr)


def _scalar_i1_const(value: bool):
    i1_type = ir.IntegerType.get_signless(1)
    result_type = ir.RankedTensorType.get([], i1_type)
    attr = ir.DenseElementsAttr.get_splat(
        result_type, ir.IntegerAttr.get(i1_type, int(bool(value)))
    )
    return arith.ConstantOp(result_type, attr)


def _dynamic_dim_i64(input_tensor, dim: int):
    input_type = ir.RankedTensorType(input_tensor.type)
    index_type = ir.IndexType.get()
    dim_index = arith.ConstantOp(index_type, int(dim)).result
    memref_type = ir.MemRefType.get(
        list(input_type.shape), input_type.element_type
    )
    input_memref = bufferization.ToBufferOp(memref_type, input_tensor).result
    size_index = memref.DimOp(input_memref, dim_index).result
    i64_type = ir.IntegerType.get_signless(64)
    return arith.IndexCastOp(i64_type, size_index).result


def sym_size_op(node, symbol_table):
    """Lower aten.sym_size.int to a rank-0 i64 tensor."""
    input_tensor, shape, _, _ = _resolve_sym_input_layout(node, symbol_table)
    dim = _normalize_dim(node.args[1], len(shape))
    if shape[dim] >= 0 and not ir.ShapedType.is_dynamic_size(shape[dim]):
        return _scalar_i64_const(shape[dim])
    i64_type = ir.IntegerType.get_signless(64)
    result_type = ir.RankedTensorType.get([], i64_type)
    return tensor.FromElementsOp(
        result_type, [_dynamic_dim_i64(input_tensor, dim)]
    )


def sym_stride_op(node, symbol_table):
    """Lower aten.sym_stride.int to a rank-0 i64 tensor."""
    _, shape, stride, _ = _resolve_sym_input_layout(node, symbol_table)
    dim = _normalize_dim(node.args[1], len(shape))
    return _scalar_i64_const(stride[dim])


def sym_numel_op(node, symbol_table):
    """Lower aten.sym_numel.default to a rank-0 i64 tensor."""
    input_tensor, shape, _, _ = _resolve_sym_input_layout(node, symbol_table)
    if all(d >= 0 and not ir.ShapedType.is_dynamic_size(d) for d in shape):
        numel = functools.reduce(operator.mul, shape, 1)
        return _scalar_i64_const(numel)
    i64_type = ir.IntegerType.get_signless(64)
    acc = arith.ConstantOp(i64_type, ir.IntegerAttr.get(i64_type, 1)).result
    for idx, d in enumerate(shape):
        if d >= 0 and not ir.ShapedType.is_dynamic_size(d):
            term = arith.ConstantOp(
                i64_type, ir.IntegerAttr.get(i64_type, int(d))
            ).result
        else:
            term = _dynamic_dim_i64(input_tensor, idx)
        acc = arith.MulIOp(acc, term).result
    result_type = ir.RankedTensorType.get([], i64_type)
    return tensor.FromElementsOp(result_type, [acc])


def sym_storage_offset_op(node, symbol_table):
    """Lower aten.sym_storage_offset.default to a rank-0 i64 tensor."""
    _, _, _, storage_offset = _resolve_sym_input_layout(node, symbol_table)
    return _scalar_i64_const(storage_offset)


def sym_is_contiguous_op(node, symbol_table):
    """Lower aten.sym_is_contiguous.default to a rank-0 i1 tensor."""
    _, shape, stride, _ = _resolve_sym_input_layout(node, symbol_table)
    if len(node.args) > 1 and node.args[1] is not None:
        memory_format = node.args[1]
    else:
        memory_format = (
            node.kwargs.get("memory_format")
            if node.kwargs
            else torch.contiguous_format
        )
        if memory_format is None:
            memory_format = torch.contiguous_format
    meta_view = torch.empty_strided(shape, stride, device="meta")
    is_contig = bool(
        torch.ops.aten.sym_is_contiguous.default(meta_view, memory_format)
    )
    return _scalar_i1_const(is_contig)
