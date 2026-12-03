"""Stateless Philox-4x32-10 key derivation for the CPU ATen schemas."""
import buddy_mlir.ir as ir
from buddy_mlir.dialects import arith, tensor

from ._lanczos2d import _index, _loops


def _constant(kind, value):
    # Signless integer attributes can spell a bit pattern as signed.
    cutoff = 1 << (kind.width - 1)
    signed = value if value < cutoff else value - 2 * cutoff
    return arith.ConstantOp(kind, ir.IntegerAttr.get(kind, signed)).result


def _split(value, i32, i64):
    shift = _constant(i64, 32)
    return (
        arith.TruncIOp(i32, value).result,
        arith.TruncIOp(i32, arith.ShRUIOp(value, shift).result).result,
    )


def _rounds(seed, offset, i32, i64):
    key_a, key_b = _split(seed, i32, i64)
    low, high = _split(offset, i32, i64)
    zero = _constant(i32, 0)
    c0, c1, c2, c3 = low, high, zero, zero
    m0, m1 = (_constant(i64, val) for val in (0xD2511F53, 0xCD9E8D57))
    k0, k1 = (_constant(i32, val) for val in (0x9E3779B9, 0xBB67AE85))
    for round_index in range(10):
        r0 = arith.MulIOp(m0, arith.ExtUIOp(i64, c0).result).result
        r1 = arith.MulIOp(m1, arith.ExtUIOp(i64, c2).result).result
        lo0, hi0 = _split(r0, i32, i64)
        lo1, hi1 = _split(r1, i32, i64)
        c0, c1, c2, c3 = (
            arith.XOrIOp(arith.XOrIOp(hi1, c1).result, key_a).result,
            lo1,
            arith.XOrIOp(arith.XOrIOp(hi0, c3).result, key_b).result,
            lo0,
        )
        if round_index < 9:
            key_a = arith.AddIOp(key_a, k0).result
            key_b = arith.AddIOp(key_b, k1).result
    return c0, c1, c2, c3


def _key_bits(words, i64):
    def join(low, high):
        shifted = arith.ShLIOp(
            arith.ExtUIOp(i64, high).result, _constant(i64, 32)
        ).result
        return arith.OrIOp(arith.ExtUIOp(i64, low).result, shifted).result

    return join(words[0], words[1]), join(words[2], words[3])


def _integer_sign_cast(value, target_type):
    return ir.Operation.create(
        "builtin.unrealized_conversion_cast",
        operands=[value],
        results=[target_type],
    ).results[0]


def philox_key_split(node, symbol_table):
    key = symbol_table[(str(node.args[0]), 0)]
    return _derive_keys(key, tuple(node.tensor_meta["shape"]))


def _derive_keys(key, output_shape, folded=None):
    key_type = ir.RankedTensorType(key.type)
    shape = tuple(key_type.shape)
    dtype = key_type.element_type
    if str(dtype) != "ui64" or not shape or shape[-1] != 2:
        raise ValueError("Philox key must be uint64 with trailing extent two")
    if any(n < 0 for n in shape):
        raise NotImplementedError("Philox key needs static shapes")
    output = tensor.EmptyOp(output_shape, dtype).result
    if 0 in output_shape:
        return output
    i32, i64 = [ir.IntegerType.get_signless(width) for width in (32, 64)]

    def derive(positions, states):
        key_positions = positions[1:-1] if folded is None else positions[:-1]
        seed, offset = (
            _integer_sign_cast(
                tensor.ExtractOp(key, [*key_positions, _index(axis)]).result,
                i64,
            )
            for axis in (0, 1)
        )
        step = arith.IndexCastOp(i64, positions[0]).result if folded is None else folded
        offset = arith.AddIOp(offset, step).result
        left, right = _key_bits(_rounds(seed, offset, i32, i64), i64)
        first = arith.CmpIOp(
            arith.CmpIPredicate.eq, positions[-1], _index(0)
        ).result
        selected = _integer_sign_cast(
            arith.SelectOp(first, left, right).result, dtype
        )
        return [tensor.InsertOp(selected, states[0], list(positions)).result]

    bounds = [(_index(0), _index(extent), _index(1)) for extent in output_shape]
    return _loops(bounds, [output], derive)[0]

def philox_key_fold(node, symbol_table):
    key = symbol_table[(str(node.args[0]), 0)]
    data = node.args[1] if len(node.args) > 1 else node.kwargs["data"]
    if not isinstance(data, int):
        raise NotImplementedError("Philox scalar fold requires a static integer")
    folded = _constant(ir.IntegerType.get_signless(64), data % (1 << 64))
    return _derive_keys(key, tuple(node.tensor_meta["shape"]), folded)

def philox_key_fold_tensor(node, symbol_table):
    key = symbol_table[(str(node.args[0]), 0)]
    arg = node.args[1] if len(node.args) > 1 else node.kwargs["data"]
    data = symbol_table[(str(arg), 0)]
    ty = ir.RankedTensorType(data.type)
    if str(ty.element_type) != "ui64" or any(size != 1 for size in ty.shape):
        raise ValueError("Philox fold-in data must contain one uint64 value")
    value = tensor.ExtractOp(data, [_index(0)] * ty.rank).result
    return _derive_keys(key, tuple(node.tensor_meta["shape"]),
                        _integer_sign_cast(value, ir.IntegerType.get_signless(64)))
