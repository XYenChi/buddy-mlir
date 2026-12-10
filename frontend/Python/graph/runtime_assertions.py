# ===- runtime_assertions.py ---------------------------------------------------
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
# Lower Torch assertion predicates and communicate failures across the JIT ABI.
#
# ===---------------------------------------------------------------------------

import math

import buddy_mlir.ir as ir
from buddy_mlir.dialects import arith, scf, tensor


def lower_assertion(node, symbol_table):
    from ..ops.linalg import _cast_copy_scalar

    argument = node.args[0] if node.args else node.kwargs["self"]
    value = symbol_table[(str(argument), 0)]
    shape = list(ir.RankedTensorType(value.type).shape)
    if any(ir.ShapedType.is_dynamic_size(dim) for dim in shape):
        raise NotImplementedError("Tensor assertion requires a static shape")

    bool_type = ir.IntegerType.get_signless(1)
    count = math.prod(shape)
    if count != 1:
        reason = "no values" if not count else "more than one value"
        return (
            arith.ConstantOp(bool_type, 0).result,
            f"Boolean value of Tensor with {reason} is ambiguous",
        )

    message = (
        node.args[1] if len(node.args) > 1 else node.kwargs.get("assert_msg")
    )
    if message is None:
        message = "Expected Tensor with single nonzero value, but got zero"
    if not message:
        message = "Assertion is failed"
    zero = arith.ConstantOp(ir.IndexType.get(), 0).result if shape else None
    scalar = tensor.ExtractOp(value, [zero] * len(shape)).result
    return _cast_copy_scalar(scalar, bool_type), message


def guard_function_results(block, outputs, conditions, payloads):
    """Keep later operations on the successful branch of each assertion.

    Status zero means success. Other statuses identify the first failed
    assertion in source order. When a failure can carry a value, the native
    diagnostic is a two-element i64 buffer for its code and lossless payload.
    A failure returns zero-sized placeholders for ranked results, and the JIT
    discards them before materializing any result.
    """
    returns_payload = any(payload is not None for payload in payloads)
    dtype = ir.IntegerType.get_signless(64 if returns_payload else 32)
    status_type = ir.RankedTensorType.get([2] if returns_payload else [], dtype)

    def diagnostic(code, payload=None):
        number = arith.ConstantOp(dtype, code).result
        values = [number]
        if returns_payload:
            if payload is None:
                payload = arith.ConstantOp(dtype, 0).result
            elif payload.type == ir.F64Type.get():
                payload = arith.BitcastOp(dtype, payload).result
            elif payload.type == ir.IntegerType.get_signless(1):
                payload = arith.ExtUIOp(dtype, payload).result
            elif payload.type != dtype:
                raise TypeError(
                    f"Unsupported runtime diagnostic type {payload.type}"
                )
            values.append(payload)
        return [tensor.FromElementsOp(status_type, values).result]

    dynamic = ir.ShapedType.get_dynamic_size()
    public_types = [
        ir.RankedTensorType.get([dynamic] * ty.rank, ty.element_type)
        for ty in (ir.RankedTensorType(value.type) for value in outputs)
    ]
    results = [
        tensor.CastOp(ty, value).result if value.type != ty else value
        for value, ty in zip(outputs, public_types)
    ] + diagnostic(0)

    result_types = [*public_types, status_type]

    for number, (condition, payload) in reversed(
        list(enumerate(zip(conditions, payloads), 1))
    ):
        anchor = condition.owner
        operations = [op.operation for op in block.operations]
        later = operations[operations.index(anchor) + 1 :]
        with ir.InsertionPoint(anchor):
            branch = scf.IfOp(condition, result_types, has_else=True)
        branch.operation.move_after(anchor)
        with ir.InsertionPoint(branch.then_block):
            yield_success = scf.YieldOp(results)
        for op in later:
            op.move_before(yield_success.operation)
        with ir.InsertionPoint(branch.else_block):
            placeholders = []
            for ty in public_types:
                empty = tensor.EmptyOp([0] * ty.rank, ty.element_type).result
                placeholders.append(
                    tensor.CastOp(ty, empty).result if ty.rank else empty
                )
            scf.YieldOp(placeholders + diagnostic(number, payload))
        results = list(branch.results)

    return results
