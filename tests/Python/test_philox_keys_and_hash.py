# RUN: %PYTHON %s
"""Exact CPU key operations, scalar Philox and hash_tensor through Buddy JIT."""

import itertools
import sys

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def _compile(call, expected_node):
    torch._dynamo.reset()
    compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
    native = torch.compile(
        call,
        backend=TorchCompileBackend(compiler),
        fullgraph=True,
        dynamic=False,
    )

    def verify():
        assert len(compiler.imported_graphs) == 1
        assert any(
            type(node).__name__ == expected_node
            for node in compiler.imported_graphs[0].body
        )

    return native, verify


def _key(index, *, batched=False, empty=False):
    base = (9249939, (1 << 64) - 2)[index]
    seed = (0x18515002AC284296, (1 << 64) - 1)[index]
    data = [[seed, base], [seed ^ (1 << 52), (base + 7) % 2**64]]
    if empty:
        return torch.empty((0, 2), dtype=torch.uint64)
    return torch.tensor(data if batched else data[0], dtype=torch.uint64)


def _key_function(kind):
    if kind == "split":

        def call(key, data):
            return torch.ops.aten._philox_key_split.default(key, 3)
    elif kind == "tensor":

        def call(key, data):
            return torch.ops.aten._philox_key_fold_in.Tensor(key, data)
    else:

        def call(key, data):
            return torch.ops.aten._philox_key_fold_in.default(key, -9)

    return call


def _same(actual, expected):
    assert actual.dtype == expected.dtype
    assert actual.stride() == expected.stride(), (
        actual.shape,
        actual.stride(),
        expected.stride(),
    )
    assert torch.equal(actual, expected), (actual, expected)


def test_keys():
    for kind, profile in itertools.product(
        ("split", "tensor", "default"), ("plain", "batched", "empty")
    ):
        call = _key_function(kind)
        native, verify = _compile(call, "PhiloxKeyOp")
        for index in range(2):
            key = _key(
                index, batched=profile == "batched", empty=profile == "empty"
            )
            data = torch.tensor([(1 << 64) - 1 - index], dtype=torch.uint64)
            actual = native(key, data)
            _same(actual, call(key, data))
            assert not torch._C._is_alias_of(actual, key)
        verify()
    print(
        "PHILOX_KEYS_NATIVE_PASS kernels=9 calls=18 exact_bits=18", flush=True
    )


def _uniform_function(target, out):
    if out:

        def call(source, key, target_tensor):
            return target(source, key, 0.0, 1.0, out=target_tensor)
    else:

        def call(source, key, target_tensor):
            return target(source, key, 0.0, 1.0)

    return call


def test_uniform_scalar():
    variants = (
        (torch.ops.aten._philox_uniform.default, "functional"),
        (torch.ops.aten._philox_uniform.out, "out"),
        (torch.ops.aten._philox_uniform_.default, "inplace"),
    )
    for (target, kind), dtype, profile in itertools.product(
        variants,
        (torch.float16, torch.bfloat16, torch.float32, torch.float64),
        ("transpose", "empty", "batched"),
    ):
        call = _uniform_function(target, kind == "out")
        native, verify = _compile(call, "PhiloxUniformTensorOp")
        if profile == "transpose":
            source = torch.full((5, 2), -17.0, dtype=dtype).t()
        elif profile == "empty":
            source = torch.empty((2, 0, 3), dtype=dtype)
        else:
            source = torch.full((2, 5), -17.0, dtype=dtype)
        for index in range(2):
            key = _key(index, batched=profile == "batched")
            if profile == "batched":
                key = key.unsqueeze(1)
            ref_self = source.clone()
            actual_self = source.clone()
            ref_out = torch.full_like(
                source, -55, memory_format=torch.contiguous_format
            )
            actual_out = torch.full_like(
                source, -55, memory_format=torch.contiguous_format
            )
            reference = call(ref_self, key, ref_out)
            actual = native(actual_self, key, actual_out)
            _same(actual, reference)
            if kind == "out":
                assert actual is actual_out
            elif kind == "inplace":
                assert actual is actual_self
            else:
                assert not torch._C._is_alias_of(actual, actual_self)
        verify()
    print(
        "PHILOX_SCALAR_NATIVE_PASS kernels=36 calls=72 exact_bits=72",
        flush=True,
    )


def _hash_function(out, selected, keep):
    if out:

        def call(value, buffer):
            return torch.ops.aten.hash_tensor.out(
                value, selected, keepdim=keep, out=buffer
            )
    else:

        def call(value, buffer):
            return torch.ops.aten.hash_tensor.default(
                value, selected, keepdim=keep
            )

    return call


def test_hash():
    dtypes = (
        torch.float32,
        torch.float64,
        torch.float16,
        torch.bfloat16,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.bool,
    )
    for out, dtype, (dims, keep) in itertools.product(
        (False, True), dtypes, (([], False), ([-1], True), ([0], False))
    ):
        call = _hash_function(out, dims, keep)
        native, verify = _compile(call, "HashTensorOp")
        for index in range(2):
            values = torch.tensor(
                [[-3, 1, 2], [0, -1, 3], [2, 3, -5], [4, 0, 1]]
            ).t()
            if index:
                values = values.flip((1,)) + 2
            input = values.to(dtype)
            if dtype.is_floating_point:
                input[0, 0] = -0.0 if index else float("inf")
                input[1, 1] = -float("inf") if index else -0.0
            result = torch.ops.aten.hash_tensor.default(
                input, dims, keepdim=keep
            )
            eager_out = torch.empty_like(result)
            native_out = torch.empty_like(result)
            expected = call(input, eager_out)
            actual = native(input, native_out)
            _same(actual, expected)
            assert actual.dtype == torch.uint64
            if out:
                assert actual is native_out
        verify()
    print(
        "HASH_UINT64_NATIVE_PASS kernels=60 calls=120 exact_bits=120",
        flush=True,
    )


if __name__ == "__main__":
    tests = {
        "keys": test_keys,
        "uniform": test_uniform_scalar,
        "hash": test_hash,
    }
    for name in sys.argv[1:] or tests:
        tests[name]()
