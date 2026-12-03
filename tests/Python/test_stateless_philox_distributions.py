# RUN: %PYTHON %s
"""Exercise original stateless ATen normal and integer Philox on the CPU."""

import itertools
import sys

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def _call_for(target, writes_out, parameters):
    if writes_out:

        def call(source, key, dest):
            return target(source, key, *parameters, out=dest)
    else:

        def call(source, key, dest):
            return target(source, key, *parameters)

    return call


def _test(kind, packet, inplace, dtype_parameters, geometry):
    kernels = 0
    for (target, variant), (dtype, parameters) in itertools.product(
        (
            (packet.default, "functional"),
            (packet.out, "out"),
            (inplace.default, "inplace"),
        ),
        dtype_parameters,
    ):
        torch._dynamo.reset()
        compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
        call = _call_for(target, variant == "out", parameters)
        native = torch.compile(
            call,
            backend=TorchCompileBackend(compiler),
            fullgraph=True,
            dynamic=False,
        )
        for index in range(2):
            seed = (0xAAF11540C80658F0, (1 << 64) - 1)[index]
            offset = (2, (1 << 64) - 2)[index]
            key = torch.tensor(
                [[[seed, offset]], [[seed ^ (1 << 43), (offset + 17) % 2**64]]],
                dtype=torch.uint64,
            )
            shape = (2, 0) if geometry == "empty" else (2, 7)
            eager_self = torch.zeros(shape, dtype=dtype)
            native_self = torch.zeros(shape, dtype=dtype)
            eager_out = torch.zeros_like(eager_self)
            native_out = torch.zeros_like(native_self)
            expected = call(eager_self, key, eager_out)
            actual = native(native_self, key, native_out)
            if kind == "normal":
                torch.testing.assert_close(actual, expected, check_stride=True)
            else:
                assert actual.stride() == expected.stride()
                assert torch.equal(actual, expected), (
                    variant,
                    dtype,
                    parameters,
                    actual,
                    expected,
                )
            if variant == "out":
                assert actual is native_out
            elif variant == "inplace":
                assert actual is native_self
            else:
                assert not torch._C._is_alias_of(actual, native_self)
        assert len(compiler.imported_graphs) == 1
        assert any(
            type(node).__name__ == "PhiloxUniformTensorOp"
            for node in compiler.imported_graphs[0].body
        )
        kernels += 1
    return kernels


def normal():
    args = [
        (dtype, (-0.375, 1.25))
        for dtype in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        )
    ]
    aten = torch.ops.aten
    count = sum(
        _test(
            "normal", aten._philox_normal, aten._philox_normal_, args, geometry
        )
        for geometry in ("batched", "empty")
    )
    print(
        f"PHILOX_NORMAL_NATIVE_PASS kernels={count} calls={2 * count}",
        flush=True,
    )


def randint():
    args = []
    for dtype in (
        torch.uint8,
        torch.uint16,
        torch.uint32,
        torch.uint64,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        lo = 3 if torch.iinfo(dtype).min == 0 else -13
        args.extend(((dtype, (None, None)), (dtype, (lo, 117))))
    aten = torch.ops.aten
    count = _test(
        "randint", aten._philox_randint, aten._philox_randint_, args, "batched"
    )
    print(
        f"PHILOX_RANDINT_NATIVE_PASS kernels={count} calls={2 * count}",
        flush=True,
    )


if __name__ == "__main__":
    tests = {"normal": normal, "randint": randint}
    for name in sys.argv[1:] or tests:
        tests[name]()
