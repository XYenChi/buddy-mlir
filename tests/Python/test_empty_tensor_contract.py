# RUN: %PYTHON %s
"""Verify empty extents and rank adjustment in the native Buddy pipeline."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def check(call, *args, out=False):
    eager_inputs = tuple(x.clone() for x in args)
    native_inputs = tuple(x.clone() for x in args)
    expected = call(*eager_inputs)
    compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
    actual = torch.compile(
        call, backend=TorchCompileBackend(compiler), fullgraph=True
    )(*native_inputs)
    assert len(compiler.imported_graphs) == 1
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    if out:
        assert actual is native_inputs[-1]
        assert native_inputs[-1].shape == eager_inputs[-1].shape
    else:
        for arg, previous in zip(native_inputs, eager_inputs):
            torch.testing.assert_close(arg, previous, rtol=0, atol=0)
    return 1


def main():
    aten = torch.ops.aten
    value = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    empty = torch.empty((0, 3), dtype=torch.float32)
    same_out = torch.empty(0, dtype=value.dtype)
    calls = (
        check(lambda x: aten.tile.default(x, [0]), value)
        + check(lambda x: aten.tile.default(x, [0, 1, 4]), value)
        + check(lambda x: aten.tile.default(x, [2]), value)
        + check(lambda x: aten.tile.default(x, [3, 1]), empty)
        + check(lambda x: aten.repeat.default(x, [0, 1, 4]), value)
        + check(lambda x: aten.repeat.default(x, [2, 3]), value)
        + check(lambda x: aten.resize_.default(x, [2, 0]), value, out=True)
        + check(lambda x: aten.resize_.default(x, [0, 1]), empty, out=True)
        + check(
            lambda x: aten.cumulative_trapezoid.x(x, x, dim=1), value[:, :1]
        )
        + check(lambda x: aten.mul.Scalar(x, 0.5), empty)
        + check(
            lambda x: aten.empty_strided.default([0], [1], dtype=x.dtype), empty
        )
        + check(
            lambda x: aten.empty_strided.out([0], [1], out=x),
            same_out,
            out=True,
        )
    )
    print(f"EMPTY_TENSOR_NATIVE_CONTRACT_PASS calls={calls}")


if __name__ == "__main__":
    main()
