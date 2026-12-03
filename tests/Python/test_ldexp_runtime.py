# RUN: %PYTHON %s
"""Compare actual CPU ATen ldexp values and writable outputs with Buddy JIT."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions

ATEN = torch.ops.aten


def check(op, base, exponent, out_dtype=None):
    torch._dynamo.reset()
    compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
    reference_base = base.clone()
    actual_base = base.clone()
    if out_dtype is None:
        args_ref = (reference_base, exponent)
        args = (actual_base, exponent)
        invoke = op
    else:
        shape = torch.broadcast_shapes(base.shape, exponent.shape)

        def invoke(x, y, out):
            return op(x, y, out=out)

        args_ref = (
            reference_base,
            exponent,
            torch.full(shape, 73, dtype=out_dtype),
        )
        args = (actual_base, exponent, torch.full(shape, 73, dtype=out_dtype))
    expected = invoke(*args_ref)
    backend = TorchCompileBackend(compiler)
    actual = torch.compile(invoke, backend=backend, fullgraph=True)(*args)
    assert len(compiler.imported_graphs) == 1
    torch.testing.assert_close(actual, expected, equal_nan=True, rtol=0, atol=0)
    zero = expected == 0
    torch.testing.assert_close(
        torch.signbit(actual[zero]),
        torch.signbit(expected[zero]),
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        actual_base, reference_base, equal_nan=True, atol=0, rtol=0
    )
    if out_dtype is not None:
        assert actual is args[-1]
        torch.testing.assert_close(
            args[-1], args_ref[-1], equal_nan=True, atol=0, rtol=0
        )
    elif op is ATEN.ldexp_.default:
        assert actual is actual_base


def main():
    for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        base = torch.tensor(
            [0.0, -0.0, 1.0, -1.0, 0.5, float("inf"), float("nan")], dtype=dtype
        )
        exponent = torch.tensor(
            [2**32 + 3, 2**32 + 3, 2**31, 2**32 - 1, -5, -7, -7]
        )
        check(ATEN.ldexp.Tensor, base, exponent)
        check(ATEN.ldexp_.default, base, exponent)
        check(ATEN.ldexp.out, base, exponent, dtype)
    x = torch.tensor([[1.0], [2.0]], dtype=torch.float64)
    check(ATEN.ldexp.Tensor, x, torch.tensor([-1074, -1073, 3]))
    x = torch.tensor([[1.0], [2.0]], dtype=torch.float32)
    check(
        ATEN.ldexp.Tensor, x, torch.tensor([-149, -148, 3], dtype=torch.int32)
    )
    x = torch.tensor([1.0, 2.0, 4.0, 0.0])
    check(ATEN.ldexp.Tensor, x, torch.tensor([0.25, -2.0, 2.5, 256.0]))
    check(ATEN.ldexp.Tensor, x, torch.tensor(2.0, dtype=torch.float64))
    check(ATEN.ldexp.Tensor, torch.tensor([1, 2]), torch.tensor([3, -3]))
    print("LDEXP_NATIVE_PASS cases=17", flush=True)

    # A mismatched out dtype takes ATen's power-and-multiply path. Include
    # exponent overflow and zero so using the native ldexp path is observable.
    for source, dest in (
        (torch.float32, torch.float64),
        (torch.float64, torch.float32),
    ):
        base = torch.tensor([0.0, 1.0, 2.0], dtype=source)
        exponent = torch.tensor([2**32 + 4, -(2**31), 2**32 + 4])
        check(ATEN.ldexp.out, base, exponent, dest)
        check(ATEN.ldexp.out, base, torch.tensor([3, -1, -4]), dest)
    print("LDEXP_MIXED_OUT_PASS cases=4", flush=True)


if __name__ == "__main__":
    main()
