# RUN: %PYTHON %s
"""Preserve fused sequential accumulation and the initial mutable output."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions

ATEN = torch.ops.aten._compute_linear_combination


def check(source, coeff, initial=None, *, exact=False):
    torch._dynamo.reset()
    compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
    if initial is None:
        expected = ATEN.default(source, coeff)
        args = (source, coeff)
        invoke = ATEN.default
    else:
        expected = ATEN.out(source, coeff, out=initial.clone())
        destination = initial.clone()
        args = (source, coeff, destination)

        def invoke(x, weights, out):
            return ATEN.out(x, weights, out=out)

    unchanged_source, unchanged_coeff = source.clone(), coeff.clone()
    fn = torch.compile(
        invoke, backend=TorchCompileBackend(compiler), fullgraph=True
    )
    actual = fn(*args)
    assert len(compiler.imported_graphs) == 1
    assert any(
        type(node).__name__ == "FmaOp"
        for node in compiler.imported_graphs[0]._body
    )
    if initial is not None:
        assert actual is destination
    compare = {"rtol": 0, "atol": 0} if exact else {}
    torch.testing.assert_close(actual, expected, **compare)
    torch.testing.assert_close(source, unchanged_source, rtol=0, atol=0)
    torch.testing.assert_close(coeff, unchanged_coeff, rtol=0, atol=0)
    if initial is not None:
        second = torch.full_like(destination, -23)
        wanted = ATEN.out(source, coeff, out=second.clone())
        second_value = fn(source, coeff, second)
        assert second_value is second
        torch.testing.assert_close(second_value, wanted, **compare)
    return actual


def check_expand_copy_contract():
    inputs = (
        torch.tensor([[-0.0, 0.0, float("nan")]], dtype=torch.float64),
        torch.tensor(
            [[complex(-0.0, 0.0), complex(0.0, -0.0)]], dtype=torch.complex128
        ),
        torch.tensor([[0, 127, 255]], dtype=torch.uint8),
        torch.tensor([[-2, 0, 32767]], dtype=torch.int16),
        torch.tensor([[False, True]], dtype=torch.bool),
    )
    for value in inputs:
        target = (2, value.shape[1])

        def expand(x, shape=target):
            return torch.ops.aten.expand.default(x, shape)

        expected = expand(value)
        torch._dynamo.reset()
        compiler = DynamoCompiler()
        view = torch.compile(
            expand, backend=TorchCompileBackend(compiler), fullgraph=True
        )(value)
        assert view.data_ptr() == value.data_ptr()
        assert view.stride() == expected.stride()
        native = compiler.dynamo_run()(value)[0]
        torch.testing.assert_close(
            native, expected, equal_nan=True, rtol=0, atol=0
        )
        if value.is_complex():
            torch.testing.assert_close(
                torch.signbit(torch.view_as_real(native)),
                torch.signbit(torch.view_as_real(expected)),
            )
        elif value.is_floating_point():
            assert torch.signbit(native[0, :2]).tolist() == [True, False]
    print(f"EXPAND_COPY_CONTRACT_PASS cases={len(inputs)}", flush=True)


def main():
    count = 0
    for dtype in (
        torch.float32,
        torch.float64,
        torch.complex64,
        torch.complex128,
    ):
        component = (
            torch.float32
            if dtype in (torch.float32, torch.complex64)
            else torch.float64
        )
        coeff = torch.tensor([[0.9, 1.25], [0.2, -0.75]], dtype=component)
        x = torch.arange(12, dtype=component).reshape(3, 2, 2)
        for source in (x[:, 0, 0], x[:, 0, :], x.transpose(1, 2)):
            if dtype.is_complex:
                source = torch.complex(source, source + 1)
            initial = torch.full((2, *source.shape[1:]), 7, dtype=dtype)
            check(source, coeff)
            check(source, coeff, initial)
            count += 2
    for dtype, shift in ((torch.float32, 23), (torch.float64, 52)):
        step = 2**-shift
        x = torch.tensor([[1 + step]], dtype=dtype)
        coeff = torch.tensor([[1 + step]], dtype=dtype)
        initial = torch.tensor([[-(1 + 2 * step)]], dtype=dtype)
        assert (x * coeff + initial).item() == 0
        assert check(x, coeff, initial, exact=True).item() == step * step
        count += 1
    print(f"LINEAR_COMBINATION_JIT_PASS cases={count}", flush=True)


if __name__ == "__main__":
    check_expand_copy_contract()
    main()
