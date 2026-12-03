# RUN: %PYTHON %s
"""Cover original sort overloads, axes, index order and input immutability."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def assert_values(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    if expected.is_floating_point():
        zeros = expected == 0
        torch.testing.assert_close(
            torch.signbit(actual[zeros]), torch.signbit(expected[zeros])
        )


def check(invoke, source, *, destination=None):
    original = source.clone()
    compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
    compiled = torch.compile(
        invoke, backend=TorchCompileBackend(compiler), fullgraph=True
    )
    if destination is None:
        expected = invoke(source)
        actual = compiled(source)
        if isinstance(expected, tuple):
            assert len(actual) == len(expected)
            for a, e in zip(actual, expected):
                assert_values(a, e)
        else:
            assert_values(actual, expected)
    else:
        expected = invoke(source, destination.clone())
        actual = compiled(source, destination)
        assert actual is destination
        assert_values(actual, expected)
    assert_values(source, original)
    assert len(compiler.imported_graphs) == 1


def main():
    aten = torch.ops.aten
    x = torch.tensor([[4.0, 1.0], [-2.0, 5.0], [3.0, -1.0]])
    signed_zero = torch.tensor(
        [[float("nan"), 0.0, -0.0], [float("nan"), float("inf"), float("-inf")]]
    )
    count = 0
    for value, dim in (
        (x, 0),
        (x, -1),
        (x.T, -2),
        (x.reshape(1, 3, 2).expand(2, 3, 2), 1),
        (x.flatten(), -1),
        (x[0, 0], 0),
        (x[:0], 0),
        (signed_zero, 1),
        (signed_zero, 0),
        (torch.tensor([[False, True], [True, False]]), 0),
        (torch.tensor([254, 0, 128, 1], dtype=torch.uint8), 0),
        (torch.tensor([5, -1, 9, 0], dtype=torch.int64), -1),
    ):
        for descending in (False, True):

            def stable(t, dim=dim, descending=descending):
                return aten.sort.stable(
                    t, stable=True, dim=dim, descending=descending
                )

            check(stable, value)
            count += 1

    def msort_out(t, out):
        return aten.msort.out(t, out=out)

    def argsort_out(t, out):
        return aten.argsort.stable_out(
            t, stable=True, dim=0, descending=True, out=out
        )

    check(msort_out, x, destination=torch.full_like(x, -7))
    check(argsort_out, x, destination=torch.full_like(x, -1, dtype=torch.int64))
    print(f"SORT_JIT_AXIS_CONTRACT_PASS cases={count + 2}")


if __name__ == "__main__":
    main()
