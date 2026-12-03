# RUN: %PYTHON %s
"""Compare exact scatter and index reductions and their mutations with ATen."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend


def compare(target, start, dim, index, source, reduce, *, include_self=None):
    torch._dynamo.reset()
    compiler = DynamoCompiler()
    kwargs = {}
    if include_self is not None:
        kwargs["include_self"] = include_self
    mutable = target._schema.arguments[0].alias_info is not None
    out = any(arg.name == "out" for arg in target._schema.arguments)
    reference_start = start.clone()
    candidate = start.clone()

    if out:
        reference_out = torch.full_like(start, 17)
        candidate_out = reference_out.clone()

        def invoke(self, positions, values, dest):
            result = target(
                self, dim, positions, values, reduce=reduce, out=dest, **kwargs
            )
            return result, self.clone()

        expected, expected_self = invoke(
            reference_start, index, source, reference_out
        )
        compiled = torch.compile(
            invoke, backend=TorchCompileBackend(compiler), fullgraph=True
        )
        actual, actual_self = compiled(candidate, index, source, candidate_out)
        assert actual is candidate_out
        torch.testing.assert_close(candidate_out, reference_out, equal_nan=True)
    else:

        def invoke(self, positions, values):
            result = target(
                self, dim, positions, values, reduce=reduce, **kwargs
            )
            return result, self.clone()

        expected, expected_self = invoke(reference_start, index, source)
        compiled = torch.compile(
            invoke, backend=TorchCompileBackend(compiler), fullgraph=True
        )
        actual, actual_self = compiled(candidate, index, source)
        if mutable:
            assert actual is candidate
    assert len(compiler.imported_graphs) == 1
    torch.testing.assert_close(actual, expected, equal_nan=True)
    torch.testing.assert_close(actual_self, expected_self, equal_nan=True)
    torch.testing.assert_close(candidate, reference_start, equal_nan=True)


def main():
    at = torch.ops.aten
    initial = torch.tensor([[11.0, -8.0, 4.0, 6.0], [5.0, 2.0, 8.0, 1.0]])
    index = torch.tensor([[1, 1, 3], [0, 2, 0]])
    source = torch.tensor([[-3.0, 5.0, -6.0], [2.0, 4.0, -3.0]])
    legacy = (
        (at.scatter.reduce, source),
        (at.scatter.reduce_out, source),
        (at.scatter_.reduce, source),
        (at.scatter.value_reduce, 1.5),
        (at.scatter.value_reduce_out, 1.5),
        (at.scatter_.value_reduce, 1.5),
    )
    for target, value in legacy:
        for reduce in ("add", "multiply"):
            compare(target, initial, -1, index, value, reduce)

    for target in (
        at.scatter_reduce.two,
        at.scatter_reduce.two_out,
        at.scatter_reduce_.two,
    ):
        for include_self in (True, False):
            for reduce in ("sum", "prod", "mean", "amax", "amin"):
                compare(
                    target,
                    initial,
                    -1,
                    index,
                    source,
                    reduce,
                    include_self=include_self,
                )
    compare(
        at.scatter_reduce.two,
        initial.int(),
        -1,
        index,
        source.int(),
        "mean",
        include_self=True,
    )
    compare(
        at.scatter_reduce.two,
        initial,
        -1,
        index[:, :0],
        source[:, :0],
        "mean",
        include_self=False,
    )
    compare(
        at.scatter_reduce.two,
        torch.tensor(13.0),
        -1,
        torch.tensor(0),
        torch.tensor(-2.0),
        "mean",
        include_self=False,
    )

    column_index = torch.tensor([1, 1, 3], dtype=torch.int32)
    for target in (
        at.index_reduce.default,
        at.index_reduce.out,
        at.index_reduce_.default,
    ):
        for include_self in (True, False):
            for reduce in ("prod", "mean", "amax", "amin"):
                compare(
                    target,
                    initial.double(),
                    -1,
                    column_index,
                    source.double(),
                    reduce,
                    include_self=include_self,
                )
    line = torch.tensor([12.0, 4.0, float("nan"), -3.0])
    compare(
        at.index_reduce.default,
        line,
        0,
        column_index,
        torch.tensor([2.0, 5.0, 4.0]),
        "mean",
        include_self=False,
    )
    for dtype, initial_value in ((torch.float16, 2048), (torch.bfloat16, 256)):
        x = torch.tensor([initial_value, 42], dtype=dtype)
        repeated = torch.zeros(8, dtype=torch.int64)
        updates = torch.ones(8, dtype=dtype)
        compare(
            at.scatter_reduce.two,
            x,
            0,
            repeated,
            updates,
            "sum",
            include_self=True,
        )
        compare(at.scatter.value_reduce, x, 0, repeated, 1.0, "add")
    print("SCATTER_REDUCTION_JIT_PASS cases=74", flush=True)


if __name__ == "__main__":
    main()
