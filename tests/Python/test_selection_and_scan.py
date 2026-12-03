# RUN: %PYTHON %s
"""Exercise ATen slicing, materialized copies and stable prefix reductions."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend


def compile_and_compare(function, argument):
    compiler = DynamoCompiler()
    compiled = torch.compile(
        function, backend=TorchCompileBackend(compiler), fullgraph=True
    )
    actual = compiled(argument)
    torch.testing.assert_close(actual, function(argument), equal_nan=True)
    assert len(compiler.imported_graphs) == 1
    return actual


def reduced(x):
    return torch.ops.aten._aminmax.dim(x, -1, True)


def selected(x):
    return torch.ops.aten.select.int(x, -2, -1)


def selected_column(x):
    return torch.ops.aten.select.int(x, -1, -2)


def selected_copy(x):
    return torch.ops.aten.select_copy.int(x, -2, 0)


def sliced_copy(x):
    return torch.ops.aten.slice_copy.Tensor(x, -1, -5, 15, 2)


def detached_copy(x):
    return torch.ops.aten.detach_copy.default(x)


def test_selection():
    x = torch.arange(24, dtype=torch.float32).reshape(4, 6)
    compile_and_compare(reduced, x)
    compile_and_compare(selected, x)
    compile_and_compare(selected_column, x)
    for function in (selected_copy, sliced_copy, detached_copy):
        result = compile_and_compare(function, x)
        assert result.is_contiguous()
        assert (
            result.untyped_storage().data_ptr()
            != x.untyped_storage().data_ptr()
        )


def prefix_columns(x):
    return torch.ops.aten._logcumsumexp.default(x, -1)


def prefix_rows(x):
    return torch.ops.aten.logcumsumexp.default(x, 0)


def test_logcumsumexp():
    x = torch.tensor(
        [
            [-float("inf"), -float("inf"), -1024.0, -1030.0, -1024.0],
            [1024.0, 1023.0, float("inf"), float("inf"), float("nan")],
        ],
        dtype=torch.float64,
    )
    for dtype in (torch.float32, torch.float64):
        compile_and_compare(prefix_columns, x.to(dtype))
        compile_and_compare(prefix_rows, x.to(dtype))


def inclusive_float_range(anchor):
    return (
        torch.ops.aten.range.step(2.5, -0.5, -0.75, dtype=anchor.dtype) + anchor
    )


def inclusive_int_range(anchor):
    return torch.ops.aten.range.default(2, 5, dtype=anchor.dtype) + anchor


def scaled_add_relu(vector):
    return torch.ops.aten._add_relu.Scalar(vector, 2.0, -0.75)


def integral_add_relu(vector):
    return torch.ops.aten._add_relu.Scalar(vector, 2, 1.5)


def test_range_and_add_relu():
    for dtype in (torch.float32, torch.float64):
        compile_and_compare(
            inclusive_float_range, torch.tensor(1.0, dtype=dtype)
        )
        compile_and_compare(
            scaled_add_relu,
            torch.tensor(
                [-float("inf"), -0.0, 2.0, float("inf"), float("nan")],
                dtype=dtype,
            ),
        )
    compile_and_compare(inclusive_int_range, torch.tensor(1, dtype=torch.int64))
    compile_and_compare(
        integral_add_relu,
        torch.tensor([2**31 - 1, -2, -3, 0], dtype=torch.int32),
    )


if __name__ == "__main__":
    test_selection()
    test_logcumsumexp()
    test_range_and_add_relu()
    print("SELECTION_AND_SCAN_JIT_PASS cases=16", flush=True)
