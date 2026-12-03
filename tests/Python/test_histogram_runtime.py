# RUN: %PYTHON %s
"""Compare exact CPU ATen histogram overloads with native Buddy output."""

import os

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def cases(dtype):
    values = torch.tensor([-2, -1, -0.5, 0, 0.5, 1, 2, 3], dtype=dtype)
    weights = torch.tensor([1, 2, 0.5, 1.5, -1, 2.5, 5, 7], dtype=dtype)
    first = torch.tensor([-1, 0.5, 1.5, 2], dtype=dtype)
    second = torch.tensor([-2, -0.5, 1, 1.5, 3], dtype=dtype)
    coordinates = torch.stack((values, values.flip(0)), dim=1)
    return [
        (
            "histogram.bins_tensor",
            (values, first),
            {"weight": weights, "density": True},
        ),
        (
            "histogram.bin_ct",
            (values, 6),
            {"range": [-1, 2], "weight": weights},
        ),
        ("histogram.bin_ct", (values, 6), {"density": True}),
        (
            "_histogramdd_bin_edges.default",
            (coordinates, [3, 4]),
            {"range": [-1, 2, -2, 3]},
        ),
        ("_histogramdd_bin_edges.default", (coordinates, [3, 4]), {}),
        (
            "_histogramdd_from_bin_cts.default",
            (coordinates, [3, 4]),
            {"weight": weights},
        ),
        (
            "_histogramdd_from_bin_tensors.default",
            (coordinates, [first, second]),
            {"weight": weights, "density": True},
        ),
        (
            "histogramdd.default",
            (coordinates, [3, 4]),
            {"range": [-1, 2, -2, 3], "weight": weights, "density": True},
        ),
        (
            "histogramdd.int_bins",
            (coordinates, 4),
            {"weight": weights, "density": True},
        ),
        (
            "histogramdd.TensorList_bins",
            (coordinates, [first, second]),
            {"weight": weights},
        ),
        ("histogram.bin_ct", (values[:0], 6), {"density": True}),
        ("histogramdd.int_bins", (coordinates[:0], 4), {"density": True}),
        (
            "histogramdd.int_bins",
            (coordinates[:, :1].expand(-1, 2).t().contiguous().t(), 4),
            {},
        ),
    ]


def exact(name):
    packet, overload = name.rsplit(".", 1)
    return getattr(getattr(torch.ops.aten, packet), overload)


def compare(actual, expected):
    assert type(actual) is type(expected), (type(actual), type(expected))
    if isinstance(actual, (list, tuple)):
        assert len(actual) == len(expected)
        for got, wanted in zip(actual, expected):
            compare(got, wanted)
    else:
        torch.testing.assert_close(
            actual, expected, check_stride=True, equal_nan=True
        )


def check_case(name, arguments, options):
    target = exact(name)

    def call(source, *args, **kwargs):
        return target(source, *args, **kwargs)

    torch._dynamo.reset()
    compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
    compiled = torch.compile(
        call, backend=TorchCompileBackend(compiler), fullgraph=True
    )

    source, *rest = arguments
    for factor, offset in ((1.0, 0), (0.75, 0.125)):
        tensor = torch.empty_strided(
            source.shape, source.stride(), dtype=source.dtype
        )
        tensor.copy_(source * factor + offset)
        expected = call(tensor, *rest, **options)
        actual = compiled(tensor, *rest, **options)
        assert len(compiler.imported_graphs) == 1, compiler.imported_graphs
        operations = {
            getattr(node, "_torch_op", "")
            for node in compiler.imported_graphs[0].body
        }
        assert (
            "searchsorted.Tensor" in operations
            or name.startswith("_histogramdd_bin_edges.")
            or not tensor.numel()
        ), operations
        compare(actual, expected)
        if name == "histogram.bin_ct":
            torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
        elif name.startswith("_histogramdd_bin_edges."):
            for actual_edge, expected_edge in zip(
                actual, expected, strict=True
            ):
                torch.testing.assert_close(
                    actual_edge, expected_edge, rtol=0, atol=0
                )
        if name == "histogram.bins_tensor":
            assert not torch._C._is_alias_of(actual[1], rest[0])
        if name == "histogramdd.TensorList_bins":
            assert all(a is b for a, b in zip(actual[1], rest[0]))


def main():
    failed = []
    count = 0
    selection = os.getenv("HISTOGRAM_CASE", "")
    for dtype in (torch.float32, torch.float64):
        for index, (name, args, options) in enumerate(cases(dtype)):
            if selection and str(index) not in selection.split(","):
                continue
            try:
                check_case(name, args, options)
            except Exception as error:
                from traceback import format_exc

                print(
                    "HISTOGRAM_CASE_FAIL",
                    dtype,
                    index,
                    name,
                    type(error).__name__,
                    error,
                    flush=True,
                )
                print(format_exc(), flush=True)
                failed.append((str(dtype), index, name))
            else:
                print("HISTOGRAM_CASE_PASS", dtype, index, name, flush=True)
                count += 1
    assert not failed, failed
    print(
        f"HISTOGRAM_NATIVE_PASS kernels={count} calls={2 * count}", flush=True
    )


if __name__ == "__main__":
    main()
