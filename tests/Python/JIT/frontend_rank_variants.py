# RUN: %PYTHON %s
"""Numerical regressions for rank, sorter and adaptive-pool compatibility."""

import argparse
import json
import math

import torch
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.ops import tosa


class Call(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, *args):
        return self.fn(*args)


def compile_call(fn, args):
    exported = torch.export.export(Call(fn), args, strict=True)
    compiler = DynamoCompiler(primary_registry=tosa.ops_registry)
    compiler._compile_fx(exported.graph_module, list(args))
    return compiler.dynamo_run()(*args)


def check_kthvalue():
    count = 0
    for dtype in (torch.float32, torch.float64, torch.int32, torch.int64):
        for shape, axis, keepdim in (((3, 4), -1, False), ((2, 3, 4), 1, True)):
            x = (
                (torch.arange(torch.tensor(shape).prod()).reshape(shape) * 7)
                % 29
            ).to(dtype)
            original = x.clone()

            def fn(value, axis=axis, keepdim=keepdim):
                return torch.kthvalue(value, 2, dim=axis, keepdim=keepdim)

            expected = fn(x)
            actual = compile_call(fn, (x,))
            for a, e in zip(actual, expected):
                torch.testing.assert_close(a, e, rtol=0, atol=0)
            torch.testing.assert_close(x, original, rtol=0, atol=0)
            count += 1
    for pattern in ([float("nan"), 2, -1, float("nan")], [2, 2, 1, 1]):
        for k in (1, 4):
            x = torch.tensor([pattern, pattern], dtype=torch.float32)

            def fn(value, k=k):
                return torch.kthvalue(value, k, dim=1)

            values, indices = compile_call(fn, (x,))
            expected, _ = fn(x)
            torch.testing.assert_close(
                values, expected, rtol=0, atol=0, equal_nan=True
            )
            selected = torch.gather(x, 1, indices.unsqueeze(1)).squeeze(1)
            torch.testing.assert_close(
                values, selected, rtol=0, atol=0, equal_nan=True
            )
            count += 1
    # Slicing is inside the graph, so materialization and input preservation
    # are exercised rather than relying on a particular external memref ABI.
    x = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)

    def fn(value):
        return torch.kthvalue(value.transpose(0, 2), 2, dim=0)

    for a, e in zip(compile_call(fn, (x,)), fn(x)):
        torch.testing.assert_close(a, e, rtol=0, atol=0)
    count += 1
    return count


def check_searchsorted():
    count = 0
    for dtype in (torch.float32, torch.float64, torch.int64):
        for right in (False, True):
            seq = torch.tensor([3, 1, 2, 2, 5], dtype=dtype)
            sorter = torch.tensor([1, 2, 3, 0, 4])
            values = torch.tensor([[0, 2, 4], [3, 5, 6]], dtype=dtype)
            original = seq.clone()

            def fn(a, b, s, right=right):
                return torch.searchsorted(
                    a, b, sorter=s, right=right, out_int32=right
                )

            actual = compile_call(fn, (seq, values, sorter))[0]
            torch.testing.assert_close(
                actual, fn(seq, values, sorter), rtol=0, atol=0
            )
            torch.testing.assert_close(seq, original, rtol=0, atol=0)
            count += 1
    seq = torch.tensor([2.0, float("nan"), -1.0, float("inf")])
    sorter = torch.tensor([2, 0, 3, 1])
    query = torch.tensor([float("nan"), float("inf"), -1.0])
    for side in ("left", "right"):

        def fn(a, b, s, side=side):
            return torch.searchsorted(a, b, sorter=s, side=side)

        torch.testing.assert_close(
            compile_call(fn, (seq, query, sorter))[0],
            fn(seq, query, sorter),
            rtol=0,
            atol=0,
        )
        count += 1
    return count


def check_cholesky_inverse():
    count = 0
    for dtype in (torch.float32, torch.float64):
        for batch in ((2,), (2, 1)):
            for upper in (False, True):
                lower = torch.tensor(
                    [[2, 0, 0], [1, 3, 0], [-1, 2, 4]], dtype=dtype
                )
                lower_inv = torch.tensor(
                    [
                        [1 / 2, 0, 0],
                        [-1 / 6, 1 / 3, 0],
                        [5 / 24, -1 / 6, 1 / 4],
                    ],
                    dtype=dtype,
                )
                scales = torch.arange(
                    1, math.prod(batch) + 1, dtype=dtype
                ).reshape(*batch, 1, 1)
                batched_lower = lower * scales
                factor = (
                    batched_lower.mT.contiguous() if upper else batched_lower
                )
                # For A = L @ L.T, A^-1 = L^-T @ L^-1. The known triangular
                # inverse gives the same reference on builds without LAPACK.
                inverse_factor = lower_inv / scales
                expected = inverse_factor.mT @ inverse_factor
                original = factor.clone()

                def fn(value, upper=upper):
                    return torch.cholesky_inverse(value, upper=upper)

                actual = compile_call(fn, (factor,))[0]
                torch.testing.assert_close(
                    actual, expected, rtol=1e-5, atol=1e-6
                )
                if torch._C.has_lapack:
                    torch.testing.assert_close(
                        expected, fn(factor), rtol=1e-5, atol=1e-6
                    )
                torch.testing.assert_close(factor, original, rtol=0, atol=0)
                count += 1
    return count


def check_adaptive_pool():
    from torch._inductor.decomposition import decompositions

    count = 0
    adaptive_op = torch.ops.aten.adaptive_max_pool3d.default
    custom = {adaptive_op: lambda *args: NotImplemented}
    custom_compiler = DynamoCompiler(
        primary_registry=tosa.ops_registry, aot_autograd_decomposition=custom
    )
    assert custom_compiler._aot_autograd_decomposition is custom
    for shape, size in (
        ((1, 1, 4, 5, 6), [2, 2, 2]),
        ((2, 2, 4, 4, 4), [2, 2, 2]),
        ((2, 2, 3, 3), [3, 4, 4]),
    ):
        x = torch.arange(
            torch.tensor(shape).prod(), dtype=torch.float32
        ).reshape(shape)

        def fn(value, size=size):
            return torch.ops.aten.adaptive_max_pool3d.default(value, size)

        reference = fn(x)
        table = dict(decompositions)
        old = dict(table)
        compiler = DynamoCompiler(
            primary_registry=tosa.ops_registry, aot_autograd_decomposition=table
        )
        assert table == old, "caller decomposition dictionary was modified"
        graphs = compiler.importer(fn, x)
        assert len(graphs) == 1
        actual = compiler.dynamo_run()(x)
        for a, e in zip(actual, reference):
            torch.testing.assert_close(a, e, rtol=0, atol=0, equal_nan=True)
            assert a.stride() == e.stride(), (a.stride(), e.stride())
        count += 1
    return count


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--group",
        choices=[
            "kthvalue",
            "searchsorted",
            "cholesky_inverse",
            "adaptive_pool",
            "all",
        ],
        default="all",
    )
    group = parser.parse_args().group
    for name in (
        "kthvalue",
        "searchsorted",
        "cholesky_inverse",
        "adaptive_pool",
    ):
        if group in (name, "all"):
            total = globals()["check_" + name]()
            print(
                json.dumps({"group": name, "status": "pass", "cases": total}),
                flush=True,
            )
