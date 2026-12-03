# RUN: %PYTHON %s

"""Validate indexed pooling gradients with overlapping winners."""

import itertools

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions

FAMILIES = (
    ("adaptive_max_pool2d", 2),
    ("adaptive_max_pool3d", 3),
    ("fractional_max_pool2d", 2),
    ("fractional_max_pool3d", 3),
    ("max_pool2d_with_indices", 2),
    ("max_pool3d_with_indices", 3),
)
DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def source_case(name, rank, dtype, batched):
    leading = [2, 2] if batched else [2]
    extent, winner = (6, 2) if name == "fractional_max_pool3d" else (5, 1)
    source = torch.zeros((*leading, *([extent] * rank)), dtype=dtype)
    source[(*([slice(None)] * len(leading)), *([winner] * rank))] = 7
    op = getattr(torch.ops.aten, name).default
    if name.startswith("adaptive"):
        pooled, indices = op(source, [3] * rank)
        args = []
    elif name.startswith("fractional"):
        kernel, output = [3] * rank, [3] * rank
        random_samples = torch.full(
            (leading[0] if batched else 1, 2, rank), 0.5, dtype=dtype
        )
        pooled, indices = op(source, kernel, output, random_samples)
        args = [kernel, output]
    else:
        args = [[3] * rank, [1] * rank, [1] * rank, [1] * rank, False]
        pooled, indices = op(source, *args)
    first = indices[(0,) * len(leading)]
    assert torch.unique(first).numel() < first.numel()
    value = (
        torch.arange(pooled.numel(), dtype=torch.float32) % 11
    ) * 0.1 - 0.45
    return value.reshape(pooled.shape).to(dtype), indices, source, args


def check(name, rank, dtype, batched, out):
    grad, indices, x, options = source_case(name, rank, dtype, batched)
    packet = getattr(torch.ops.aten, name + "_backward")

    def fn(grad, source, indices, *buffers):
        args = (grad, source, *options, indices)
        if out:
            return packet.grad_input(*args, grad_input=buffers[0])
        return packet.default(*args)

    table = {} if name == "max_pool2d_with_indices" else decompositions
    compiler = DynamoCompiler(aot_autograd_decomposition=table)
    run = torch.compile(
        fn, backend=TorchCompileBackend(compiler), fullgraph=True
    )
    for value in (grad, -grad * 0.5):
        if out:
            observed = torch.full_like(x, -17)
            expected = fn(value, x, indices, torch.full_like(x, -17))
            actual = run(value, x, indices, observed)
            assert actual is observed
        else:
            expected = fn(value, x, indices)
            actual = run(value, x, indices)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert len(compiler.imported_graphs) == 1
    assert any(
        type(node).__name__ == "IndexedMaxPoolBackwardOp"
        for node in compiler.imported_graphs[0]._body
    )


def main():
    kernels = 0
    for (family, rank), dtype, batched, out in itertools.product(
        FAMILIES, DTYPES, (False, True), (False, True)
    ):
        try:
            check(family, rank, dtype, batched, out)
        except Exception as error:
            raise AssertionError((family, dtype, batched, out)) from error
        print(
            f"INDEXED_POOL_BACKWARD_CASE_PASS {family} {dtype} {batched=} {out=}",
            flush=True,
        )
        kernels += 1
    print(
        f"INDEXED_POOL_BACKWARD_NATIVE_PASS kernels={kernels} calls={2 * kernels}",
        flush=True,
    )


if __name__ == "__main__":
    main()
