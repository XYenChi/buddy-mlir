# RUN: %PYTHON %s
"""Compare exact adaptive-pool and dense embedding gradients with ATen."""

import math

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def compare(target, args, *, check_out=False):
    expected = target(*args)
    torch._dynamo.reset()
    compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
    if check_out:
        target = target.overloadpacket.out

        def invoke(destination, *operands):
            return target(*operands, out=destination)

        out = torch.full_like(expected, 123)
        inputs = (out, *args)
    else:
        invoke = target
        inputs = args
    compiled = torch.compile(
        invoke, backend=TorchCompileBackend(compiler), fullgraph=True
    )
    actual = compiled(*inputs)
    assert len(compiler.imported_graphs) == 1
    if check_out:
        assert actual is out
        torch.testing.assert_close(out, expected)
    torch.testing.assert_close(actual, expected)
    return expected


def adaptive_pool():
    cases = (
        (2, (2, 2, 5, 7), (2, 3)),
        (2, (2, 2, 3), (4, 5)),
        (2, (1, 4, 8), (2, 4)),
        (3, (1, 2, 3, 5, 7), (2, 3, 4)),
        (3, (2, 2, 3, 4), (3, 4, 1)),
        (3, (0, 2, 3, 4, 5), (2, 3, 4)),
    )
    count = 0
    for dtype in (torch.float32, torch.float64):
        for dims, shape, size in cases:
            source = torch.empty(shape, dtype=dtype)
            full_shape = shape[:-dims] + size
            grad = (
                torch.arange(math.prod(full_shape), dtype=dtype).reshape(
                    full_shape
                )
                - 7
            ) / 11
            func = getattr(torch.nn.functional, f"adaptive_avg_pool{dims}d")
            target = getattr(
                torch.ops.aten, f"_adaptive_avg_pool{dims}d_backward"
            ).default
            if source.numel():
                reference = torch.zeros_like(source, requires_grad=True)
                func(reference, size).backward(grad)
                torch.testing.assert_close(reference.grad, target(grad, source))
            for out in (False, True) if dims == 2 else (False,):
                compare(target, (grad, source), check_out=out)
                count += 1
    print(f"ADAPTIVE_POOL_BACKWARD_JIT_PASS cases={count}", flush=True)


def embedding():
    at = torch.ops.aten
    cases = (
        (torch.tensor([[1, 0, 1], [3, 1, 0]], dtype=torch.int64), 5, 0),
        (torch.tensor([3, 3, 3, 1], dtype=torch.int32), 5, -1),
        (torch.tensor(2), 4, 2),
        (torch.empty((1, 0), dtype=torch.int64), 4, 1),
    )
    count = 0
    for dtype in (torch.float32, torch.float64):
        for index, weights, padding in cases:
            shape = (*index.shape, 3)
            grad = (
                torch.arange(math.prod(shape), dtype=dtype).reshape(shape) - 7
            ) / 9
            for scale in (False, True):
                args = (grad, index, weights, padding, scale)
                expect = compare(at.embedding_dense_backward.default, args)
                if padding >= 0:
                    assert torch.count_nonzero(expect[padding]).item() == 0
                count += 1
    grad = torch.tensor([[2.0, 3.0], [1.0, -2.0], [4.0, 6.0]])
    compare(
        at.embedding_backward.default,
        (grad, torch.tensor([1, 0, 1]), 4, 0, True, False),
    )
    print(f"EMBEDDING_BACKWARD_JIT_PASS cases={count + 1}", flush=True)


if __name__ == "__main__":
    adaptive_pool()
    embedding()
