# RUN: %PYTHON %s
"""Check exact masked softmax and GLU tangent ATen overloads on Buddy CPU."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend


def compare(target, args, *, out=False):
    torch._dynamo.reset()
    compiler = DynamoCompiler()
    expected = target(*args)
    if out:
        target = target.overloadpacket.out

        def wrapper(destination, *values):
            return target(*values, out=destination)

        destination = torch.empty_like(expected)
        runtime_args = (destination, *args)
    else:
        wrapper, runtime_args = target, args
    compiled = torch.compile(
        wrapper, backend=TorchCompileBackend(compiler), fullgraph=True
    )
    actual = compiled(*runtime_args)
    assert len(compiler.imported_graphs) == 1
    if out:
        assert actual is destination
    torch.testing.assert_close(actual, expected, equal_nan=True)


def check_masked():
    at = torch.ops.aten
    base = torch.linspace(-1, 2, 36).reshape(2, 2, 3, 3)
    attention = torch.tensor(
        [[True, True, True], [True, False, True], [True, False, False]]
    )
    padding = torch.tensor([[True, False, False], [True, True, True]])
    full = attention.expand_as(base)
    for dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
        value = base.to(dtype)
        for mask, dim, mask_type in (
            (attention, -1, 0),
            (padding, 2, 1),
            (full, 1, 2),
        ):
            compare(at._masked_softmax.default, (value, mask, dim, mask_type))
        value = torch.tensor(
            [[1.0, float("nan"), 2.0], [0.0, 1.0, 2.0]], dtype=dtype
        )
        mask = torch.tensor([[False, True, False], [True, True, True]])
        compare(at._masked_softmax.default, (value, mask, None, None), out=True)
        output = at._masked_softmax.default(value, mask, None, None)
        grad = torch.arange(6.0, dtype=dtype).reshape_as(value)
        compare(at._masked_softmax_backward.default, (grad, output, mask, 1))
        compare(
            at._masked_softmax_backward.default,
            (grad, output, mask, 1),
            out=True,
        )
    print("MASKED_SOFTMAX_JIT_PASS cases=24", flush=True)


def check_glu():
    at = torch.ops.aten
    for dtype in (torch.float32, torch.float64):
        x = torch.linspace(-10, 7, 24, dtype=dtype).reshape(2, 4, 3)
        tangent = torch.linspace(-2, 1, 24, dtype=dtype).reshape_as(x)
        for dim in (0, -2):
            activations = torch.nn.functional.glu(x, dim)
            compare(at.glu_jvp.default, (activations, x, tangent, dim))
            compare(
                at.glu_jvp.default, (activations, x, tangent, dim), out=True
            )
    print("GLU_JVP_JIT_PASS cases=8", flush=True)


if __name__ == "__main__":
    check_masked()
    check_glu()
