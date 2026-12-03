# RUN: %PYTHON %s
"""Verify Buddy JIT fake-quant values, bool masks and out writes against ATen."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend


def compare(target, args, *, out=None):
    torch._dynamo.reset()
    compiler = DynamoCompiler()
    if out is None:
        compiled = torch.compile(
            target, backend=TorchCompileBackend(compiler), fullgraph=True
        )
        expected = target(*args)
        actual = compiled(*args)
    else:

        def operation(*values):
            return target(*values[:-2], out0=values[-2], out1=values[-1])

        compiled = torch.compile(
            operation, backend=TorchCompileBackend(compiler), fullgraph=True
        )
        expected = operation(*args, *(tensor.clone() for tensor in out))
        actual = compiled(*args, *out)
        assert all(a is b for a, b in zip(actual, out))
    assert len(compiler.imported_graphs) == 1
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
    return actual


def samples(dtype):
    return torch.tensor(
        [
            float("nan"),
            float("inf"),
            -float("inf"),
            -1.125,
            -0.125,
            -0.0,
            0.125,
            0.375,
            1.125,
        ],
        dtype=dtype,
    )


def check_tensor():
    at = torch.ops.aten
    packet = at.fake_quantize_per_tensor_affine_cachemask
    for dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
        value = samples(dtype)
        out = (
            torch.empty_like(value),
            torch.empty_like(value, dtype=torch.bool),
        )
        compare(packet.default, (value, 0.25, 1, -3, 5))
        compare(packet.out, (value, 0.25, 1, -3, 5), out=out)

    packet = at._fake_quantize_per_tensor_affine_cachemask_tensor_qparams
    value = samples(torch.float32)
    for enabled in (0, 2, -1):
        scale = torch.tensor([0.3])
        zero_point = torch.tensor([2])
        flag = torch.tensor([enabled])
        result, mask = compare(
            packet.default, (value, scale, zero_point, flag, -3, 5)
        )
        if not enabled:
            assert mask.all()
            assert torch.equal(torch.signbit(result), torch.signbit(value))
    compare(
        packet.out,
        (value, scale, zero_point, flag, -3, 5),
        out=(
            torch.empty_like(value),
            torch.empty_like(value, dtype=torch.bool),
        ),
    )
    value = torch.tensor([0.125, 1.375, -2.0], dtype=torch.float64)
    res = compare(
        at._fake_quantize_learnable_per_tensor_affine.default,
        (value, torch.tensor([0.25]), torch.tensor([1.5]), -3, 5, 0.5),
    )
    assert res.dtype == torch.float64
    print("FAKE_QUANT_TENSOR_JIT_PASS cases=13", flush=True)


def check_channel():
    packet = torch.ops.aten.fake_quantize_per_channel_affine_cachemask
    for dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
        value = torch.stack((samples(dtype), samples(dtype).flip(0)), dim=1)
        scale = torch.tensor([0.25, 0.375])
        for zero_point in (
            torch.tensor([1, 2], dtype=torch.int32),
            torch.tensor([1.0, 2.5], dtype=torch.float32),
        ):
            compare(packet.default, (value, scale, zero_point, 1, -3, 5))
            out = (
                torch.empty_like(value),
                torch.empty_like(value, dtype=torch.bool),
            )
            compare(packet.out, (value, scale, zero_point, 1, -3, 5), out=out)
    learned = torch.ops.aten._fake_quantize_learnable_per_channel_affine
    value = torch.tensor([[-4.0, -1.625, 0.375, 4.0]]).expand(4, -1).clone()
    scale = torch.tensor([0.5, 0.75, 0.25, 0.125])
    zero_point = torch.tensor([-2.5, -1.5, 0.5, 1.6])
    compare(learned.default, (value, scale, zero_point, 0, -3, 2, 0.5))
    print("FAKE_QUANT_CHANNEL_JIT_PASS cases=17", flush=True)


def check_backward():
    at = torch.ops.aten
    grad = torch.arange(1.0, 7.0).reshape(2, 3)
    mask = torch.tensor([[True, False, True], [True, True, False]])
    for target in (
        at.fake_quantize_per_tensor_affine_cachemask_backward.default,
        at.fake_quantize_per_channel_affine_cachemask_backward.default,
    ):
        compare(target, (grad, mask))
        compare(target, (grad[:0], mask[:0]))
    print("FAKE_QUANT_BACKWARD_JIT_PASS cases=4", flush=True)


if __name__ == "__main__":
    check_tensor()
    check_channel()
    check_backward()
