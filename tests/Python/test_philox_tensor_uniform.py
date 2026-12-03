# RUN: %PYTHON %s
"""Exact ATen CPU Philox Tensor overloads with dynamic keys and bounds."""

import itertools
import math

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def _call_for(target, writes_out):
    if writes_out:

        def call(source, key, low, high, destination):
            return target(source, key, low, high, out=destination)
    else:

        def call(source, key, low, high):
            return target(source, key, low, high)

    return call


def _arguments(dtype, profile, iteration):
    seed = (123, (1 << 64) - 1)[iteration]
    offset = (0, (1 << 64) - 2)[iteration]
    modifier = (0.0, 0.125)[iteration]
    if profile == "scalar":
        source = torch.full((), -17.0, dtype=dtype)
        key = torch.tensor([seed, offset], dtype=torch.uint64)
        low, high = torch.tensor(-1.0 + modifier), torch.tensor(2.0 + modifier)
    elif profile == "broadcast":
        source = torch.full((2, 5), -17.0, dtype=dtype)
        key = torch.tensor(
            [[[seed, offset]], [[seed ^ 0x180080000, (offset + 7) % 2**64]]],
            dtype=torch.uint64,
        )
        low = torch.tensor([[-1.125], [2.5]], dtype=torch.float64) + modifier
        high = torch.tensor([1.75, 2.75, 3.25, 4.0, 5.0], dtype=torch.float64)
    elif profile == "keys":
        source = torch.full((3, 2, 3), -17.0, dtype=dtype)
        key = torch.tensor(
            [[[[seed ^ (1 << 44), (offset + 11) % 2**64]], [[seed, offset]]]],
            dtype=torch.uint64,
        )
        low, high = torch.tensor(-2.0 - modifier), torch.tensor(1.0)
    elif profile == "transpose":
        source = torch.full((5, 2), -17.0, dtype=dtype).t()
        key = torch.tensor([seed, offset], dtype=torch.uint64)
        low, high = torch.tensor(-1.25 + modifier), torch.tensor(1.0625)
    elif profile == "empty":
        source = torch.empty((1, 0, 5), dtype=dtype)
        key = torch.tensor([seed, offset], dtype=torch.uint64)
        low, high = torch.tensor(-1.0), torch.tensor(1.0)
    else:
        source = torch.full((7,), -17.0, dtype=dtype)
        key = torch.tensor([seed, offset], dtype=torch.uint64)
        low = torch.tensor([-1.5, math.inf, -0.0, -2, 1, 1.25, 0.0]) + modifier
        high = torch.tensor([1.75, math.inf, 1, 1, 1, 2.25, 1.0])
    return source, key, low, high


def _equal(actual, expected):
    torch.testing.assert_close(
        actual, expected, rtol=0, atol=0, equal_nan=True, check_stride=True
    )
    zeros = expected == 0
    assert torch.equal(
        torch.signbit(actual[zeros]), torch.signbit(expected[zeros])
    )


def _with_out(args, *, writes_out):
    if not writes_out:
        return args
    out = torch.full_like(args[0], -73, memory_format=torch.contiguous_format)
    return (*args, out)


def _unit_args(args):
    source, key, low, high, *out = args
    return source, key, torch.zeros_like(low), torch.ones_like(high), *out


def _rescaled_result(actual, expected, unit, low, high):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.stride() == expected.stride()
    if actual.dtype in (torch.float16, torch.bfloat16):
        _equal(actual, expected)
        return 0

    low = low.to(actual.dtype).expand(actual.shape)
    width = high.to(actual.dtype).expand(actual.shape) - low
    separate = unit * width + low

    def fused(a, b, c):
        try:
            return math.fma(a, b, c)
        except ValueError:
            return float("nan")

    fused_values = torch.tensor(
        [
            fused(a, b, c)
            for a, b, c in zip(
                unit.reshape(-1).tolist(),
                width.reshape(-1).tolist(),
                low.reshape(-1).tolist(),
                strict=True,
            )
        ],
        dtype=actual.dtype,
    ).reshape(actual.shape)
    torch.testing.assert_close(
        actual, fused_values, rtol=0, atol=0, equal_nan=True
    )

    def same_bits(left, right):
        ty = torch.int64 if left.dtype == torch.float64 else torch.int32
        return (left.contiguous().view(ty) == right.contiguous().view(ty)) | (
            torch.isnan(left) & torch.isnan(right)
        )

    uses_fma = same_bits(expected, fused_values)
    uses_separate = same_bits(expected, separate)
    assert (uses_fma | uses_separate).all()
    return int((~uses_fma).sum().item())


def _one(target, kind, dtype, profile):
    torch._dynamo.reset()
    writes_out = kind == "Tensor_out"
    writes_input = kind == "inplace"
    function = _call_for(target, writes_out)
    compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
    compiled = torch.compile(
        function, backend=TorchCompileBackend(compiler), fullgraph=True
    )
    unfused = 0
    for iteration in range(2):
        reference = _with_out(
            _arguments(dtype, profile, iteration), writes_out=writes_out
        )
        native = _with_out(
            _arguments(dtype, profile, iteration), writes_out=writes_out
        )
        expected, actual = function(*reference), compiled(*native)
        native_unit = compiled(
            *_unit_args(
                _with_out(
                    _arguments(dtype, profile, iteration), writes_out=writes_out
                )
            )
        )
        expected_unit = function(
            *_unit_args(
                _with_out(
                    _arguments(dtype, profile, iteration), writes_out=writes_out
                )
            )
        )
        _equal(native_unit, expected_unit)
        unfused += _rescaled_result(
            actual, expected, expected_unit, reference[2], reference[3]
        )
        for index, (native_input, reference_input) in enumerate(
            zip(native, reference, strict=True)
        ):
            if (writes_input and index == 0) or (writes_out and index == 4):
                continue
            if native_input.is_floating_point():
                _equal(native_input, reference_input)
            else:
                assert torch.equal(native_input, reference_input)
        if writes_out:
            assert actual is native[-1]
        elif writes_input:
            assert actual is native[0]
        else:
            assert not torch._C._is_alias_of(actual, native[0])
    assert len(compiler.imported_graphs) == 1
    assert any(
        type(node).__name__ == "PhiloxUniformTensorOp"
        for node in compiler.imported_graphs[0].body
    )
    return unfused


def main():
    packet = getattr(torch.ops.aten, "_philox_uniform", None)
    if packet is None or getattr(packet, "Tensor", None) is None:
        print("PHILOX_TENSOR_NOT_REGISTERED")
        return
    variants = (
        (packet.Tensor, "Tensor"),
        (packet.Tensor_out, "Tensor_out"),
        (torch.ops.aten._philox_uniform_.Tensor, "inplace"),
    )
    kernels = 0
    failed = []
    reference_unfused = 0
    for (target, kind), dtype, profile in itertools.product(
        variants,
        (torch.float32, torch.float64, torch.float16, torch.bfloat16),
        ("scalar", "broadcast", "keys", "transpose", "empty", "bounds"),
    ):
        try:
            reference_unfused += _one(target, kind, dtype, profile)
        except Exception as error:
            from traceback import format_exc

            print(
                "PHILOX_CASE_FAIL",
                kind,
                dtype,
                profile,
                str(error)[:630],
                flush=True,
            )
            if not failed:
                print(format_exc(), flush=True)
            failed.append((kind, dtype, profile))
        else:
            print("PHILOX_CASE_PASS", kind, dtype, profile, flush=True)
            kernels += 1
    assert not failed, failed
    print(
        f"PHILOX_NATIVE_PASS kernels={kernels} calls={4 * kernels} "
        f"unit_exact={2 * kernels} reference_unfused_elements={reference_unfused}",
        flush=True,
    )


if __name__ == "__main__":
    main()
