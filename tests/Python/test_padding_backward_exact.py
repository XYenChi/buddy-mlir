# RUN: %PYTHON %s

"""Verify ordered ATen padding adjoints and public grad_input writes."""

import itertools
import math

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions

DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
    torch.complex64,
    torch.complex128,
)
FAMILIES = ("reflection", "replication")


def tensor_data(shape, dtype):
    values = torch.arange(math.prod(shape), dtype=torch.float64).reshape(shape)
    real = (values.remainder(17) - 7.0) * 0.145
    if dtype.is_complex:
        imag = (values.remainder(11) - 3.0) * 0.172
        real = torch.complex(real, imag)
    return real.to(dtype)


def as_channels_last(value):
    memory_format = (
        torch.channels_last if value.ndim == 4 else torch.channels_last_3d
    )
    return value.contiguous(memory_format=memory_format)


def profile(family, rank, geometry, dtype):
    spatial = (4, 3, 5)[:rank]
    if geometry == "unbatched":
        source = tensor_data((2, *spatial), dtype)
        padding = [1, 2, 0, 1, 1, 0][: 2 * rank]
    elif geometry == "empty_batch":
        source = tensor_data((0, 2, *spatial), dtype)
        padding = [0, 1, 1, 0, 1, 0][: 2 * rank]
    elif geometry == "crop":
        source = tensor_data((1, 2, *spatial), dtype)
        padding = [-1, 2, 1, -1, -1, 1][: 2 * rank]
    else:
        source = tensor_data((1, 3, *spatial), dtype)
        padding = (
            [7, 4, 5, 8, 6, 3]
            if family == "replication"
            else [2, 1, 1, 2, 3, 0]
        )[: 2 * rank]
    if geometry == "channels_last":
        source = as_channels_last(source)
    forward = getattr(torch.ops.aten, f"{family}_pad{rank}d").default
    gradient = tensor_data(forward(source, padding).shape, dtype)
    if geometry == "channels_last":
        gradient = as_channels_last(gradient)
    return gradient, source, padding


def compare(actual, expected):
    torch.testing.assert_close(
        actual, expected, rtol=0, atol=0, equal_nan=True, check_stride=True
    )
    if actual.is_complex():
        actual = torch.view_as_real(actual)
        expected = torch.view_as_real(expected)
    zeros = expected == 0
    torch.testing.assert_close(
        torch.signbit(actual[zeros]),
        torch.signbit(expected[zeros]),
        rtol=0,
        atol=0,
    )


def contract(family, rank, geometry, dtype, is_out):
    gradient, source, padding = profile(family, rank, geometry, dtype)
    packet = getattr(torch.ops.aten, f"{family}_pad{rank}d_backward")

    def call(gradient, source, *outputs):
        if is_out:
            return packet.grad_input(
                gradient, source, padding, grad_input=outputs[0]
            )
        return packet.default(gradient, source, padding)

    compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
    compiled = torch.compile(
        call, backend=TorchCompileBackend(compiler), fullgraph=True
    )
    for value in (gradient, gradient * -0.25):
        source_before = source.clone()
        gradient_before = value.clone()
        if is_out:
            eager = torch.full_like(source, -17)
            native = eager.clone()
            expected = call(value, source, eager)
            actual = compiled(value, source, native)
            assert actual is native and expected is eager
        else:
            expected = call(value, source)
            actual = compiled(value, source)
        compare(actual, expected)
        compare(source, source_before)
        compare(value, gradient_before)
    assert len(compiler.imported_graphs) == 1
    assert any(
        type(node).__name__ == "PaddingBackwardOp"
        for node in compiler.imported_graphs[0]._body
    )


def main():
    kernels = 0
    for family, rank, dtype, is_out in itertools.product(
        FAMILIES, (1, 2, 3), DTYPES, (False, True)
    ):
        geometries = ["unbatched", "crop", "empty_batch", "large_pad"]
        if rank != 1:
            geometries.append("channels_last")
        for geometry in geometries:
            try:
                contract(family, rank, geometry, dtype, is_out)
            except Exception as error:
                raise AssertionError(
                    (family, rank, geometry, dtype, is_out)
                ) from error
            kernels += 1
            print(
                f"PADDING_BACKWARD_CASE_PASS {family} rank={rank} {geometry} {dtype} out={is_out}",
                flush=True,
            )
    print(f"PADDING_BACKWARD_NATIVE_PASS kernels={kernels} calls={2 * kernels}")


if __name__ == "__main__":
    main()
