# RUN: %PYTHON %s
"""Exercise CPU logspace endpoint casts, real/complex pow and output writes."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions

PROFILES = (
    (torch.float32, 0, -0.37, 1.22, 10.0),
    (torch.float64, 1, -0.37, 1.22, 0.4),
    (torch.float32, 5, -0.37, 1.22, 10.0),
    (torch.float64, 13, -0.37, 1.22, 0.4),
    (torch.float64, 9, -2.0, 2.0, -2.0),
    (torch.float32, 5, -1.0, 1.0, 0.0),
    (torch.float16, 11, -0.12, 0.21, 2.3),
    (torch.bfloat16, 11, -0.12, 0.21, 2.3),
    (torch.int64, 5, 0.0, 2.0, 2.0),
    (torch.complex64, 7, -0.12 + 0.4j, 0.21 - 0.3j, 2.3),
    (torch.complex128, 7, -0.12 + 0.4j, 0.21 - 0.3j, 2.3),
    (torch.complex64, 7, -0.12 + 0.4j, 0.21 - 0.3j, -2.3),
    (torch.complex128, 7, -0.12 + 0.4j, 0.21 - 0.3j, 0.0),
    (torch.complex64, 1, -0.12 + 0.4j, 0.21 - 0.3j, -2.3),
    (torch.complex128, 1, -0.12 + 0.4j, 0.21 - 0.3j, 2.3),
    (torch.float64, 5, float("inf"), 2.0, 1.5),
)
OVERLOADS = (
    "default",
    "Tensor_Tensor",
    "Tensor_Scalar",
    "Scalar_Tensor",
    "out",
    "Tensor_Tensor_out",
    "Tensor_Scalar_out",
    "Scalar_Tensor_out",
)


def assert_values(actual, expected):
    if expected.is_complex():
        actual = torch.view_as_real(actual.resolve_conj())
        expected = torch.view_as_real(expected.resolve_conj())
    torch.testing.assert_close(actual, expected, equal_nan=True)
    if expected.is_floating_point():
        zeros = (expected == 0) & (actual == 0)
        torch.testing.assert_close(
            torch.signbit(actual[zeros]), torch.signbit(expected[zeros])
        )


def check(overload, profile):
    dtype, steps, start, end, base = profile
    endpoint_type = dtype if dtype.is_complex else torch.float64
    marks = overload.removesuffix("_out")
    starts_tensor = marks.startswith("Tensor_")
    ends_tensor = marks.endswith("_Tensor")
    target = getattr(torch.ops.aten.logspace, overload)
    is_out = overload.endswith("out")

    def call(*args):
        if is_out:
            return target(*args[:-1], steps, base, out=args[-1])
        return target(*args, steps, base, dtype=dtype)

    compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
    compiled = torch.compile(
        call, backend=TorchCompileBackend(compiler), fullgraph=True
    )
    iterations = (0.0, 0.5) if starts_tensor or ends_tensor else (0.0,)
    for offset in iterations:
        a = (
            torch.tensor(start + offset, dtype=endpoint_type)
            if starts_tensor
            else start
        )
        b = (
            torch.tensor(end - offset, dtype=endpoint_type)
            if ends_tensor
            else end
        )
        args = (a, b)
        modified = tuple(t for t in args if isinstance(t, torch.Tensor))
        snapshots = tuple(t.clone() for t in modified)
        if is_out:
            actual_buffer = torch.full((steps,), -17, dtype=dtype)
            eager_buffer = actual_buffer.clone()
            expected = call(*args, eager_buffer)
            actual = compiled(*args, actual_buffer)
            assert actual is actual_buffer
        else:
            expected = call(*args)
            actual = compiled(*args)
        assert_values(actual, expected)
        for tensor, before in zip(modified, snapshots):
            assert_values(tensor, before)
    assert len(compiler.imported_graphs) == 1
    assert any(
        type(node).__name__ == "RangeLogspaceOp"
        for node in compiler.imported_graphs[0]._body
    )
    return len(iterations)


def main():
    calls = 0
    for profile in PROFILES:
        for overload in OVERLOADS:
            try:
                calls += check(overload, profile)
            except Exception as error:
                raise AssertionError(f"{overload} with {profile}") from error
    print(
        f"LOGSPACE_NATIVE_CONTRACT_PASS kernels={len(PROFILES) * len(OVERLOADS)} calls={calls}"
    )


if __name__ == "__main__":
    main()
