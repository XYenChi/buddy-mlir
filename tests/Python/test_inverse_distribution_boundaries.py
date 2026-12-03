# RUN: %PYTHON %s
"""Compare Buddy's inverse-distribution kernels with their exact ATen entries."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend


def compare(target, tensor, *, out=False):
    torch._dynamo.reset()
    compiler = DynamoCompiler()

    def operation(value):
        return (
            target(value, out=torch.empty_like(value)) if out else target(value)
        )

    eager = operation(tensor)
    compiled = torch.compile(
        operation, backend=TorchCompileBackend(compiler), fullgraph=True
    )
    actual = compiled(tensor)
    assert len(compiler.imported_graphs) == 1
    torch.testing.assert_close(
        actual, eager, rtol=5e-5, atol=1e-8, equal_nan=True
    )
    zeros = eager == 0
    assert torch.equal(
        torch.signbit(actual[zeros]), torch.signbit(eager[zeros])
    )


def check_erfinv():
    at = torch.ops.aten
    for dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16):
        one = torch.tensor(1.0, dtype=dtype)
        below = torch.nextafter(one, torch.zeros_like(one))
        above = torch.nextafter(one, torch.full_like(one, 2))
        boundary = torch.stack((-above, -one, -below, below, one, above))
        samples = torch.tensor(
            [
                float("nan"),
                float("inf"),
                float("-inf"),
                -0.7,
                -1e-7,
                -0.0,
                0.0,
                1e-7,
                0.7,
            ],
            dtype=dtype,
        )
        values = torch.cat((boundary, samples))
        for packet in (at.erfinv, at.special_erfinv):
            compare(packet.default, values)
            compare(packet.out, values, out=True)


def check_ndtri():
    for dtype in (torch.float32, torch.float64):
        values = torch.tensor(
            [-0.01, 0, 1e-10, 0.025, 0.5, 0.975, 1, 1.01, float("nan")],
            dtype=dtype,
        )
        compare(torch.ops.aten.special_ndtri.default, values)
        compare(torch.ops.aten.special_ndtri.out, values, out=True)


def check_bfloat16_storage():
    bits = torch.tensor([0, 0x8000, 0x3F81, 0x7FC1, 0x7F80], dtype=torch.uint16)
    for source in (bits, bits[-1].reshape(())):
        compiler = DynamoCompiler()
        compiled = torch.compile(
            torch.ops.aten.clone.default,
            backend=TorchCompileBackend(compiler),
            fullgraph=True,
        )
        result = compiled(source.view(torch.bfloat16))
        assert len(compiler.imported_graphs) == 1
        assert result.dtype == torch.bfloat16
        assert torch.equal(result.view(torch.uint16), source)


if __name__ == "__main__":
    check_erfinv()
    print("ERFINV_BOUNDARY_JIT_PASS cases=16", flush=True)
    check_bfloat16_storage()
    print("BF16_STORAGE_JIT_PASS cases=2", flush=True)
    check_ndtri()
    print("NDTRI_BOUNDARY_JIT_PASS cases=4", flush=True)
