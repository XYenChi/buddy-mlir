# RUN: %PYTHON %s
"""Exercise real CPU copy conversions through the default Buddy compiler."""

import warnings

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend


def check(source, dtype):
    torch._dynamo.reset()
    compiler = DynamoCompiler()

    def copy(value):
        return torch.ops.aten._to_copy.default(value, dtype=dtype)

    reference = copy(source)
    actual = torch.compile(
        copy, backend=TorchCompileBackend(compiler), fullgraph=True
    )(source)
    assert len(compiler.imported_graphs) == 1
    torch.testing.assert_close(
        actual, reference, rtol=0, atol=0, equal_nan=True
    )
    if source.numel():
        assert actual.data_ptr() != source.data_ptr()


if __name__ == "__main__":
    warnings.filterwarnings(
        "ignore", message="Casting complex values to real.*"
    )
    floats = torch.tensor([-130.9, -1.75, -0.5, 0.0, 0.5, 2.75, 130.9])
    integers = torch.tensor([-(2**55 + 3), -1, 0, 2**55 + 3])
    complex_values = torch.tensor([0j, 1j, 4 + 2j, float("nan") + 0j])
    for source, dtype in (
        (floats, torch.int8),
        (floats, torch.int16),
        (floats, torch.uint8),
        (torch.tensor([0, 127, 128, 255], dtype=torch.uint8), torch.int16),
        (torch.tensor([0, 127, 128, 255], dtype=torch.uint8), torch.float64),
        (torch.tensor([0, 127, 128, 255], dtype=torch.uint8), torch.bool),
        (floats, torch.int32),
        (floats, torch.int64),
        (floats, torch.bool),
        (torch.tensor(float("nan")), torch.bool),
        (floats, torch.float64),
        (floats, torch.float32),
        (integers, torch.float64),
        (torch.tensor([False, True]), torch.int64),
        (torch.tensor(True), torch.float32),
        (floats.to(torch.bfloat16), torch.float16),
        (floats.to(torch.float16), torch.bfloat16),
        (complex_values, torch.bool),
        (complex_values, torch.float64),
        (complex_values, torch.complex128),
        (floats, torch.complex128),
        (torch.empty(2, 0), torch.float64),
    ):
        check(source, dtype)
    print("DTYPE_COPY_JIT_PASS cases=22", flush=True)
