# RUN: %PYTHON %s
"""Read lifted scalar payloads from the real AOT graph, with changing inputs."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from buddy.compiler.ops import tosa


def check():
    kernels = calls = 0
    for dtype in (torch.float32, torch.float64):
        for length in (1, 2):
            for weight in (-0.25, 0.0, 0.25, 0.75, 1.0, 1.5):

                def function(a, b, weight=weight):
                    return torch.ops.aten._foreach_lerp.Scalar(a, b, weight)

                torch._dynamo.reset()
                compiler = DynamoCompiler(primary_registry=tosa.ops_registry)
                compiled = torch.compile(
                    function,
                    backend=TorchCompileBackend(compiler),
                    fullgraph=True,
                )
                for scale in (1.0, -0.75):
                    a = [
                        torch.tensor([1.0, -3.0, 5.0], dtype=dtype) * scale,
                        torch.tensor([[2.0, -4.0], [3.0, 7.0]], dtype=dtype)
                        * scale,
                    ][:length]
                    b = [
                        torch.tensor([-2.0, 5.0, 1.0], dtype=dtype) * scale,
                        torch.tensor([[9.0, 1.0], [-3.0, 2.0]], dtype=dtype)
                        * scale,
                    ][:length]
                    saved_a = [x.clone() for x in a]
                    saved_b = [x.clone() for x in b]
                    expected = function(a, b)
                    actual = compiled(a, b)
                    assert len(actual) == length
                    assert len(compiler._imported_graphs) == 1
                    for x, reference, first, second in zip(
                        actual, expected, a, b
                    ):
                        assert x.shape == reference.shape
                        assert x.dtype == reference.dtype
                        torch.testing.assert_close(x, reference, equal_nan=True)
                        assert x.data_ptr() != first.data_ptr()
                        assert x.data_ptr() != second.data_ptr()
                    for values, saved in ((a, saved_a), (b, saved_b)):
                        for value, previous in zip(values, saved):
                            torch.testing.assert_close(
                                value, previous, rtol=0, atol=0
                            )
                    calls += 1
                kernels += 1
                print("TENSOR_CONSTANT_SCALAR_CASE_PASS", dtype, length, weight)
    print(f"TENSOR_CONSTANT_SCALAR_JIT_PASS kernels={kernels} calls={calls}")


if __name__ == "__main__":
    check()
