# RUN: %PYTHON %s
"""Compare real ATen eye across the index dtype strength-reduction boundary."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from buddy.compiler.torch_decompositions import default_decompositions
from torch._inductor.decomposition import decompositions


def test_eye(n, m=None):
    torch._dynamo.reset()
    compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)

    def operator():
        if m is None:
            return torch.ops.aten.eye.default(n, dtype=torch.uint8)
        return torch.ops.aten.eye.m(n, m, dtype=torch.uint8)

    expected = operator()
    actual = torch.compile(
        operator, backend=TorchCompileBackend(compiler), fullgraph=True
    )()
    assert len(compiler.imported_graphs) == 1
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def check_explicit_override():
    def custom_eye(n, m, **kwargs):
        raise AssertionError("routing check does not execute the override")

    op = torch.ops.aten.eye.m
    assert default_decompositions({op: custom_eye})[op] is custom_eye


if __name__ == "__main__":
    check_explicit_override()
    for n, m in (
        (5, None),
        (0, 3),
        (3, 0),
        (255, 254),
        (256, 257),
        (259, 258),
        (65_537, 2),
    ):
        test_eye(n, m)
        print("UNSIGNED_EYE_JIT_PASS", n, m, flush=True)
