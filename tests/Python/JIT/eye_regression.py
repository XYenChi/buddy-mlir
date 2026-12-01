# RUN: %PYTHON %s

import torch
from buddy.compiler.frontend import DynamoCompiler, make_default_torch_backend


def test_eye():
    def run(x):
        return x + torch.eye(257, 259, dtype=x.dtype)

    x = torch.zeros(257, 259)
    compiled = torch.compile(
        run, backend=make_default_torch_backend(), fullgraph=True
    )
    torch.testing.assert_close(compiled(x), run(x), rtol=0, atol=0)


def test_caller_decomposition():
    eye = torch.ops.aten.eye.default

    def custom_eye(n, **kwargs):
        return torch.zeros(n, n, **kwargs)

    custom = {eye: custom_eye}
    compiler = DynamoCompiler(aot_autograd_decomposition=custom)
    selected = compiler._decompositions_for_capture()
    assert compiler._aot_autograd_decomposition is custom
    assert custom == {eye: custom_eye}
    assert selected[eye] is custom_eye
    assert torch.ops.aten.eye.m in selected


if __name__ == "__main__":
    test_eye()
    test_caller_decomposition()
