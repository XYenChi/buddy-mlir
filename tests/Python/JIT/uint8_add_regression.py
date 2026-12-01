# RUN: %PYTHON %s

import torch
from buddy.compiler.frontend import make_default_torch_backend


def test_uint8_add():
    def run(a, b):
        return a + b

    a = torch.tensor([[0, 127, 128, 254, 255]], dtype=torch.uint8)
    b = torch.tensor([[0], [2], [255]], dtype=torch.uint8)
    compiled = torch.compile(
        run, backend=make_default_torch_backend(), fullgraph=True
    )
    torch.testing.assert_close(compiled(a, b), run(a, b), rtol=0, atol=0)

    def comparison(a, b):
        return a < b

    unsupported = torch.compile(
        comparison, backend=make_default_torch_backend(), fullgraph=True
    )
    try:
        unsupported(a, b)
    except torch._dynamo.exc.BackendCompilerFailed as error:
        assert "Unsupported uint8 operation" in str(error)
    else:
        raise AssertionError("unsigned comparison entered a signed lowering")


if __name__ == "__main__":
    test_uint8_add()
