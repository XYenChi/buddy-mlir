# RUN: %PYTHON %s

import torch
from buddy.compiler.frontend import make_default_torch_backend


def test_addcdiv():
    def functional(a, b, c):
        return torch.addcdiv(a, b, c, value=-0.75)

    def inplace(a, b, c):
        return a.addcdiv_(b, c, value=1.25)

    a = torch.tensor([[0.5, -1.0, 2.0], [3.0, -2.0, 1.5]])
    b = torch.tensor([[1.0], [-2.0]])
    c = torch.tensor([0.25, -2.0, 4.0])
    compiled = torch.compile(
        functional, backend=make_default_torch_backend(), fullgraph=True
    )
    torch.testing.assert_close(compiled(a, b, c), functional(a, b, c))
    actual, expected = a.clone(), a.clone()
    compiled_inplace = torch.compile(
        inplace, backend=make_default_torch_backend(), fullgraph=True
    )
    torch.testing.assert_close(
        compiled_inplace(actual, b, c), inplace(expected, b, c)
    )
    torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    test_addcdiv()
