# RUN: %PYTHON %s

import torch
from buddy.compiler.frontend import make_default_torch_backend


def test_pdist():
    x = torch.tensor([[1.0, 2.0], [1.0, 2.0], [3.0, -1.0], [-4.0, 2.0]])
    for p in (0.0, 1.0, 2.0, 3.0, float("inf")):

        def run(a, p=p):
            return torch.pdist(a, p=p)

        compiled = torch.compile(
            run, backend=make_default_torch_backend(), fullgraph=True
        )
        actual, expected = compiled(x), run(x)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=0.0)
        assert actual[0].item() == 0.0


if __name__ == "__main__":
    test_pdist()
