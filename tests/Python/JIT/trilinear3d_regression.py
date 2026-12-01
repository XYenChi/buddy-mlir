# RUN: %PYTHON %s

import torch
from buddy.compiler.frontend import make_default_torch_backend


def test_trilinear3d():
    x = torch.linspace(-2, 3, 24).reshape(1, 1, 2, 3, 4)
    for size, align, scales in (
        ((4, 6, 8), False, (None, None, None)),
        ((1, 1, 2), True, (None, None, None)),
        ((1, 2, 1), False, (None, None, None)),
        ((3, 4, 6), False, (1.6, 1.5, 1.6)),
    ):

        def run(a, size=size, align=align, scales=scales):
            return torch.ops.aten.upsample_trilinear3d.default(
                a, size, align, *scales
            )

        compiled = torch.compile(
            run, backend=make_default_torch_backend(), fullgraph=True
        )
        torch.testing.assert_close(compiled(x), run(x), rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    test_trilinear3d()
