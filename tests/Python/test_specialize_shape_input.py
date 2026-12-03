# RUN: %PYTHON %s
"""Recompile a native graph when a backed symbolic dimension changes."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def call(x):
    return x + x.size(0)


compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
native = torch.compile(call, backend=TorchCompileBackend(compiler), fullgraph=True)
for size in (2, 5, 7, 2):
    x = torch.randn(size, 4)
    torch.testing.assert_close(native(x), call(x))
print("SHAPE_GUARD_PASS")
