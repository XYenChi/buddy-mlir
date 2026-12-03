# REQUIRES: aten-_foreach_clone.default
# RUN: %PYTHON %s
import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def call(x, y):
    return torch.ops.aten._foreach_clone.default([x, y])


compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
native = torch.compile(
    call, backend=TorchCompileBackend(compiler), fullgraph=True
)
for shape in ((2, 3), (3, 5), (7, 4)):
    x = torch.randn(shape)
    y = torch.randn(2, 3)
    result = native(x, y)
    torch.testing.assert_close(result, call(x, y))
    assert all(not torch._C._is_alias_of(a, b) for a, b in zip(result, (x, y)))
assert compiler.imported_graphs

x = torch.randn(2, 3).t()
y = torch.randn(2, 3, 4, 5).to(memory_format=torch.channels_last)
result = native(x, y)
torch.testing.assert_close(result, call(x, y), check_stride=True)
assert all(not torch._C._is_alias_of(a, b) for a, b in zip(result, (x, y)))

print("FOREACH_CLONE_PASS")
