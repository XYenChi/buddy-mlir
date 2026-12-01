# RUN: %PYTHON %s 2>&1 | FileCheck %s

import torch
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.ops import tosa
from torch._inductor.decomposition import decompositions as inductor_decomp


def foo(x, dim, index):
    return torch.ops.aten.select(x, dim, index)


x = torch.arange(3 * 5 * 2, dtype=torch.float32).reshape(3, 5, 2)
dim = 1
index = 2

# Initialize the dynamo compiler.
dynamo_compiler = DynamoCompiler(
    primary_registry=tosa.ops_registry,
    aot_autograd_decomposition=inductor_decomp,
)

graphs = dynamo_compiler.importer(foo, x, dim, index)
assert len(graphs) == 1
(actual,) = dynamo_compiler.dynamo_run()(x)
torch.testing.assert_close(actual, x[:, 2, :], rtol=0, atol=0)

graph = graphs[0]
graph.lower_to_top_level_ir()
print(graph._imported_module)

# CHECK: #[[SOURCE:[a-zA-Z0-9_]+]] = affine_map<(d0, d1) -> (d0, 2, d1)>
# CHECK: #[[RESULT:[a-zA-Z0-9_]+]] = affine_map<(d0, d1) -> (d0, d1)>
# CHECK-LABEL: func.func @forward
# CHECK-SAME: (%[[INPUT:[a-zA-Z0-9_]+]]: tensor<3x5x2xf32>) -> tensor<3x2xf32>
# CHECK: %[[EMPTY:[a-zA-Z0-9_]+]] = tensor.empty() : tensor<3x2xf32>
# CHECK: %[[SELECTED:[a-zA-Z0-9_]+]] = linalg.generic {indexing_maps = [#[[SOURCE]], #[[RESULT]]], iterator_types = ["parallel", "parallel"]}
# CHECK-SAME: ins(%[[INPUT]] : tensor<3x5x2xf32>) outs(%[[EMPTY]] : tensor<3x2xf32>)
# CHECK: ^bb0(%[[VALUE:[a-zA-Z0-9_]+]]: f32,
# CHECK-NEXT: linalg.yield %[[VALUE]] : f32
# CHECK: return %[[SELECTED]] : tensor<3x2xf32>
