# RUN: %PYTHON %s | FileCheck %s
# RUN: %PYTHON %s vec | FileCheck %s
# CHECK: LANCZOS_PASS cases=6
import sys

import torch
from torch._inductor.decomposition import decompositions
from buddy.compiler.frontend import DynamoCompiler,TorchCompileBackend
from buddy.compiler.ops import tosa
for align,size in ((False,[3,4]),(True,[8,9]),(False,[5,7])):
    def call(x):
        if sys.argv[1:] == ["vec"]:
            return torch.ops.aten._upsample_lanczos2d_aa.vec(x, size, align, None)
        return torch.ops.aten._upsample_lanczos2d_aa.default(x,size,align)
    for dtype in (torch.float32,torch.float64):
        torch._dynamo.reset()
        compiler=DynamoCompiler(primary_registry=tosa.ops_registry,aot_autograd_decomposition=decompositions)
        fn=torch.compile(call,backend=TorchCompileBackend(compiler),fullgraph=True)
        x=torch.arange(70,dtype=dtype).reshape(1,2,5,7).sin()
        actual=fn(x)
        torch.testing.assert_close(actual,call(x))
        assert actual.data_ptr()!=x.data_ptr()
print("LANCZOS_PASS cases=6")
