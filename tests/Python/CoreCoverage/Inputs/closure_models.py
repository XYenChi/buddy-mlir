"""Collect post-AOT call targets for four CPU workloads."""
import json
import torch
from torch import nn
from torch._functorch.aot_autograd import aot_module_simplified
from torch._inductor.decomposition import decompositions
from buddy.compiler.frontend import DynamoCompiler

def discover():
    class Residual(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(4,4,3,padding=1)
        def forward(self,x):
            return (x+self.conv(x)).relu()
    models = {
        "residual": (Residual().eval(),torch.randn(1,4,6,6)),
        "attention": (lambda x: torch.nn.functional.layer_norm(x + ((x @ x.transpose(-1,-2)) * 0.5).softmax(-1) @ x,(4,)),torch.randn(2,3,4)),
        "dropout": (lambda x: torch.nn.functional.dropout(x+torch.rand_like(x),0.25,True),torch.randn(2,4)),
        "reduce": (lambda x: torch.linalg.vector_norm(x-x.mean(-1,keepdim=True),dim=-1),torch.randn(2,4)),
    }
    found={}
    table=DynamoCompiler(aot_autograd_decomposition=decompositions)._aot_autograd_decomposition
    for name,(model,arg) in models.items():
        nodes=set()
        def record(gm, args):
            nodes.update(str(n.target) for n in gm.graph.nodes if n.op=="call_function")
            return gm.forward
        def capture(gm,args):
            return aot_module_simplified(gm,args,fw_compiler=record,decompositions=table)
        with torch.no_grad():
            torch.compile(model,backend=capture,fullgraph=True,dynamic=False)(arg)
        torch._dynamo.reset()
        found[name]=sorted(nodes)
    return found
if __name__=="__main__":
    print(json.dumps(discover(),indent=2))
