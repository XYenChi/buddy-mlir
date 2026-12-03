# RUN: %PYTHON %s | FileCheck %s
# CHECK: XLOG1PY_SCALAR_PASS kernels=16 calls=32
# CHECK: XLOG1PY_PROMOTION_PASS kernels=12

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend

PACKET = torch.ops.aten.special_xlog1py


def case(name):
    first = name.startswith("self_")
    out = name.endswith("_out")
    target = getattr(PACKET, name)

    if out:

        def operation(tensor, scalar, output):
            args = (scalar, tensor) if first else (tensor, scalar)
            return target(*args, out=output)
    else:

        def operation(tensor, scalar):
            args = (scalar, tensor) if first else (tensor, scalar)
            return target(*args)

    return operation, first, out


kernels = 0
for variant in (
    "self_scalar",
    "self_scalar_out",
    "other_scalar",
    "other_scalar_out",
):
    function, first, out = case(variant)
    for dtype in (torch.float32, torch.float64):
        for scalar in (0.0, -3.25) if first else (-0.5, 1.25):
            torch._dynamo.reset()
            compiler = DynamoCompiler()
            compiled = torch.compile(
                function, backend=TorchCompileBackend(compiler), fullgraph=True
            )
            for points in (
                [
                    -float("inf"),
                    -1.5,
                    -1.0,
                    -0.125,
                    -0.0,
                    0.0,
                    1.0,
                    float("nan"),
                ],
                [float("nan"), float("inf"), -0.8, 0.25, 1.25, 8.5, -2.0, -0.0],
            ):
                t = torch.tensor(points, dtype=dtype).reshape(2, 4)
                if out:
                    input_out = torch.full_like(t, -97)
                    ref_out = torch.full_like(t, -97)
                    actual = compiled(t, scalar, input_out)
                    expected = function(t, scalar, ref_out)
                    assert actual is input_out and expected is ref_out
                else:
                    actual = compiled(t, scalar)
                    expected = function(t, scalar)
                torch.testing.assert_close(
                    actual, expected, rtol=1e-4, atol=1e-5, equal_nan=True
                )
            assert len(compiler.imported_graphs) == 1
            print(
                "XLOG1PY_SCALAR_CASE",
                variant,
                dtype,
                scalar,
                sorted(
                    {
                        type(op).__name__
                        for op in compiler.imported_graphs[0].body
                    }
                ),
                flush=True,
            )
            kernels += 1
print(f"XLOG1PY_SCALAR_PASS kernels={kernels} calls={2 * kernels}", flush=True)


def run_promotions():
    for dtype in (torch.int32, torch.bool, torch.float16, torch.bfloat16):
        values = torch.tensor([0, 1, 1, 0], dtype=dtype)
        for variant in ("self_scalar", "other_scalar", "default"):
            if variant == "default":

                def operation(tensor, other):
                    return PACKET.default(tensor, other)

                args = (
                    values.reshape(2, 2),
                    torch.tensor([1.0, 0.5], dtype=dtype),
                )
            else:
                operation, _, _ = case(variant)
                args = (values, -0.25)
            torch._dynamo.reset()
            compiler = DynamoCompiler()
            compiled = torch.compile(
                operation, backend=TorchCompileBackend(compiler), fullgraph=True
            )
            expected = operation(*args)
            result = compiled(*args)
            torch.testing.assert_close(result, expected, equal_nan=True)
            assert len(compiler.imported_graphs) == 1
    print("XLOG1PY_PROMOTION_PASS kernels=12", flush=True)


run_promotions()
