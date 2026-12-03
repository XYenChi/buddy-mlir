# RUN: %PYTHON %s
"""Exercise exact ATen string padding and ordered grid outputs on Buddy CPU."""

import math

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def compare(fn, args):
    wanted = fn(*args)
    torch._dynamo.reset()
    compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
    actual = torch.compile(
        fn, backend=TorchCompileBackend(compiler), fullgraph=True
    )(*args)
    assert len(compiler.imported_graphs) == 1
    torch.testing.assert_close(actual, wanted)


def convolution_call(target, stride, padding, dilation, groups):
    def invoke(source, weight, bias):
        return target(source, weight, bias, stride, padding, dilation, groups)

    return invoke


def meshgrid_call(order):
    def invoke(a, b, c):
        return torch.ops.aten.meshgrid.indexing([a, b, c], indexing=order)

    return invoke


def main():
    at = torch.ops.aten
    cases = (
        (at.conv1d.padding, (4, 7), (6, 2, 2), (1,), "same", (3,), 2),
        (at.conv1d.padding, (2, 2, 8), (3, 2, 3), (2,), "valid", (1,), 1),
        (at.conv2d.padding, (4, 7, 6), (6, 2, 2, 3), (1, 1), "same", (1, 2), 2),
        (
            at._convolution_mode.default,
            (2, 2, 8, 7),
            (3, 2, 3, 3),
            (2, 3),
            "valid",
            (2, 1),
            1,
        ),
        (
            at.conv3d.padding,
            (1, 2, 3, 5, 7),
            (3, 2, 2, 3, 2),
            (1, 1, 1),
            "same",
            (1, 1, 1),
            1,
        ),
    )
    count = 0
    for dtype in (torch.float32, torch.float64):
        for (
            target,
            source_shape,
            weight_shape,
            stride,
            padding,
            dilation,
            groups,
        ) in cases:
            source = (
                torch.arange(math.prod(source_shape), dtype=dtype).reshape(
                    source_shape
                )
                % 13
                - 5
            ) / 7
            weight = (
                torch.arange(math.prod(weight_shape), dtype=dtype).reshape(
                    weight_shape
                )
                % 11
                - 4
            ) / 13
            bias = torch.linspace(-2, 3, weight_shape[0], dtype=dtype)

            fn = convolution_call(target, stride, padding, dilation, groups)
            compare(fn, (source, weight, bias))
            count += 1
    print(f"STRING_PADDING_JIT_PASS cases={count}", flush=True)

    x, y, z = (
        torch.tensor([1.0, 2.0]),
        torch.tensor([3.0, 4.0, 7.0]),
        torch.tensor(9.0),
    )
    for order in ("ij", "xy"):
        compare(meshgrid_call(order), (x, y, z))
    print("MESHGRID_INDEXING_JIT_PASS cases=2", flush=True)


if __name__ == "__main__":
    main()
