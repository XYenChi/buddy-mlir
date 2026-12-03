# RUN: %PYTHON %s

"""Compare native TorchCompileBackend scalar escapes against the exact ATen targets."""

import math

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend


def check_value(actual, reference):
    assert type(actual) is type(reference), (type(actual), type(reference))
    if isinstance(reference, torch.Tensor):
        torch.testing.assert_close(actual, reference, equal_nan=True)
    elif isinstance(reference, list) or isinstance(reference, tuple):
        assert len(actual) == len(reference)
        for a, r in zip(actual, reference):
            check_value(a, r)
    elif isinstance(reference, float) and math.isnan(reference):
        assert math.isnan(actual)
    elif isinstance(reference, float) and reference == 0.0:
        assert actual == reference and math.copysign(
            1.0, actual
        ) == math.copysign(1.0, reference)
    else:
        assert actual == reference, (actual, reference)


def target_graph(op, mode):
    if mode == "scalar":
        return lambda value: op(value)
    if mode == "f64_arithmetic":
        return lambda value: -(op(value) + 0.25) * 1.5 - 2.125

    def mixture(value):
        scalar = op(value)
        return value + value, scalar, [scalar, value - 1]

    return mixture


def assert_native(func, samples):
    torch._dynamo.reset()
    compiler = DynamoCompiler()
    invoked = []
    compile_native = compiler._dynamo_run_for_graph

    def tracked(graph):
        native = compile_native(graph)

        def invoke(*args):
            result = native(*args)
            invoked.append([item.detach().clone() for item in result])
            return result

        return invoke

    compiler._dynamo_run_for_graph = tracked
    with torch._dynamo.config.patch(capture_scalar_outputs=True):
        compiled = torch.compile(
            func, backend=TorchCompileBackend(compiler), fullgraph=True
        )
        for sample in samples:
            check_value(compiled(sample), func(sample))
    assert len(invoked) == len(samples)
    assert len(compiler.imported_graphs) == 1
    return len(samples)


def main():
    dtypes = {
        torch.float32: (0.0, -0.0, 1.25, -10.5, float("nan"), math.inf),
        torch.float64: (1.0000000000000002, -0.0, -2.75, math.nan),
        torch.float16: (1.25, -2.5),
        torch.bfloat16: (1.25, -2.5),
        torch.uint8: (1, 255),
        torch.int32: (2**31 - 1, -(2**31)),
        torch.int64: (2**53 + 1, -(2**63) + 1),
        torch.bool: (True, False),
    }
    kernels = calls = 0
    for operation in (
        torch.ops.aten.item.default,
        torch.ops.aten._local_scalar_dense.default,
    ):
        for dtype, data in dtypes.items():
            calls += assert_native(
                target_graph(operation, "scalar"),
                [torch.tensor([[value]], dtype=dtype) for value in data],
            )
            kernels += 1
        for mode in ("mixed", "f64_arithmetic"):
            calls += assert_native(
                target_graph(operation, mode),
                [
                    torch.tensor(value, dtype=torch.float32)
                    for value in (0.25, -0.375, 3.5)
                ],
            )
            kernels += 1
    calls += assert_native(
        lambda value: value.item(),
        [torch.tensor([value]) for value in (-1.0, 2.0)],
    )
    kernels += 1
    print(
        f"SCALAR_RESULT_NATIVE_PASS kernels={kernels} calls={calls}", flush=True
    )


if __name__ == "__main__":
    main()
