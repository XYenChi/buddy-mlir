# RUN: %PYTHON %s

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend

aten = torch.ops.aten


def check_native(operation, samples):
    torch._dynamo.reset()
    compiler = DynamoCompiler()
    backend = TorchCompileBackend(compiler)
    actual_executor = compiler._dynamo_run_for_graph
    compiled_count = native_count = 0

    def record(graph):
        nonlocal compiled_count
        compiled_count += 1
        invoke = actual_executor(graph)

        def run(*args):
            nonlocal native_count
            native_count += 1
            return invoke(*args)

        return run

    compiler._dynamo_run_for_graph = record
    with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True):
        compiled = torch.compile(
            operation, backend=backend, fullgraph=True, dynamic=False
        )
        for args in samples:
            expected = operation(*args)
            actual = compiled(*args)
            torch.testing.assert_close(
                actual,
                expected,
                rtol=0,
                atol=0,
                check_stride=True,
                equal_nan=True,
            )
    assert compiled_count == 1, compiled_count
    assert native_count == len(samples), native_count


def main():
    z = torch.zeros(2, 3)
    values = torch.tensor([[0.0, -2.0, 0.5], [float("nan"), 3.0, -0.0]])
    dense = torch.ones_like(z)
    for operation in (aten.nonzero.default, aten.argwhere.default):
        check_native(operation, [(z,), (values,), (dense,), (z,)])
        check_native(operation, [(torch.tensor(item),) for item in (0, -3, 0)])
        check_native(operation, [(torch.empty((2, 0)),)])
        check_native(operation, [(z.T,), (values.T,), (dense.T,)])

    one = torch.tensor([True, False, True])
    none = torch.zeros_like(one)
    all_ = torch.ones_like(one)
    samples = [(values, mask) for mask in (none, one, all_, none)]
    check_native(aten.masked_select.default, samples)
    check_native(
        lambda tensor, mask: aten.masked_select.default(tensor, mask).shape[0],
        samples,
    )
    check_native(
        lambda tensor: (aten.nonzero.default(tensor + 0.5), tensor + 1.0),
        [(z,), (values,), (dense,)],
    )
    check_native(
        aten.masked_select.default,
        [(torch.tensor(7), mask) for mask in (none, one, all_)],
    )
    check_native(
        aten.masked_select.default,
        [(values, torch.tensor(mask)) for mask in (False, True, False)],
    )
    check_native(aten.masked_select.default, [(torch.empty(0, 3), all_)])
    print("DYNAMIC_TENSOR_RESULT_NATIVE_PASS kernels=14 calls=40")


if __name__ == "__main__":
    main()
