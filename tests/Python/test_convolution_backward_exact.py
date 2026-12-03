# RUN: %PYTHON %s
"""Real grouped ordinary/transposed convolution gradients and mask contracts."""

import argparse
import itertools

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from buddy.compiler.ops import tosa


def operands(config, dtype):
    (
        shape,
        cout,
        kernel,
        stride,
        padding,
        dilation,
        transposed,
        extra,
        groups,
    ) = config
    weight_shape = (
        (shape[1], cout // groups, *kernel)
        if transposed
        else (cout, shape[1] // groups, *kernel)
    )

    def values(dimensions, modulus, denominator):
        size = 1
        for value in dimensions:
            size *= value
        return (
            (torch.arange(size, dtype=dtype) % modulus) - modulus // 2
        ).reshape(dimensions) / denominator

    source = values(shape, 19, 13)
    weight = values(weight_shape, 13, 11)
    convolution = (
        torch.nn.functional.conv_transpose2d
        if transposed
        else torch.nn.functional.conv2d
    )
    arguments = {
        "stride": stride,
        "padding": padding,
        "dilation": dilation,
        "groups": groups,
    }
    if transposed:
        arguments["output_padding"] = extra
    reference = convolution(source, weight, **arguments)
    grad = values(reference.shape, 17, 7)
    parameters = ([cout], stride, padding, dilation, transposed, extra, groups)
    # This forward-autograd oracle also checks the expected nonzero weight gradient.
    x = source.clone().requires_grad_()
    w = weight.clone().requires_grad_()
    b = torch.zeros(cout, dtype=dtype, requires_grad=True)
    convolution(x, w, b, **arguments).backward(grad)
    return source, weight, grad, parameters, (x.grad, w.grad, b.grad)


def compile_case(parameters, mask, is_out):
    target = (
        torch.ops.aten.convolution_backward.out
        if is_out
        else torch.ops.aten.convolution_backward.default
    )

    def function(grad, source, weight, *outputs):
        keywords = (
            {"out0": outputs[0], "out1": outputs[1], "out2": outputs[2]}
            if is_out
            else {}
        )
        return target(grad, source, weight, *parameters, mask, **keywords)

    torch._dynamo.reset()
    compiler = DynamoCompiler(primary_registry=tosa.ops_registry)
    return torch.compile(
        function, backend=TorchCompileBackend(compiler), fullgraph=True
    ), compiler


def check_case(config, dtype, mask, is_out, bias_none=False):
    source, weight, grad, parameters, oracle = operands(config, dtype)
    if bias_none:
        parameters = (None, *parameters[1:])
    expected = torch.ops.aten.convolution_backward.default(
        grad, source, weight, *parameters, mask
    )
    for index, value in enumerate(expected):
        if mask[index]:
            torch.testing.assert_close(value, oracle[index])
        else:
            assert value is None
    assert oracle[1].abs().max().item() > 0
    outputs = [torch.full_like(value, -17) for value in oracle]
    function, compiler = compile_case(parameters, mask, is_out)
    inputs = (
        (grad, source, weight, *outputs) if is_out else (grad, source, weight)
    )
    actual = function(*inputs)
    assert isinstance(actual, tuple) and len(actual) == 3
    if any(mask):
        assert len(compiler._imported_graphs) == 1
    maximum = 0.0
    for index, (value, reference) in enumerate(zip(actual, expected)):
        if reference is None:
            assert value is None
            continue
        assert value.shape == reference.shape and value.dtype == reference.dtype
        torch.testing.assert_close(value, reference)
        maximum = max(maximum, (value - reference).abs().max().item())
        if is_out:
            torch.testing.assert_close(outputs[index], reference)
            assert value.data_ptr() == outputs[index].data_ptr()
    print(
        f"CONV_BACKWARD_CASE_PASS dtype={dtype} transposed={config[6]} groups={config[-1]} mask={mask} out={is_out} bias_none={bias_none} max_abs_error={maximum}",
        flush=True,
    )
    return int(any(mask)), maximum


def check(smoke=False):
    configurations = [
        ((2, 2, 4, 5), 3, [2, 3], [1, 1], [1, 1], [1, 1], False, [0, 0], 1),
        ((1, 4, 5, 6), 6, [2, 2], [2, 1], [1, 0], [2, 1], False, [0, 0], 2),
        ((1, 3, 4, 5), 6, [3, 2], [1, 2], [1, 0], [1, 1], False, [0, 0], 3),
        ((2, 2, 3, 4), 3, [2, 3], [2, 1], [1, 1], [1, 1], True, [1, 0], 1),
        ((1, 4, 3, 4), 6, [2, 2], [1, 2], [0, 1], [2, 1], True, [0, 1], 2),
        ((1, 3, 3, 3), 6, [3, 3], [2, 2], [1, 1], [1, 1], True, [1, 1], 3),
    ]
    count = 0
    maximum = 0.0
    for dtype in (torch.float32, torch.float64):
        for config in configurations[:1] if smoke else configurations:
            for is_out in (False, True):
                cases, error = check_case(
                    config, dtype, (True, True, True), is_out
                )
                count += cases
                maximum = max(maximum, error)
    # PyTorch 2.15's eager kernel accepts bias_sizes=None even when computing
    # bias, but its FakeTensor meta kernel calls new_empty(None) in that case.
    # Keep every mask here; exercise None when the upstream capture supports it.
    masks = 0
    if not smoke:
        for config in (configurations[0], configurations[3]):
            for mask in itertools.product((False, True), repeat=3):
                cases, error = check_case(
                    config, torch.float64, mask, False, bias_none=not mask[2]
                )
                count += cases
                masks += 1
                maximum = max(maximum, error)
    print(
        f"CONVOLUTION_BACKWARD_JIT_PASS cases={count} mask_contracts={masks} max_abs_error={maximum}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    check(parser.parse_args().smoke)
