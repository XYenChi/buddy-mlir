# RUN: %PYTHON %s
"""Original linear/cubic CPU gradients, ordered overlap and out mutation."""

import argparse

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from buddy.compiler.ops import tosa
from buddy.compiler.ops._interpolation_backward import (
    interpolation_axis_weights,
)

PACKETS = (("linear", 1), ("bilinear", 2), ("trilinear", 3), ("bicubic", 2))


def target(family, rank, out=False):
    packet = getattr(torch.ops.aten, f"upsample_{family}{rank}d_backward")
    return packet.grad_input if out else packet.default


def check_weights():
    cases = [
        (5, 9, None),
        (9, 4, None),
        (7, 3, 0.46),
        (3, 1, None),
        (1, 4, None),
        (7, 7, 0.7),
        (11, 17, 1.6),
        (5, 4, 1 / (1 + 2**-30)),
        (7, 7, 1.6),
    ]
    count = 0
    maximum = 0.0
    for cubic in (False, True):
        for dtype in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        ):
            for align in (False, True):
                for size, output, scale in cases:
                    positions, weights = interpolation_axis_weights(
                        size,
                        output,
                        align,
                        scale,
                        "f64" if dtype == torch.float64 else "f32",
                        cubic,
                    )
                    matrix = torch.zeros(
                        size,
                        output,
                        dtype=torch.float64
                        if dtype == torch.float64
                        else torch.float32,
                    )
                    if cubic and size == output:
                        matrix.copy_(torch.eye(size, dtype=dtype))
                    else:
                        for column in range(output):
                            for tap in range(weights.shape[1]):
                                matrix[int(positions[column, tap]), column] += (
                                    float(weights[column, tap])
                                )
                    basis = torch.eye(output, dtype=dtype)
                    if cubic:
                        actual = (
                            target("bicubic", 2)(
                                basis.reshape(1, output, 1, output),
                                [1, output],
                                [1, output, 1, size],
                                align,
                                None,
                                scale,
                            )
                            .reshape(output, size)
                            .t()
                        )
                    else:
                        actual = (
                            target("linear", 1)(
                                basis.reshape(1, output, output),
                                [output],
                                [1, output, size],
                                align,
                                scale,
                            )
                            .reshape(output, size)
                            .t()
                        )
                    torch.testing.assert_close(
                        matrix.to(dtype),
                        actual,
                        rtol=0,
                        atol=(4e-7 if dtype == torch.float32 else 5e-15)
                        if dtype in (torch.float32, torch.float64)
                        else 0,
                        msg=f"{cubic=} {dtype=} {align=} {size=} {output=} {scale=}",
                    )
                    maximum = max(
                        maximum, (matrix.to(dtype) - actual).abs().max().item()
                    )
                    count += 1
    print(
        f"INTERPOLATION_BACKWARD_WEIGHTS_PASS cases={count} max_abs_error={maximum}",
        flush=True,
    )


def function_for(operator, output, shape, align, scales, is_out):
    def call(gradient, *buffers):
        kwargs = {"grad_input": buffers[0]} if is_out else {}
        return (
            operator(gradient, output, list(shape), align, *scales, **kwargs),
        )

    return call


def check_jit(smoke=False):
    kernels = calls = 0
    maximum = 0.0
    for family, rank in PACKETS:
        spatial = [5, 7, 3][:rank]
        partial = (
            [7]
            if rank == 1
            else [spatial[0], spatial[1] * 2]
            if rank == 2
            else [spatial[0], spatial[1] * 2, spatial[2]]
        )
        geometries = [
            (spatial, [v * 2 + 1 for v in spatial], [None] * rank),
            (spatial, [3, 4, 2][:rank], [None] * rank),
            (spatial, spatial, [0.7, 1.6, 1.2][:rank]),
            (spatial, partial, [0.7, 1.6, 1.2][:rank]),
            (spatial, [1] * rank, [None] * rank),
            ([1, 5, 1][:rank], [4, 3, 2][:rank], [1.4, 0.65, 2.2][:rank]),
        ]
        if smoke:
            geometries = geometries[:1]
        for dtype in (
            (torch.float16, torch.bfloat16)
            if smoke
            else (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        ):
            for align in (False,) if smoke else (False, True):
                for number, (sizes, output, scales) in enumerate(geometries):
                    shape = [1, 2, *sizes]
                    grad_shape = [1, 2, *output]
                    length = 1
                    for size in grad_shape:
                        length *= size
                    if number == 1:
                        gradient = torch.arange(
                            length * 2, dtype=dtype
                        ).reshape(*grad_shape[:-1], grad_shape[-1] * 2)[
                            ..., ::2
                        ]
                    else:
                        gradient = torch.arange(length, dtype=dtype).reshape(
                            grad_shape
                        )
                    gradient.remainder_(23).sub_(11).div_(9)
                    for is_out in (False, True):
                        operator = target(family, rank, is_out)
                        function = function_for(
                            operator, output, shape, align, scales, is_out
                        )
                        torch._dynamo.reset()
                        compiler = DynamoCompiler(
                            primary_registry=tosa.ops_registry
                        )
                        compiled = torch.compile(
                            function,
                            backend=TorchCompileBackend(compiler),
                            fullgraph=True,
                        )
                        expected = target(family, rank)(
                            gradient, output, shape, align, *scales
                        )
                        if rank == 1:
                            storage = torch.full(
                                (*shape[:-1], shape[-1] * 2), 256.0, dtype=dtype
                            )
                            destination = storage[..., ::2]
                        else:
                            fmt = (
                                torch.channels_last
                                if rank == 2
                                else torch.channels_last_3d
                            )
                            destination = torch.empty_like(
                                expected, memory_format=fmt
                            )
                        stride = destination.stride()
                        profiles = (
                            ((1.0, 0.0), (-0.75, 0.125))
                            if number in (1, 3)
                            else ((1.0, 0.0),)
                        )
                        for multiplier, offset in profiles:
                            values = torch.empty_strided(
                                gradient.shape, gradient.stride(), dtype=dtype
                            )
                            values.copy_(gradient * multiplier + offset)
                            before = values.clone()
                            expected = target(family, rank)(
                                values, output, shape, align, *scales
                            )
                            destination.fill_(-17)
                            actual = (
                                compiled(values, destination)[0]
                                if is_out
                                else compiled(values)[0]
                            )
                            torch.testing.assert_close(actual, expected)
                            torch.testing.assert_close(
                                values, before, rtol=0, atol=0
                            )
                            assert len(compiler._imported_graphs) == 1
                            assert any(
                                n.__class__.__name__
                                == "UpsampleInterpolatedBackwardOp"
                                for n in compiler._imported_graphs[0].body
                            )
                            if is_out:
                                torch.testing.assert_close(
                                    destination, expected
                                )
                                assert (
                                    actual.data_ptr() == destination.data_ptr()
                                )
                                assert (
                                    actual.stride()
                                    == destination.stride()
                                    == stride
                                )
                                if rank == 1:
                                    assert bool(
                                        (storage[..., 1::2] == 256).all()
                                    )
                            else:
                                assert actual.data_ptr() != values.data_ptr()
                            maximum = max(
                                maximum, (actual - expected).abs().max().item()
                            )
                            calls += 1
                        kernels += 1
                        print(
                            f"INTERPOLATION_BACKWARD_CASE_PASS rank={rank} family={family} align={align} dtype={dtype} case={number} out={is_out}",
                            flush=True,
                        )
    print(
        f"INTERPOLATION_BACKWARD_JIT_PASS cases={kernels} calls={calls} max_abs_error={maximum}",
        flush=True,
    )


def check_opmath():
    kernels = calls = 0
    for dtype in (torch.float16, torch.bfloat16):
        values = torch.full((4096,), 0.001, dtype=dtype)
        expected = values.float().sum().to(dtype)
        rounded_each_step = torch.zeros((), dtype=dtype)
        for value in values:
            rounded_each_step.add_(value)
        assert not bool(rounded_each_step == expected)
        for family, rank in PACKETS:
            shape = [1, 1, *([1] * rank)]
            output = [1] * (rank - 1) + [4096]
            gradient = values.reshape(1, 1, *output)
            for is_out in (False, True):
                torch._dynamo.reset()
                compiler = DynamoCompiler(primary_registry=tosa.ops_registry)
                compiled = torch.compile(
                    function_for(
                        target(family, rank, is_out),
                        output,
                        shape,
                        False,
                        [None] * rank,
                        is_out,
                    ),
                    backend=TorchCompileBackend(compiler),
                    fullgraph=True,
                )
                destination = torch.full(shape, -17, dtype=dtype)
                for sign in (1, -1):
                    source = gradient * sign
                    reference = target(family, rank)(
                        source, output, shape, False, *([None] * rank)
                    )
                    torch.testing.assert_close(
                        reference.reshape(()),
                        expected * sign,
                        rtol=0,
                        atol=0,
                    )
                    destination.fill_(-17)
                    actual = (
                        compiled(source, destination)[0]
                        if is_out
                        else compiled(source)[0]
                    )
                    torch.testing.assert_close(
                        actual, reference, rtol=0, atol=0
                    )
                    if is_out:
                        torch.testing.assert_close(
                            destination, reference, rtol=0, atol=0
                        )
                        assert actual.data_ptr() == destination.data_ptr()
                    assert len(compiler._imported_graphs) == 1
                    calls += 1
                kernels += 1
                print(
                    f"INTERPOLATION_BACKWARD_OPMATH_CASE_PASS dtype={dtype} rank={rank} family={family} out={is_out} expected={expected.item()} reduced_step={rounded_each_step.item()}",
                    flush=True,
                )
    print(
        f"INTERPOLATION_BACKWARD_OPMATH_PASS kernels={kernels} calls={calls}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    check_weights()
    check_jit(args.smoke)
    check_opmath()
