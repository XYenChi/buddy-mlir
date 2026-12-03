# RUN: %PYTHON %s
"""Original nearest CPU gradients, ordered overlap and exact out mutation."""

import argparse

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from buddy.compiler.ops import tosa
from buddy.compiler.ops._nearest_backward import nearest_backward_indices


def target(rank, exact, out=False):
    prefix = "_upsample_nearest_exact" if exact else "upsample_nearest"
    packet = getattr(torch.ops.aten, f"{prefix}{rank}d_backward")
    return packet.grad_input if out else packet.default


def check_indices():
    cases = [
        (5, 9, None),
        (9, 4, None),
        (7, 7, 0.7),
        (5, 10, 0.7),
        (3, 1, None),
        (1, 4, 1.25),
        (5, 4, 1 / (1 + 2**-30)),
        (7, 3, -1.0),
        (7, 3, float("inf")),
        (7, 3, 1.5),
        (7, 3, None),
        (7, 7, 1.6),
    ]
    count = 0
    for exact in (False, True):
        for dtype in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        ):
            for size, output, scale in cases:
                indices = nearest_backward_indices(size, output, scale, exact)
                expected = torch.zeros(size, output, dtype=dtype)
                for column, index in enumerate(indices):
                    expected[int(index), column] = 1
                basis = torch.eye(output, dtype=dtype).reshape(
                    1, output, output
                )
                actual = target(1, exact)(
                    basis, [output], [1, output, size], scale
                )
                torch.testing.assert_close(
                    actual.reshape(output, size).t(), expected, rtol=0, atol=0
                )
                count += 1
    print(f"NEAREST_BACKWARD_INDICES_PASS cases={count}", flush=True)


def function_for(operator, output, shape, scales, is_out):
    def call(gradient, *buffers):
        kwargs = {"grad_input": buffers[0]} if is_out else {}
        return (operator(gradient, output, list(shape), *scales, **kwargs),)

    return call


def check_jit(smoke=False):
    kernels = calls = 0
    maximum = 0.0
    for exact in (False, True):
        for rank in (1, 2, 3):
            spatial = [5, 7, 3][:rank]
            geometries = [
                (spatial, [s * 2 + 1 for s in spatial], [None] * rank),
                (spatial, [3, 4, 2][:rank], [None] * rank),
                (spatial, spatial, [0.7, 1.6, 1.2][:rank]),
                (spatial, [s * 2 for s in spatial], [0.7, 1.6, 1.2][:rank]),
                (spatial, [1] * rank, [None] * rank),
                ([1, 5, 1][:rank], [4, 3, 2][:rank], [1.4, 0.65, 2.2][:rank]),
            ]
            if smoke:
                geometries = geometries[:1]
            for dtype in (
                (torch.float16, torch.bfloat16)
                if smoke
                else (
                    torch.float16,
                    torch.bfloat16,
                    torch.float32,
                    torch.float64,
                )
            ):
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
                        operator = target(rank, exact, is_out)
                        function = function_for(
                            operator, output, shape, scales, is_out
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
                        expected = target(rank, exact)(
                            gradient, output, shape, *scales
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
                            expected = target(rank, exact)(
                                values, output, shape, *scales
                            )
                            destination.fill_(-17)
                            actual = (
                                compiled(values, destination)[0]
                                if is_out
                                else compiled(values)[0]
                            )
                            torch.testing.assert_close(
                                actual, expected, rtol=0, atol=0
                            )
                            torch.testing.assert_close(
                                values, before, rtol=0, atol=0
                            )
                            assert len(compiler._imported_graphs) == 1
                            assert any(
                                n.__class__.__name__
                                == "UpsampleNearestBackwardOp"
                                for n in compiler._imported_graphs[0].body
                            )
                            if is_out:
                                torch.testing.assert_close(
                                    destination, expected, rtol=0, atol=0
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
                            f"NEAREST_BACKWARD_CASE_PASS rank={rank} exact={exact} dtype={dtype} case={number} out={is_out}",
                            flush=True,
                        )
    print(
        f"NEAREST_BACKWARD_JIT_PASS cases={kernels} calls={calls} max_abs_error={maximum}",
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
        for exact in (False, True):
            for rank in (1, 2, 3):
                shape = [1, 1, *([1] * rank)]
                output = [1] * (rank - 1) + [4096]
                gradient = values.reshape(1, 1, *output)
                for is_out in (False, True):
                    torch._dynamo.reset()
                    compiler = DynamoCompiler(
                        primary_registry=tosa.ops_registry
                    )
                    compiled = torch.compile(
                        function_for(
                            target(rank, exact, is_out),
                            output,
                            shape,
                            [None] * rank,
                            is_out,
                        ),
                        backend=TorchCompileBackend(compiler),
                        fullgraph=True,
                    )
                    destination = torch.full(shape, -17, dtype=dtype)
                    for sign in (1, -1):
                        source = gradient * sign
                        reference = target(rank, exact)(
                            source, output, shape, *([None] * rank)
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
                        f"NEAREST_BACKWARD_OPMATH_CASE_PASS dtype={dtype} rank={rank} exact={exact} out={is_out} expected={expected.item()} reduced_step={rounded_each_step.item()}",
                        flush=True,
                    )
    print(
        f"NEAREST_BACKWARD_OPMATH_PASS kernels={kernels} calls={calls}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    check_indices()
    check_jit(args.smoke)
    check_opmath()
