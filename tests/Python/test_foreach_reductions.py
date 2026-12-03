# RUN: %PYTHON %s
"""Original schemas: list cardinality, power orders, live values and out writes."""

import math

import torch
from buddy.compiler.foreach_reductions import foreach_powsum, linalg_powsum
from buddy.compiler.frontend import TorchCompileBackend
from buddy.compiler.torch_decompositions import default_decompositions


def clone(value):
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, list):
        return [clone(item) for item in value]
    if isinstance(value, tuple):
        return tuple(clone(item) for item in value)
    if isinstance(value, dict):
        return {key: clone(item) for key, item in value.items()}
    return value


def check_eager():
    comparisons = 0
    for input_dtype in (
        torch.float32,
        torch.float64,
        torch.float16,
        torch.bfloat16,
        torch.complex64,
        torch.complex128,
        torch.int64,
    ):
        for shape, dims, keepdim in (
            ((2, 3), [1], True),
            ((3, 1), [-1], False),
            ((0, 3), [1], False),
            ((2, 0), [1], True),
            ((), None, False),
        ):
            count = math.prod(shape)
            tensor = (torch.arange(count).reshape(shape) - 2).to(input_dtype)
            if tensor.is_complex():
                tensor = tensor + torch.ones_like(tensor) * 1.5j
            for dtype in (None, torch.float32, torch.float64, torch.complex64):
                for order in (
                    0.0,
                    0.5,
                    1.0,
                    2.0,
                    3.0,
                    -1.0,
                    math.inf,
                    -math.inf,
                    math.nan,
                ):
                    try:
                        expected = torch.ops.aten.linalg__powsum.default(
                            tensor, order, dims, keepdim, dtype=dtype
                        )
                    except Exception as error:
                        try:
                            linalg_powsum(
                                tensor, order, dims, keepdim, dtype=dtype
                            )
                        except type(error):
                            comparisons += 1
                            continue
                        raise AssertionError(
                            (
                                input_dtype,
                                shape,
                                dtype,
                                order,
                                "candidate accepted invalid inputs",
                            )
                        ) from error
                    actual = linalg_powsum(
                        tensor, order, dims, keepdim, dtype=dtype
                    )
                    torch.testing.assert_close(actual, expected, equal_nan=True)
                    comparisons += 1
    bounds = torch.tensor(
        [math.nan, -math.inf, math.inf, -0.0, 0.0, 1.0, -1.0],
        dtype=torch.float64,
    )
    for order in (0.0, 0.5, 2.0, -1.0, math.inf, -math.inf, math.nan):
        torch.testing.assert_close(
            linalg_powsum(bounds, order),
            torch.ops.aten.linalg__powsum.default(bounds, order),
            equal_nan=True,
        )
        comparisons += 1
    for order in (0.0, math.inf, -math.inf, math.nan):
        unit = torch.tensor([1.0, -1.0])
        torch.testing.assert_close(
            linalg_powsum(unit, order),
            torch.ops.aten.linalg__powsum.default(unit, order),
            equal_nan=True,
        )
        comparisons += 1
    for order in (True, False, complex(2, 0)):
        value = torch.tensor([-4.0, 0.0, 1.0])
        torch.testing.assert_close(
            linalg_powsum(value, order),
            torch.ops.aten.linalg__powsum.default(value, order),
        )
        comparisons += 1
    print(f"FOREACH_REDUCTION_EAGER_PASS comparisons={comparisons}", flush=True)


def check_errors_and_override():
    table = default_decompositions()
    mm = torch.ops.aten._foreach_mm.default
    for left, right in (
        ([], []),
        ([torch.ones(2, 3)], []),
        ([torch.ones(2)], [torch.ones(2)]),
        ([torch.ones(2, 3)], [torch.ones(4, 2)]),
    ):
        try:
            mm(left, right)
        except RuntimeError:
            try:
                table[mm](left, right)
            except RuntimeError:
                continue
            raise AssertionError("invalid matrix list accepted") from None
        raise AssertionError("reference unexpectedly accepted invalid matrices")
    for args in (([],),):
        try:
            foreach_powsum(*args)
        except RuntimeError:
            continue
        raise AssertionError("empty list accepted")
    targets = (
        mm,
        torch.ops.aten._foreach_powsum.Scalar,
        torch.ops.aten.linalg__powsum.default,
    )

    def custom(*args, **kwargs):
        raise AssertionError("Only checking override identity")

    caller = dict.fromkeys(targets, custom)
    actual = default_decompositions(caller)
    assert caller == dict.fromkeys(targets, custom)
    assert all(actual[target] is custom for target in targets)
    print("FOREACH_REDUCTION_CONTRACT_PASS", flush=True)


def operator_call(target):
    def call(*args, **kwargs):
        return target(*args, **kwargs)

    return call


def matrix_data(dtype, count, transpose=False):
    a = (torch.arange(6, dtype=dtype).reshape(3, 2) - 2) / 4
    b = (torch.arange(8, dtype=dtype).reshape(2, 4) + 1) / 5
    c = torch.tensor([[-0.5, 0.25, 1.5]], dtype=dtype)
    d = torch.tensor([[1.25], [-0.75], [2.0]], dtype=dtype)
    if transpose:
        a, b, c, d = (x.t().contiguous().t() for x in (a, b, c, d))
    return [a, c][:count], [b, d][:count]


def reduction_data(dtype, count):
    a = torch.tensor([[-2.0, 0.0, 0.5], [1.0, 4.0, -0.25]], dtype=dtype)
    b = torch.tensor([-1.5, 0.0, 2.5], dtype=dtype)
    return [a, b][:count]


def check_jit():
    import aten_coverage_runner as runner

    kernels = calls = 0

    def execute(label, target, factory):
        nonlocal kernels, calls
        torch._dynamo.reset()
        compiler = runner._make_compiler()
        compiled = torch.compile(
            operator_call(target),
            backend=TorchCompileBackend(compiler),
            fullgraph=True,
        )
        for scale in (1.0, -0.625):
            args, kwargs = factory(scale)
            readonly = clone(args)
            readonly_kwargs = clone(
                {
                    key: value
                    for key, value in kwargs.items()
                    if key not in {"out", "dtype"}
                }
            )
            expected_kwargs = clone(kwargs)
            expected = target(*clone(args), **expected_kwargs)
            outs = kwargs.get("out", [])
            pointers = [(x.data_ptr(), x.storage_offset()) for x in outs]
            for tensor in outs:
                tensor.fill_(math.nan)
            actual = compiled(*args, **kwargs)
            torch.testing.assert_close(actual, expected, equal_nan=True)
            torch.testing.assert_close(
                args, readonly, rtol=0, atol=0, equal_nan=True
            )
            for key, reference in readonly_kwargs.items():
                torch.testing.assert_close(
                    kwargs[key], reference, rtol=0, atol=0, equal_nan=True
                )
            for tensor, reference, pointer in zip(
                outs, expected_kwargs.get("out", []), pointers
            ):
                assert (tensor.data_ptr(), tensor.storage_offset()) == pointer
                torch.testing.assert_close(tensor, reference, equal_nan=True)
            assert len(compiler._imported_graphs) == 1
            calls += 1
        kernels += 1
        print(f"FOREACH_REDUCTION_CASE_PASS {label}", flush=True)

    for dtype in (torch.float32, torch.float64):
        for count in (1, 2):
            for transpose in (False, True):

                def factory(
                    scale, dtype=dtype, count=count, transpose=transpose
                ):
                    xs, ys = matrix_data(dtype, count, transpose)
                    return (), {"self": [x * scale for x in xs], "mat2": ys}

                execute(
                    f"mm:{dtype}:{count}:noncontiguous={transpose}",
                    torch.ops.aten._foreach_mm.default,
                    factory,
                )
            for order in (
                0.0,
                0.5,
                1.0,
                2.0,
                3.0,
                -1.0,
                math.inf,
                -math.inf,
                math.nan,
            ):
                for is_out in (False, True):
                    op = (
                        torch.ops.aten._foreach_powsum.Scalar_out
                        if is_out
                        else torch.ops.aten._foreach_powsum.Scalar
                    )

                    def factory(
                        scale,
                        dtype=dtype,
                        count=count,
                        order=order,
                        is_out=is_out,
                    ):
                        xs = [x * scale for x in reduction_data(dtype, count)]
                        kwargs = (
                            {
                                "out": [
                                    torch.full((3,), math.nan, dtype=dtype)[1]
                                    for _ in xs
                                ]
                            }
                            if is_out
                            else {}
                        )
                        return (xs, order), kwargs

                    execute(
                        f"powsum:{dtype}:{count}:ord={order}:out={is_out}",
                        op,
                        factory,
                    )
        profiles = [
            ((2, 3), 2.0, None, False, None),
            ((2, 3), 0.5, [-1], True, None),
            ((2, 3), -1.0, [0], False, None),
            ((2, 3), 0.0, [], True, None),
            (
                (2, 3),
                3.0,
                [1],
                False,
                torch.float64 if dtype == torch.float32 else torch.float32,
            ),
            ((2, 3), 2.0, [1], False, torch.complex64),
            ((2, 0), 0.5, [1], True, None),
            ((0, 3), 2.0, [1], False, None),
        ]
        for number, (shape, order, dim, keepdim, result_dtype) in enumerate(
            profiles
        ):

            def factory(
                scale,
                shape=shape,
                order=order,
                dim=dim,
                keepdim=keepdim,
                result_dtype=result_dtype,
                dtype=dtype,
            ):
                value = (
                    torch.arange(math.prod(shape), dtype=dtype).reshape(shape)
                    / 4
                    - 1
                ) * scale
                return (value, order, dim, keepdim), {"dtype": result_dtype}

            execute(
                f"linalg:{dtype}:profile={number}",
                torch.ops.aten.linalg__powsum.default,
                factory,
            )
    for dtype in (torch.float16, torch.bfloat16):
        for result_dtype in (None, torch.float32):

            def factory(scale, dtype=dtype, result_dtype=result_dtype):
                value = (
                    torch.tensor(
                        [[-2.0, 0.25, 0.5], [1.0, 3.0, -0.25]], dtype=dtype
                    )
                    * scale
                )
                return (value, 2, [1], True), {"dtype": result_dtype}

            execute(
                f"opmath:{dtype}:result={result_dtype}",
                torch.ops.aten.linalg__powsum.default,
                factory,
            )
    for dtype in (torch.float32, torch.float64):
        for keepdim in (False, True):

            def factory(scale, dtype=dtype, keepdim=keepdim):
                value = torch.arange(12, dtype=dtype).reshape(3, 4) / 7 * scale
                return (value, [], keepdim), {}

            execute(
                f"sum-empty-dims:{dtype}:keep={keepdim}",
                torch.ops.aten.sum.dim_IntList,
                factory,
            )
    for exponent in (
        1.0000005,
        -1.0000005,
        math.inf,
        -math.inf,
        math.nan,
        (1 << 31) + 1,
    ):

        def factory(scale, exponent=exponent):
            value = (
                torch.tensor([0.5, 1.0, 2.0, -2.0], dtype=torch.float64) * scale
            )
            return (value, exponent), {}

        execute(
            f"pow-boundary:{exponent}",
            torch.ops.aten.pow.Tensor_Scalar,
            factory,
        )
    print(
        f"FOREACH_REDUCTION_JIT_PASS kernels={kernels} calls={calls}",
        flush=True,
    )


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent / "AtenOpsCoverage"))
    check_eager()
    check_errors_and_override()
    check_jit()
