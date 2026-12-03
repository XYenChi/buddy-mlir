# RUN: %PYTHON %s
"""Check foreach semantics, compiler override priority and real Buddy JIT."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from buddy.compiler.ops import tosa
from buddy.compiler.torch_decompositions import foreach_decompositions


def check_outputs(actual, expected):
    assert len(actual) == len(expected)
    for result, reference in zip(actual, expected):
        assert result.shape == reference.shape
        assert result.dtype == reference.dtype
        torch.testing.assert_close(result, reference, equal_nan=True)


def tensors(dtype):
    return [
        torch.tensor([[1, 2, 4], [2, 4, 8]], dtype=dtype),
        torch.tensor([1, 2, 4], dtype=dtype),
    ]


def decomposition_args(name, overload, dtype):
    if name == "_foreach_mm":
        return [
            [
                torch.arange(6, dtype=dtype).reshape(3, 2),
                torch.arange(3, dtype=dtype).reshape(1, 3),
            ],
            [
                torch.arange(8, dtype=dtype).reshape(2, 4),
                torch.arange(3, dtype=dtype).reshape(3, 1),
            ],
        ], {}
    values = tensors(dtype)
    other = [torch.tensor([1, 2, 4], dtype=dtype)] * 2
    if overload == "ScalarAndTensor":
        return [2, values], {}
    if name == "_foreach_copy":
        return [values, other], {"non_blocking": True}

    args = [values]
    if name in ("_foreach_addcdiv", "_foreach_addcmul"):
        args.extend((values, other))
    elif name == "_foreach_lerp":
        args.append(values)

    kwargs = {}
    if overload == "List":
        args.append(other)
        if name in ("_foreach_add", "_foreach_sub"):
            kwargs["alpha"] = 2
    elif overload == "Tensor":
        args.append(torch.tensor(2, dtype=dtype))
        if name == "_foreach_add":
            kwargs["alpha"] = 2
    elif overload == "Scalar":
        args.append(2)
    elif overload == "ScalarList":
        args.append([2, 3] if name == "_foreach_pow" else [2, -2])

    return args, kwargs


def check_decompositions():
    table = foreach_decompositions()
    comparisons = 0
    for target, decompose in table.items():
        name = target._schema.name.split("::")[1]
        overload = target._schema.overload_name
        for dtype in (torch.float32, torch.float64, torch.int32, torch.int64):
            args, kwargs = decomposition_args(name, overload, dtype)
            try:
                reference = target(*args, **kwargs)
            except (RuntimeError, TypeError) as error:
                try:
                    decompose(*args, **kwargs)
                except type(error):
                    comparisons += 1
                    continue
                raise AssertionError(
                    f"{target} accepted invalid {dtype} inputs"
                ) from error
            check_outputs(decompose(*args, **kwargs), reference)
            comparisons += 1

    add = torch.ops.aten._foreach_add.List
    for alpha in (0, -0.75, 1.25):
        args = (tensors(torch.float32), tensors(torch.float32))
        check_outputs(table[add](*args, alpha=alpha), add(*args, alpha=alpha))
    mixed = [
        torch.tensor([1], dtype=torch.float32),
        torch.tensor([2], dtype=torch.float64),
    ]
    check_outputs(table[add](mixed, mixed), add(mixed, mixed))
    for target, args, kwargs in (
        (torch.ops.aten._foreach_abs.default, ([],), {}),
        (add, (tensors(torch.float32), tensors(torch.float32)[:1]), {}),
        (
            torch.ops.aten._foreach_add.ScalarList,
            (tensors(torch.float32), [1]),
            {},
        ),
        (add, (tensors(torch.int32), tensors(torch.int32)), {"alpha": 0.5}),
    ):
        try:
            target(*args, **kwargs)
        except (RuntimeError, TypeError) as error:
            try:
                table[target](*args, **kwargs)
            except type(error):
                continue
            raise AssertionError(
                f"{target} decomposition accepted invalid inputs"
            ) from error
        raise AssertionError(
            f"{target} reference unexpectedly accepted invalid inputs"
        )

    bounds = torch.tensor([-0.0, 0.0, float("nan"), 1.0, float("inf")])
    values = torch.tensor([0.0, -0.0, 1.0, float("nan"), -float("inf")])
    for name in ("clamp_min", "clamp_max", "maximum", "minimum"):
        target = getattr(
            getattr(torch.ops.aten, "_foreach_" + name, None), "List", None
        )
        if target is None:
            continue
        actual = table[target]([values], [bounds])
        expected = target([values], [bounds])
        check_outputs(actual, expected)
        zeros = expected[0] == 0
        assert torch.equal(
            actual[0][zeros].signbit(), expected[0][zeros].signbit()
        )

    def custom(*args, **kwargs):
        raise AssertionError("Only checking override identity")

    caller = {add: custom}
    compiler = DynamoCompiler(aot_autograd_decomposition=caller)
    assert compiler._aot_autograd_decomposition[add] is custom
    assert caller == {add: custom}
    assert (
        torch.ops.aten._foreach_abs.default
        in compiler._aot_autograd_decomposition
    )
    print(
        f"FOREACH_DECOMPOSITIONS targets={len(table)} comparisons={comparisons}"
    )


def unary_abs(a):
    return torch.ops.aten._foreach_abs.default([a])


def unary_neg(a, b):
    return torch.ops.aten._foreach_neg.default([a, b])


def binary_add(a, b, c, d):
    return torch.ops.aten._foreach_add.List([a, b], [c, d], alpha=-0.75)


def binary_sub(a, b):
    return torch.ops.aten._foreach_sub.Scalar([a, b], 0.5)


def binary_mul(a, b):
    return torch.ops.aten._foreach_mul.ScalarList([a, b], [1.25, -0.5])


def binary_div(a, b, c, d):
    return torch.ops.aten._foreach_div.List([a, b], [c, d])


def direct_add_alpha(a, b):
    return (torch.add(a, b, alpha=-0.75),)


def direct_sub_alpha(a, b):
    return (torch.sub(a, b, alpha=1.25),)


def list_sin(a, b):
    return torch.ops.aten._foreach_sin.default(self=[a, b])


def list_clamp(a, b, c, d):
    return torch.ops.aten._foreach_clamp_min.List([a, b], [c, d])


def scalar_pow(a, b):
    return torch.ops.aten._foreach_pow.ScalarAndTensor(2, [a, b])


def list_lerp(a, b, c, d):
    return torch.ops.aten._foreach_lerp.ScalarList([a, b], [c, d], [0.25, 0.75])


def tensor_lerp(a, b, c):
    return (torch.lerp(a, b, c * 0.25),)


def list_addcdiv(a, b, c, d):
    return torch.ops.aten._foreach_addcdiv.ScalarList(
        [a, b], [a, b], [c, d], [0.25, -0.5]
    )


def list_addcmul(a, b, c, d):
    return torch.ops.aten._foreach_addcmul.Scalar(
        [a, b], [a, b], [c, d], value=-0.5
    )


def tensor_add(a, b, c, d):
    return torch.ops.aten._foreach_add.Tensor([a, b], d, alpha=0.25)


def list_copy(a, b, c, d):
    return torch.ops.aten._foreach_copy.default(
        [a, b], [c, d], non_blocking=True
    )


def list_zero(a, b):
    return torch.ops.aten._foreach_zero.default([a, b])


def check_jit():
    cases = (
        (unary_abs, 1),
        (unary_neg, 2),
        (binary_add, 4),
        (binary_sub, 2),
        (binary_mul, 2),
        (binary_div, 4),
        (direct_add_alpha, 2),
        (direct_sub_alpha, 2),
        (list_sin, 2),
        (list_clamp, 4),
        (scalar_pow, 2),
        (list_lerp, 4),
        (tensor_lerp, 3),
        (list_addcdiv, 4),
        (list_addcmul, 4),
        (tensor_add, 4),
        (list_copy, 4),
        (list_zero, 2),
    )
    count = 0
    for dtype in (torch.float32, torch.float64):
        values = tensors(dtype)
        inputs = [
            values[0],
            values[1],
            torch.tensor([1, 2, 4], dtype=dtype),
            torch.tensor(2, dtype=dtype),
        ]
        for function, arity in cases:
            compiler = DynamoCompiler(primary_registry=tosa.ops_registry)
            compiled = torch.compile(
                function, backend=TorchCompileBackend(compiler), fullgraph=True
            )
            expected = function(*inputs[:arity])
            actual = compiled(*inputs[:arity])
            check_outputs(actual, expected)
            assert len(compiler._imported_graphs) == 1
            count += 1
    print(f"FOREACH_JIT_PASS cases={count}")


check_decompositions()
check_jit()
