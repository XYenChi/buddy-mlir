# RUN: %PYTHON %s
"""Kaiser/Cephes reference checks and real runtime-input Buddy JIT checks."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from buddy.compiler.kaiser_decompositions import (
    _modified_bessel_i0,
    kaiser_decompositions,
)
from buddy.compiler.ops import tosa


def arguments(target, length, periodic, beta):
    overload = target._schema.overload_name
    args = [length]
    if overload:
        args.append(periodic)
    if overload == "beta":
        args.append(beta)
    return tuple(args)


def check_equal(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    torch.testing.assert_close(actual, expected, equal_nan=True)


def i0_values(dtype):
    return torch.tensor(
        [-20, -12, -8.001, -8, -7.999, 0, 1, 7.999, 8, 8.001, 12, 20],
        dtype=dtype,
    )


def check_decompositions():
    table = kaiser_decompositions()
    assert len(table) == 3
    count = 0
    for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        for target, decompose in table.items():
            overload = target._schema.overload_name
            periodic_values = (False, True) if overload else (True,)
            betas = (
                (0, 1, 7.999, 8, 8.001, 12, 20, -12, 80)
                if overload == "beta"
                else (12,)
            )
            for length in (0, 1, 2, 5, 8, 17):
                for periodic in periodic_values:
                    for beta in betas:
                        args = arguments(target, length, periodic, beta)
                        check_equal(
                            decompose(*args, dtype=dtype),
                            target(*args, dtype=dtype),
                        )
                        count += 1
        # Preserve native arange's initial low-dtype index rounding before
        # opmath conversion, including indices beyond exact Half/BFloat16 range.
        target = torch.ops.aten.kaiser_window.beta
        for length in (257, 2051):
            args = (length, False, 12)
            check_equal(
                table[target](*args, dtype=dtype), target(*args, dtype=dtype)
            )
            count += 1
        for beta in (float("nan"), float("inf")):
            args = (8, False, beta)
            check_equal(
                table[target](*args, dtype=dtype), target(*args, dtype=dtype)
            )
            count += 1

    for dtype in (torch.float32, torch.float64):
        value = i0_values(dtype)
        check_equal(_modified_bessel_i0(value), torch.i0(value))

    target = torch.ops.aten.kaiser_window.beta
    for length, kwargs in (
        (-1, {}),
        (0, {"dtype": torch.int64}),
        (1, {"dtype": torch.int32}),
        (0, {"layout": torch.sparse_coo}),
    ):
        try:
            target(length, False, 12, **kwargs)
        except (RuntimeError, TypeError) as error:
            try:
                table[target](length, False, 12, **kwargs)
            except type(error):
                continue
            raise AssertionError("Kaiser accepted invalid inputs") from error
        raise AssertionError("Kaiser reference accepted invalid inputs")

    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        check_equal(table[target](8, False, 12), target(8, False, 12))
    finally:
        torch.set_default_dtype(previous_dtype)

    def custom(*args, **kwargs):
        raise AssertionError("Only checking override identity")

    caller = {target: custom}
    assert kaiser_decompositions(caller)[target] is custom
    assert caller == {target: custom}
    print(f"KAISER_DECOMPOSITIONS targets={len(table)} comparisons={count}")


def i0_runtime(values):
    return (_modified_bessel_i0(values),)


def run_jit(function, inputs):
    torch._dynamo.reset()
    compiler = DynamoCompiler(primary_registry=tosa.ops_registry)
    for target, decompose in kaiser_decompositions().items():
        assert compiler._aot_autograd_decomposition[target] is decompose
    compiled = torch.compile(
        function, backend=TorchCompileBackend(compiler), fullgraph=True
    )
    actual = compiled(*inputs)
    assert len(compiler._imported_graphs) == 1
    return actual, compiler


def factory(target, args, dtype):
    def function(anchor):
        return (target(*args, dtype=dtype) + anchor * 0,)

    return function


def out_factory(target, args):
    def function(out):
        return (target(*args, out=out),)

    return function


def check_jit():
    count = 0
    for dtype in (torch.float32, torch.float64):
        values = i0_values(dtype)
        actual, compiler = run_jit(i0_runtime, (values,))
        check_equal(actual[0], torch.i0(values))
        node_names = {
            type(node).__name__ for node in compiler._imported_graphs[0].body
        }
        assert "PlaceholderOp" in node_names and "ExpOp" in node_names
        count += 1
        for target in kaiser_decompositions():
            cases = [
                (0, False, 12),
                (1, True, 12),
                (5, False, 12),
                (8, True, 12),
            ]
            if target._schema.overload_name == "beta":
                cases += [
                    (5, False, 20),
                    (8, True, 20),
                    (8, False, 0),
                    (8, False, -12),
                ]
            for length, periodic, beta in cases:
                args = arguments(target, length, periodic, beta)
                function = factory(target, args, dtype)
                anchor = torch.tensor(0.125, dtype=dtype)
                actual, _ = run_jit(function, (anchor,))
                check_equal(actual[0], function(anchor)[0])
                count += 1

            overload = target._schema.overload_name
            out_name = f"{overload}_out" if overload else "out"
            out_target = getattr(torch.ops.aten.kaiser_window, out_name)
            args = arguments(target, 8, False, 20)
            function = out_factory(out_target, args)
            output = torch.full((8,), -17.0, dtype=dtype)
            actual, _ = run_jit(function, (output,))
            expected = target(*args, dtype=dtype)
            check_equal(actual[0], expected)
            check_equal(output, expected)
            assert actual[0].data_ptr() == output.data_ptr()
            count += 1
    print(f"KAISER_JIT_PASS cases={count}")


check_decompositions()
check_jit()
