# RUN: %PYTHON %s
"""Check window decomposition boundaries and actual JIT/out mutation results."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from buddy.compiler.ops import tosa
from buddy.compiler.torch_decompositions import (
    default_decompositions,
    foreach_decompositions,
    window_decompositions,
)


def arguments(target, length, periodic, custom=False):
    overload = target._schema.overload_name
    args = [length]
    if overload != "":
        args.append(periodic)
    if "alpha" in overload:
        args.append(1.25 if custom else 0.54)
    if "beta" in overload:
        args.append(-0.4 if custom else 0.46)
    return tuple(args)


def check_equal(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    torch.testing.assert_close(actual, expected, equal_nan=True)


def check_decompositions():
    table = window_decompositions()
    assert len(table) == 8
    count = 0
    for target, decompose in table.items():
        for dtype in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        ):
            for length in (0, 1, 2, 5, 8):
                for periodic in (False, True):
                    for custom in (False, True):
                        args = arguments(target, length, periodic, custom)
                        check_equal(
                            decompose(*args, dtype=dtype),
                            target(*args, dtype=dtype),
                        )
                        count += 1
        for length, kwargs in (
            (-1, {}),
            (0, {"dtype": torch.int64}),
            (1, {"dtype": torch.int32}),
            (0, {"layout": torch.sparse_coo}),
        ):
            args = arguments(target, length, False)
            try:
                target(*args, **kwargs)
            except (RuntimeError, TypeError) as error:
                try:
                    decompose(*args, **kwargs)
                except type(error):
                    continue
                raise AssertionError(
                    f"{target} accepted invalid inputs"
                ) from error
            raise AssertionError(f"{target} reference accepted invalid inputs")

    target = torch.ops.aten.hamming_window.periodic_alpha_beta

    def custom(*args, **kwargs):
        raise AssertionError("Only checking caller override identity")

    caller = {target: custom}
    assert default_decompositions(caller)[target] is custom
    assert caller == {target: custom}
    compiler = DynamoCompiler(aot_autograd_decomposition=caller)
    registered = compiler._aot_autograd_decomposition
    assert registered[target] is custom
    assert foreach_decompositions().keys() <= registered.keys()
    print(f"WINDOW_DECOMPOSITIONS targets={len(table)} comparisons={count}")


def compiled_factory(target, args, dtype):
    def function(anchor):
        # A runtime input keeps the factory inside a real compiled graph.
        # The window itself is constructed by the ATen decomposition.
        return (target(*args, dtype=dtype) + anchor,)

    return function


def compiled_out_factory(target, args):
    def function(out):
        return (target(*args, out=out),)

    return function


def run_jit(function, inputs):
    torch._dynamo.reset()
    compiler = DynamoCompiler(primary_registry=tosa.ops_registry)
    compiled = torch.compile(
        function, backend=TorchCompileBackend(compiler), fullgraph=True
    )
    actual = compiled(*inputs)
    assert len(compiler._imported_graphs) == 1
    return actual


def check_jit():
    count = 0
    for dtype in (torch.float32, torch.float64):
        for target in window_decompositions():
            cases = [(0, False), (1, True), (5, False), (8, True)]
            for length, periodic in cases:
                args = arguments(target, length, periodic, custom=True)
                function = compiled_factory(target, args, dtype)
                anchor = torch.tensor(0.125, dtype=dtype)
                actual = run_jit(function, (anchor,))
                check_equal(actual[0], function(anchor)[0])
                count += 1

            packet = getattr(torch.ops.aten, target._schema.name.split("::")[1])
            overload = target._schema.overload_name
            out_name = f"{overload}_out" if overload else "out"
            out_target = getattr(packet, out_name)
            args = arguments(target, 8, False, custom=True)
            function = compiled_out_factory(out_target, args)
            out = torch.full((8,), -17.0, dtype=dtype)
            actual = run_jit(function, (out,))
            expected = target(*args, dtype=dtype)
            check_equal(actual[0], expected)
            check_equal(out, expected)
            assert actual[0].data_ptr() == out.data_ptr()
            count += 1
    print(f"WINDOW_JIT_PASS cases={count}")


check_decompositions()
check_jit()
