# RUN: %PYTHON %s
"""Replay ATen assertions and quantile bounds through the same native callable."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions


def compile_native(function):
    compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
    compiled = torch.compile(
        function, backend=TorchCompileBackend(compiler), fullgraph=True
    )
    return compiled, compiler


def assert_same_error(eager, compiled, args):
    try:
        eager(*args)
    except RuntimeError as error:
        expected = str(error)
    else:
        raise AssertionError("Invalid reference call succeeded")
    try:
        compiled(*args)
    except RuntimeError as error:
        assert str(error) == expected, (str(error), expected)
    else:
        raise AssertionError("Invalid native call succeeded")


def check_assertions():
    def plain(condition):
        torch.ops.aten._assert_async.default(condition)

    def labeled(condition):
        torch.ops.aten._assert_async.msg(condition, "native guard")

    def two_guards(first, second, value):
        torch.ops.aten._assert_async.msg(first, "first guard")
        torch.ops.aten._assert_async.msg(second, "second guard")
        return value + 7, value + 2

    count = 0
    for original in (plain, labeled):
        for dtype in (torch.bool, torch.int32, torch.float64, torch.complex64):
            compiled, compiler = compile_native(original)
            good = torch.tensor([1], dtype=dtype)
            bad = torch.tensor([0], dtype=dtype)
            assert original(good) is compiled(good) is None
            assert_same_error(original, compiled, (bad,))
            assert compiled(good) is None
            assert len(compiler.imported_graphs) == 1
            count += 1
        for shape in ((0,), (2,)):
            compiled, compiler = compile_native(original)
            ambiguous = torch.ones(shape)
            assert_same_error(original, compiled, (ambiguous,))
            assert len(compiler.imported_graphs) == 1
            count += 1

    compiled, compiler = compile_native(two_guards)
    true, false = torch.tensor(True), torch.tensor(False)
    value = torch.arange(6, dtype=torch.float64).reshape(2, 3)
    expected = two_guards(true, true, value)
    torch.testing.assert_close(compiled(true, true, value), expected)
    for conditions in ((false, false), (false, true), (true, false)):
        assert_same_error(two_guards, compiled, (*conditions, value))
    torch.testing.assert_close(compiled(true, true, value), expected)
    assert len(compiler.imported_graphs) == 1
    return count + 1


def check_quantile():
    aten = torch.ops.aten
    count = 0
    x = torch.tensor([[3.0, 1.0, 7.0], [4.0, float("nan"), -5.0]])
    for name in ("quantile", "nanquantile"):
        packet = getattr(aten, name)
        public = getattr(torch, name)

        def functional(source, q, packet=packet):
            return packet.default(source, q, 1)

        def out_variant(source, q, out, packet=packet):
            return packet.out(source, q, 1, out=out)

        def builtin(source, q, public=public):
            return public(input=source, q=q, dim=1)

        def method(source, q, method_name=name):
            return getattr(source, method_name)(q=q, dim=1)

        def intermediate(source, q, packet=packet):
            return packet.default(source, q + 0.5, 1)

        for original, with_out in (
            (functional, False),
            (out_variant, True),
            (builtin, False),
            (method, False),
            (intermediate, False),
        ):
            for shape in ((), (3,)):
                good = torch.full(shape, 0.25)
                bad_values = (1.25, -1.25, float("nan"), float("inf"))
                compiled, compiler = compile_native(original)
                args = (x, good)
                destination = None
                if with_out:
                    expected = functional(x, good)
                    destination = torch.full(
                        expected.shape, -17, dtype=expected.dtype
                    )
                    args = (*args, destination)
                    assert compiled(*args) is destination
                    torch.testing.assert_close(
                        destination, expected, equal_nan=True
                    )
                else:
                    torch.testing.assert_close(
                        compiled(*args), original(*args), equal_nan=True
                    )

                def make_args(level, good=good, destination=destination):
                    invalid = good.clone()
                    if invalid.ndim:
                        invalid[-1] = level
                    else:
                        invalid.fill_(level)
                    return (
                        (x, invalid)
                        if destination is None
                        else (
                            x,
                            invalid,
                            destination,
                        )
                    )

                for level in bad_values:
                    if destination is not None:
                        destination.fill_(-17)
                    assert_same_error(original, compiled, make_args(level))
                    if destination is not None:
                        assert torch.all(destination == -17)
                    count += 1

                if destination is None:
                    torch.testing.assert_close(
                        compiled(*args), original(*args), equal_nan=True
                    )
                else:
                    assert compiled(*args) is destination
                    torch.testing.assert_close(
                        destination, functional(x, good), equal_nan=True
                    )
                assert len(compiler.imported_graphs) == 1
    return count


def check_assertion_writeback_order():
    def direct(value, condition):
        value.add_(7)
        torch.ops.aten._assert_async.msg(condition, "stop before second write")
        value.mul_(2)
        return value + 1

    def indexed_write(value, condition):
        value[0] = 9
        torch.ops.aten._assert_async.msg(condition, "stop after indexed write")
        value[-1] = 4
        return value + 1

    def inplace_arithmetic(value, condition):
        value += 7
        torch.ops.aten._assert_async.msg(condition, "stop after in-place add")
        value *= 2
        return value + 1

    def quantile_after_write(value, q, out, counter):
        torch.ops.aten.add_.Scalar(counter, 1)
        result = torch.ops.aten.quantile.out(value, q, 1, out=out)
        torch.ops.aten.add_.Scalar(counter, 4)
        return result

    true, false = torch.tensor(True), torch.tensor(False)
    for original in (direct, indexed_write, inplace_arithmetic):
        compiled, compiler = compile_native(original)
        expected, actual = torch.ones(3), torch.ones(3)
        torch.testing.assert_close(
            compiled(actual, true), original(expected, true)
        )
        torch.testing.assert_close(actual, expected)
        expected, actual = torch.ones(3), torch.ones(3)
        assert_same_error(
            lambda cond, original=original, expected=expected: original(
                expected, cond
            ),
            lambda cond, compiled=compiled, actual=actual: compiled(
                actual, cond
            ),
            (false,),
        )
        torch.testing.assert_close(actual, expected)
        assert len(compiler.imported_graphs) == 2

    compiled, compiler = compile_native(quantile_after_write)
    x = torch.tensor([[3.0, 1.0, 7.0], [4.0, 9.0, -5.0]])
    q = torch.tensor(0.5)
    good_dest, good_counter = torch.zeros(2), torch.zeros(())
    assert compiled(x, q, good_dest, good_counter) is good_dest
    torch.testing.assert_close(good_dest, torch.quantile(x, q, dim=1))
    torch.testing.assert_close(good_counter, torch.tensor(5.0))
    expected_dest, expected_count = torch.full((2,), -17.0), torch.zeros(())
    actual_dest, actual_count = expected_dest.clone(), expected_count.clone()
    assert_same_error(
        lambda invalid: quantile_after_write(
            x, invalid, expected_dest, expected_count
        ),
        lambda invalid: compiled(x, invalid, actual_dest, actual_count),
        (torch.tensor(1.25),),
    )
    torch.testing.assert_close(actual_dest, expected_dest)
    torch.testing.assert_close(actual_count, expected_count)
    assert len(compiler.imported_graphs) == 2
    print("ASSERTION_WRITEBACK_ORDER_PASS cases=4")


def main():
    assert_runs = check_assertions()
    boundary_cases = check_quantile()
    check_assertion_writeback_order()
    print(f"RUNTIME_ASSERT_JIT_PASS kernels={assert_runs}")
    print(f"QUANTILE_RANGE_JIT_PASS error_cases={boundary_cases}")


if __name__ == "__main__":
    main()
