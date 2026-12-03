# RUN: %PYTHON %s | FileCheck %s
# CHECK: ZETA_NATIVE_PASS kernels=28 calls=56

"""Compare every original ATen Zeta form with native CPU, including poles."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend

PACKET = torch.ops.aten.special_zeta
X = (
    [1, 1.125, 2, 2.5, 3, 4, 0.5, float("nan")],
    [2.75, -2, 4.125, 3, 4, 0, 12, float("inf")],
)
Q = (
    [-8.25, -2.8, -1, -0.0, 0.25, 0.75, 4, float("nan")],
    [-55.5, -3.5, -0.25, 0.5, 1.25, 10, 602, float("inf")],
)


def get_functions(variant):
    target = getattr(PACKET, variant)
    if variant in ("out", "self_scalar_out", "other_scalar_out"):

        def op(a, b, out):
            return target(a, b, out=out)
    else:

        def op(a, b):
            return target(a, b)

    torch._dynamo.reset()
    compiler = DynamoCompiler()
    return (
        op,
        torch.compile(
            op, backend=TorchCompileBackend(compiler), fullgraph=True
        ),
        compiler,
    )


def cases(variant):
    if variant.startswith("self_scalar"):
        return (1.0, 2.75, 4.0)
    if variant.startswith("other_scalar"):
        return (0.0, -0.5, 2.5)
    return (None,)


def inputs(variant, scalar, x, q):
    if variant.startswith("self_scalar"):
        return scalar, q.reshape(2, 4)
    if variant.startswith("other_scalar"):
        return x.reshape(2, 4), scalar
    return x.reshape(8, 1), q.reshape(1, 8)


def main():
    kernels = 0
    for variant in (
        "default",
        "out",
        "self_scalar",
        "other_scalar",
        "self_scalar_out",
        "other_scalar_out",
    ):
        for dtype in (torch.float32, torch.float64):
            for scalar in cases(variant):
                func, compiled, compiler = get_functions(variant)
                for x, q in zip(X, Q):
                    args = inputs(
                        variant,
                        scalar,
                        torch.tensor(x, dtype=dtype),
                        torch.tensor(q, dtype=dtype),
                    )
                    if variant in (
                        "out",
                        "self_scalar_out",
                        "other_scalar_out",
                    ):
                        shape = (8, 8) if variant == "out" else (2, 4)
                        lhs = torch.full(shape, -111, dtype=dtype)
                        rhs = torch.full_like(lhs, -111)
                        expected = func(*args, rhs)
                        actual = compiled(*args, lhs)
                        assert actual is lhs and expected is rhs
                    else:
                        expected = func(*args)
                        actual = compiled(*args)
                    torch.testing.assert_close(
                        actual, expected, rtol=1e-4, atol=1e-5, equal_nan=True
                    )
                assert len(compiler.imported_graphs) == 1
                names = {
                    type(op).__name__ for op in compiler.imported_graphs[0].body
                }
                assert "SpecialZetaOp" in names, names
                kernels += 1
        print("ZETA_NATIVE_CASE_PASS", variant, flush=True)
    print(f"ZETA_NATIVE_PASS kernels={kernels} calls={kernels * 2}", flush=True)


if __name__ == "__main__":
    main()
