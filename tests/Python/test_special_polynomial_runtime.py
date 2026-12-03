# RUN: %PYTHON %s
"""Compare original ATen polynomial overloads and Buddy CPU JIT writeback."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend

FAMILIES = (
    *(f"chebyshev_polynomial_{kind}" for kind in "tuvw"),
    *(f"shifted_chebyshev_polynomial_{kind}" for kind in "tuvw"),
    "hermite_polynomial_h",
    "hermite_polynomial_he",
    "laguerre_polynomial_l",
    "legendre_polynomial_p",
)


def check(packet, variant, args, out_dtype=None):
    torch._dynamo.reset()
    op = getattr(packet, variant)
    compiler = DynamoCompiler()

    if variant.endswith("out"):
        functional = (
            "default" if variant == "out" else variant.removesuffix("_out")
        )
        shape = getattr(packet, functional)(*args).shape
        write_dtype = out_dtype or next(
            entry.dtype for entry in args if isinstance(entry, torch.Tensor)
        )
        dst = torch.full(shape, 17, dtype=write_dtype)
        expected = op(*args, out=dst.clone())

        def invoke(x, n, destination):
            return op(x, n, out=destination)

        compiled = torch.compile(
            invoke, backend=TorchCompileBackend(compiler), fullgraph=True
        )
        actual = compiled(*args, dst)
        assert actual is dst
    else:
        expected = op(*args)

        def invoke(x, n):
            return op(x, n)

        compiled = torch.compile(
            invoke, backend=TorchCompileBackend(compiler), fullgraph=True
        )
        actual = compiled(*args)

    torch.testing.assert_close(actual, expected, equal_nan=True)
    zeros = expected == 0
    torch.testing.assert_close(
        torch.signbit(actual[zeros]), torch.signbit(expected[zeros])
    )
    assert len(compiler.imported_graphs) == 1
    graph = compiler.imported_graphs[0]
    graph.lower_to_top_level_ir()
    ir_text = str(graph._imported_module)
    assert "scf.while" in ir_text


def main():
    x_f32 = torch.tensor(
        [
            -1.25,
            -1.0,
            -0.99999994,
            -0.3,
            -0.0,
            0.0,
            0.15,
            0.5,
            0.85,
            0.99999994,
            1.0,
            1.25,
            float("nan"),
            float("inf"),
            float("-inf"),
        ],
        dtype=torch.float32,
    )[:, None]
    n_f32 = torch.tensor(
        [-3.99, -0.99, 0, 1.99, 2, 4, 5, 6, 7, 8, 9, 17.99, 31, 64],
        dtype=torch.float32,
    )
    count = 0
    for name in FAMILIES:
        packet = getattr(torch.ops.aten, f"special_{name}")
        shifted = name.startswith("shifted_")
        x = torch.tensor(
            [-1.25, -1, -0.0, 0.275, 0.83, 1, 1.125, float("nan")],
            dtype=torch.float64,
        )
        n = torch.tensor(
            [-3.5, 0, 0.99, 1, 2, 7.9, 9, 19.75], dtype=torch.float64
        )
        for variant, args in (
            ("default", (x[:, None], n)),
            ("out", (x[:, None], n)),
            ("n_scalar", (x, 19.75)),
            ("n_scalar_out", (x, 19.75)),
            ("x_scalar", (0.275 if shifted else -0.125, n)),
            ("x_scalar_out", (0.275 if shifted else -0.125, n)),
            ("default", (x_f32, n_f32)),
        ):
            try:
                check(packet, variant, args)
            except Exception as exc:
                raise AssertionError(f"{name}.{variant}") from exc
            count += 1

    cheby = torch.ops.aten.special_chebyshev_polynomial_t
    check(cheby, "default", (torch.tensor(-0.0), torch.tensor(1)))
    check(cheby, "default", (torch.empty(0, 1), torch.tensor([0, 1, 19])))
    check(
        cheby,
        "out",
        (torch.tensor([0.25], dtype=torch.float32), torch.tensor([9])),
        torch.float64,
    )
    h = torch.ops.aten.special_hermite_polynomial_h
    check(
        h,
        "default",
        (
            torch.tensor([0.25, 0.25, 0.25, 0.25]),
            torch.tensor([129, float("inf"), float("-inf"), float("nan")]),
        ),
    )
    print(f"SPECIAL_POLYNOMIAL_JIT_PASS cases={count + 4}")


if __name__ == "__main__":
    main()
