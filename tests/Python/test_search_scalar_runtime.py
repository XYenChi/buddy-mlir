# RUN: %PYTHON %s
"""Exercise native scalar search and the unordered CPU comparison rules."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions

PROFILES = (
    (torch.float32, [-float("inf"), -1, 1, 1, float("inf")], float("nan")),
    (torch.float64, [-float("inf"), -1, 1, 1, float("inf")], float("inf")),
    (torch.float32, [-float("inf"), -1, 1, 1, float("inf")], -float("inf")),
    (torch.float32, [-2, -0.0, 0.0, 0.0, 3], -0.0),
    (torch.float16, [-1, 0, 0, 1, 2], 0.5002),
    (torch.bfloat16, [-2, -1, 0, 1, 2], -0.5002),
    (torch.int64, [-7, -3, -2, 1, 4], -2.75),
    (torch.int64, [0, 1, 2, 3, 4], 2),
    (torch.int64, [], 2),
)
SCALAR_OVERLOADS = (
    ("searchsorted", "Scalar"),
    ("searchsorted", "Scalar_out"),
    ("bucketize", "Scalar"),
)
TENSOR_OVERLOADS = (
    ("searchsorted", "Tensor"),
    ("searchsorted", "Tensor_out"),
    ("bucketize", "Tensor"),
    ("bucketize", "Tensor_out"),
)


def check(op, overload, profile, right):
    dtype, boundaries, value = profile
    target = getattr(getattr(torch.ops.aten, op), overload)
    is_scalar = overload.startswith("Scalar")
    is_out = overload.endswith("out")
    out_int32 = right
    output_dtype = torch.int32 if out_int32 else torch.int64
    flags = {"right": right, "out_int32": out_int32}
    if op == "searchsorted" and right:
        flags = {"side": "right", "out_int32": out_int32}

    def call(boundaries, *tail):
        search = value if is_scalar else tail[0]
        args = (
            (boundaries, search)
            if op == "searchsorted"
            else (search, boundaries)
        )
        if is_out:
            return target(*args, **flags, out=tail[-1])
        return target(*args, **flags)

    compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
    run = torch.compile(
        call, backend=TorchCompileBackend(compiler), fullgraph=True
    )
    original = torch.tensor(boundaries, dtype=dtype)
    for bound in (original, original + 11):
        before = bound.clone()
        args = ()
        if not is_scalar:
            args = (torch.tensor(value, dtype=dtype),)
        if is_out:
            eager_out = torch.full((), -17, dtype=output_dtype)
            native_out = eager_out.clone()
            expected = call(bound, *args, eager_out)
            result = run(bound, *args, native_out)
            assert result is native_out
        else:
            expected = call(bound, *args)
            result = run(bound, *args)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        torch.testing.assert_close(bound, before, rtol=0, atol=0)
    assert len(compiler.imported_graphs) == 1
    assert any(
        type(node).__name__ in {"SearchSortedOp", "BucketizeOp"}
        for node in compiler.imported_graphs[0]._body
    )


def main():
    kernels = 0
    for op, overload in SCALAR_OVERLOADS + TENSOR_OVERLOADS:
        for profile in PROFILES:
            if (
                overload.startswith("Tensor")
                and profile[0] == torch.int64
                and isinstance(profile[-1], float)
            ):
                continue
            for right in (False, True):
                try:
                    check(op, overload, profile, right)
                except Exception as error:
                    raise AssertionError(
                        f"{op}.{overload} {profile} {right=}"
                    ) from error
                kernels += 1
    print(
        f"SCALAR_SEARCH_NATIVE_CONTRACT_PASS kernels={kernels} calls={2 * kernels}"
    )


if __name__ == "__main__":
    main()
