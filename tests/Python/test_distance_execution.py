# RUN: %PYTHON %s
"""Execute original ATen distance overloads through the Buddy native backend."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "AtenOpsCoverage"))


def check_norms():
    d = {"cases": []}
    import aten_coverage_runner as runner
    import torch
    from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
    from buddy.compiler.ops import tosa

    d["runtime"] = {
        "python": sys.version,
        "torch": torch.__version__,
        "torch_git": torch.version.git_version,
    }
    for dtype in [torch.float32, torch.float64]:
        for p in [0.0, 0.5, 1.0, 2.0, 3.0, float("inf")]:
            for family in [
                "pdist_forward",
                "cdist_forward",
                "pdist_backward",
                "cdist_backward",
            ]:
                for out_variant in [False, True]:
                    packet = getattr(torch.ops.aten, "_" + family)
                    op = packet.out if out_variant else packet.default

                    def call(*values, op=op, out_variant=out_variant):
                        return (
                            op(*values[:-1], out=values[-1])
                            if out_variant
                            else op(*values)
                        )

                    torch._dynamo.reset()
                    compiler = DynamoCompiler(
                        primary_registry=tosa.ops_registry,
                        aot_autograd_decomposition=dict(runner.inductor_decomp),
                        enable_external_calls=True,
                    )
                    compiled = torch.compile(
                        call,
                        backend=TorchCompileBackend(compiler),
                        fullgraph=True,
                    )
                    for profile in [0, 1]:
                        scale = 1.0 if profile == 0 else -0.625
                        x = (
                            torch.tensor(
                                [[0.0, 1.0], [3.0, -1.0], [0.0, 1.0]],
                                dtype=dtype,
                            )
                            * scale
                        )
                        y = (
                            torch.tensor(
                                [
                                    [[0.0, 1.0], [-1.0, 2.0]],
                                    [[2.0, 1.0], [-2.0, 1.0]],
                                ],
                                dtype=dtype,
                            )
                            * scale
                        )
                        factor = 1.0 if profile == 0 else 1.25
                        if family == "pdist_forward":
                            args = (x, p)
                        elif family == "cdist_forward":
                            args = (x.unsqueeze(0), y, p, 2)
                        elif family == "pdist_backward":
                            args = (
                                torch.tensor([0.5, -1.0, 0.25], dtype=dtype),
                                x,
                                p,
                                torch.pdist(x, p) * factor,
                            )
                        else:
                            args = (
                                torch.linspace(
                                    -0.75, 1.25, 12, dtype=dtype
                                ).reshape(2, 3, 2),
                                x.unsqueeze(0),
                                y,
                                p,
                                torch.cdist(
                                    x.unsqueeze(0),
                                    y,
                                    p,
                                    compute_mode="donot_use_mm_for_euclid_dist",
                                )
                                * factor,
                            )
                        original = [
                            (a, a.clone())
                            for a in args
                            if isinstance(a, torch.Tensor)
                        ]
                        ref = tuple(
                            a.clone() if isinstance(a, torch.Tensor) else a
                            for a in args
                        )
                        if out_variant:
                            expected = op(
                                *ref, out=torch.empty_like(packet.default(*ref))
                            )
                            buf = torch.full_like(expected, float("nan"))
                            ptr = buf.data_ptr()
                            actual = compiled(*args, buf)
                            assert actual.data_ptr() == buf.data_ptr() == ptr
                            torch.testing.assert_close(
                                buf, expected, equal_nan=True
                            )
                        else:
                            expected = op(*ref)
                            actual = compiled(*args)
                        torch.testing.assert_close(
                            actual, expected, equal_nan=True
                        )
                        for a, b in original:
                            torch.testing.assert_close(
                                a, b, rtol=0, atol=0, equal_nan=True
                            )
                    assert len(compiler._imported_graphs) == 1
                    d["cases"].append(
                        {
                            "family": family,
                            "dtype": str(dtype),
                            "p": str(p),
                            "out": out_variant,
                            "status": "pass",
                            "calls": 2,
                        }
                    )
                    print(
                        "DISTANCE_EXECUTION_CASE_PASS",
                        dtype,
                        p,
                        family,
                        out_variant,
                        flush=True,
                    )
    assert len(d["cases"]) == 96
    d["status"] = "passed"
    d["native_kernels"] = 96
    d["native_calls"] = 192
    print("DISTANCE_EXECUTION_JIT_PASS kernels=96 calls=192", flush=True)


def check_mm():
    d = {"cases": []}
    import aten_coverage_runner as runner
    import torch
    from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
    from buddy.compiler.ops import tosa

    for dtype in [torch.float16, torch.bfloat16, torch.float32, torch.float64]:
        for profile in ["small", "batch", "large"]:
            for out_variant in [False, True]:
                op = (
                    torch.ops.aten._cdist_forward.out
                    if out_variant
                    else torch.ops.aten._cdist_forward.default
                )
                mode = 0 if profile == "large" else 1

                def call(
                    a, b, out=None, op=op, mode=mode, out_variant=out_variant
                ):
                    return (
                        op(a, b, 2.0, mode, out=out)
                        if out_variant
                        else op(a, b, 2.0, mode)
                    )

                torch._dynamo.reset()
                compiler = DynamoCompiler(
                    primary_registry=tosa.ops_registry,
                    aot_autograd_decomposition=dict(runner.inductor_decomp),
                    enable_external_calls=True,
                )
                compiled = torch.compile(
                    call, backend=TorchCompileBackend(compiler), fullgraph=True
                )
                error = 0.0
                for scale in [1.0, -0.625]:
                    if profile == "large":
                        a = (
                            torch.arange(78, dtype=dtype).reshape(26, 3)
                            * 0.25
                            * scale
                        )
                        b = (
                            torch.tensor(
                                [[0.0, 1.0, 2.0], [3.0, -2.0, 1.0]], dtype=dtype
                            )
                            * scale
                        )
                    else:
                        a = (
                            torch.tensor(
                                [[0.0, 1.0], [3.0, -1.0], [0.0, 1.0]],
                                dtype=dtype,
                            )
                            * scale
                        )
                        b = (
                            torch.tensor(
                                [
                                    [0.0, 1.0],
                                    [-1.0, 2.0],
                                    [2.0, 1.0],
                                    [-2.0, 1.0],
                                ],
                                dtype=dtype,
                            )
                            * scale
                        )
                        if profile == "batch":
                            a = a.unsqueeze(0)
                            b = torch.stack((b, b * 1.5))
                    ref = torch.ops.aten._cdist_forward.default(a, b, 2.0, mode)
                    if out_variant:
                        out = torch.full_like(ref, float("nan"))
                        ptr = out.data_ptr()
                        actual = compiled(a, b, out)
                        assert actual.data_ptr() == out.data_ptr() == ptr
                    else:
                        actual = compiled(a, b)
                    torch.testing.assert_close(actual, ref, equal_nan=True)
                    error = max(error, (actual - ref).abs().max().item())
                d["cases"].append(
                    {
                        "dtype": str(dtype),
                        "profile": profile,
                        "out": out_variant,
                        "mode": mode,
                        "status": "pass",
                        "max_abs": error,
                        "calls": 2,
                    }
                )
                print(
                    "DISTANCE_MM_CASE_PASS",
                    dtype,
                    profile,
                    out_variant,
                    flush=True,
                )
    assert len(d["cases"]) == 24
    d["status"] = "passed"
    print("DISTANCE_MM_JIT_PASS kernels=24 calls=48", flush=True)


def check_nonfinite():
    d = {"cases": []}
    import aten_coverage_runner as runner
    import torch
    from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
    from buddy.compiler.ops import tosa

    for dtype in [torch.float32, torch.float64]:
        for p in [0.0, 2.0, float("inf")]:
            for family in [
                "pdist_forward",
                "cdist_forward",
                "pdist_backward",
                "cdist_backward",
            ]:
                op = getattr(torch.ops.aten, "_" + family).default

                def call(*values, op=op):
                    return op(*values)

                torch._dynamo.reset()
                compiler = DynamoCompiler(
                    primary_registry=tosa.ops_registry,
                    aot_autograd_decomposition=dict(runner.inductor_decomp),
                    enable_external_calls=True,
                )
                compiled = torch.compile(
                    call, backend=TorchCompileBackend(compiler), fullgraph=True
                )
                for special in ["finite", "nan", "inf", "signed_zero"]:
                    x = torch.arange(99, dtype=dtype).reshape(3, 33) / 8.0
                    x[1] = x[0]
                    y = torch.arange(66, dtype=dtype).reshape(2, 33) / 16.0
                    if special == "nan":
                        x[0, 0] = float("nan")
                    elif special == "inf":
                        x[0, 0] = float("inf")
                        x[1, 0] = float("inf")
                    elif special == "signed_zero":
                        x[:] = 0.0
                        x[0, :] = -0.0
                        y[:] = -0.0
                    if family == "pdist_forward":
                        args = (x, p)
                    elif family == "cdist_forward":
                        args = (x, y, p, 2)
                    elif family == "pdist_backward":
                        args = (
                            torch.tensor([0.5, -1.0, 0.25], dtype=dtype),
                            x,
                            p,
                            torch.pdist(x, p),
                        )
                    else:
                        args = (
                            torch.linspace(-0.75, 1.25, 6, dtype=dtype).reshape(
                                3, 2
                            ),
                            x,
                            y,
                            p,
                            torch.cdist(
                                x,
                                y,
                                p,
                                compute_mode="donot_use_mm_for_euclid_dist",
                            ),
                        )
                    expected = op(*args)
                    actual = compiled(*args)
                    torch.testing.assert_close(actual, expected, equal_nan=True)
                    d["cases"].append(
                        {
                            "family": family,
                            "dtype": str(dtype),
                            "p": str(p),
                            "profile": special,
                            "status": "pass",
                        }
                    )
                    print(
                        "DISTANCE_BOUNDARY_PASS",
                        dtype,
                        p,
                        family,
                        special,
                        flush=True,
                    )
    assert len(d["cases"]) == 96
    d["status"] = "passed"
    print("DISTANCE_NONFINITE_JIT_PASS kernels=24 calls=96", flush=True)


def check_empty():
    import torch
    from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
    from buddy.compiler.ops import tosa

    kernels = rejected = mixed = 0
    for dtype in (torch.float32, torch.float64):
        for shape, cross in (
            ((0, 3), False),
            ((3, 0), False),
            ((0, 3), True),
            ((2, 0), True),
        ):
            op = (
                torch.ops.aten._cdist_forward.default
                if cross
                else torch.ops.aten._pdist_forward.default
            )
            value = torch.empty(shape, dtype=dtype)
            args = (
                (value, torch.empty((3, shape[1]), dtype=dtype), 2.0, 2)
                if cross
                else (value, 1.0)
            )

            def call(*values, op=op):
                return op(*values)

            torch._dynamo.reset()
            compiler = DynamoCompiler(primary_registry=tosa.ops_registry)
            compiled = torch.compile(
                call, backend=TorchCompileBackend(compiler), fullgraph=True
            )
            torch.testing.assert_close(
                compiled(*args), op(*args), rtol=0, atol=0
            )
            kernels += 1
        other = torch.float64 if dtype == torch.float32 else torch.float32
        value = torch.ops.aten._cdist_forward.default(
            torch.empty((0, 3), dtype=dtype),
            torch.empty((2, 3), dtype=other),
            2.0,
            2,
        )
        assert value.shape == (0, 2) and value.dtype == dtype
        mixed += 1
    for dtype in (torch.int64, torch.bool):
        args = (
            torch.empty((0, 3), dtype=dtype),
            torch.empty((2, 3), dtype=dtype),
            2.0,
            2,
        )

        def call(*values):
            return torch.ops.aten._cdist_forward.default(*values)

        try:
            call(*args)
        except RuntimeError as error:
            assert "floating" in str(error)
        else:
            raise AssertionError("CPU cdist accepted an integral empty input")
        torch._dynamo.reset()
        compiled = torch.compile(
            call,
            backend=TorchCompileBackend(
                DynamoCompiler(primary_registry=tosa.ops_registry)
            ),
            fullgraph=True,
        )
        try:
            compiled(*args)
        except RuntimeError as error:
            assert "floating" in str(error)
        else:
            raise AssertionError("Buddy cdist accepted an integral empty input")
        rejected += 1
    assert kernels == 8 and mixed == 2 and rejected == 2
    print(
        "DISTANCE_EMPTY_CONTRACT_PASS native_kernels=8 eager_mixed=2 rejected=2",
        flush=True,
    )


if __name__ == "__main__":
    check_norms()
    check_mm()
    check_nonfinite()
    check_empty()
    print("DISTANCE_NATIVE_JIT_PASS kernels=144 calls=336", flush=True)
