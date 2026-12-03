# RUN: %PYTHON %s | FileCheck %s
# CHECK: BCE_OUT_CALLER_CONTRACT_PASS
"""Native BCE caller geometry, weights, full storage and original alias."""

import json
import math
import sys
import tempfile
import traceback
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from buddy.compiler.ops import tosa
from torch._inductor.decomposition import decompositions

_temporary = tempfile.TemporaryDirectory(prefix="buddy-bce-out-test-")
ROOT = Path(_temporary.name)
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
records = []
errors = []
kernels = []


def encoded(value):
    if isinstance(value, torch.Tensor):
        return {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "stride": list(value.stride()),
            "storage_offset": value.storage_offset(),
            "storage_bytes": value.untyped_storage().nbytes(),
            "values": encoded(value.tolist()),
        }
    if isinstance(value, list):
        return [encoded(x) for x in value]
    if isinstance(value, float) and (not math.isfinite(value)):
        return str(value)
    return value


def storage(value):
    return torch.as_strided(
        value,
        (value.untyped_storage().nbytes() // value.element_size(),),
        (1,),
        storage_offset=0,
    )


def same(a, b):
    assert (
        a.dtype == b.dtype
        and a.shape == b.shape
        and (a.stride() == b.stride())
        and (a.storage_offset() == b.storage_offset())
    )
    torch.testing.assert_close(
        a,
        b,
        rtol=2e-06 if a.dtype == torch.float32 else 1e-13,
        atol=2e-07 if a.dtype == torch.float32 else 1e-14,
        equal_nan=True,
    )
    mask = (a == 0) & (b == 0)
    assert torch.equal(torch.signbit(a)[mask], torch.signbit(b)[mask])


@contextmanager
def no_host_math():
    original = torch._ops.OpOverload.__call__

    def checked(op, *args, **kwargs):
        assert op._schema.name != "aten::binary_cross_entropy", (
            "Host original BCE fallback"
        )
        return original(op, *args, **kwargs)

    def denied(*args, **kwargs):
        raise AssertionError("Host BCE numerical arithmetic fallback")

    with (
        patch.object(torch._ops.OpOverload, "__call__", checked),
        patch.object(torch, "log", denied),
        patch.object(torch, "log1p", denied),
        patch.object(torch.Tensor, "mean", denied),
        patch.object(torch.Tensor, "sum", denied),
        patch.object(torch.Tensor, "mul_", denied),
    ):
        yield


def run_profile(
    dtype,
    shape,
    reduction,
    weighted,
    *,
    entry="explicit_fx",
    pilot=False,
    input_case="vector2",
):
    torch._dynamo.reset()
    compiler = DynamoCompiler(
        primary_registry=tosa.ops_registry,
        aot_autograd_decomposition=decompositions,
    )

    def fn(x, y, w, out):
        return torch.ops.aten.binary_cross_entropy.out(
            x, y, w, reduction, out=out
        )

    def backend(gm, inputs):
        (OUT / f"kernel-{len(kernels):03d}.original_fx.txt").write_text(gm.code)
        return compiler._compile_fx(gm, list(inputs), return_type="buddy")

    compiled = (
        torch.compile(fn, backend=backend, fullgraph=True)
        if entry == "dynamo"
        else None
    )
    kernel_id = len(kernels)
    for variant in range(2 if entry == "dynamo" else 3):
        x = torch.tensor(
            [0.2, 0.7] if variant == 0 else [0.35, 0.8], dtype=dtype
        )
        y = torch.tensor(
            [1.0, 0.0] if variant == 0 else [0.25, 0.9], dtype=dtype
        )
        if input_case == "vector5":
            x = torch.tensor([0.1, 0.25, 0.4, 0.7, 0.9], dtype=dtype) + (
                0.025 if variant else 0
            )
            y = torch.tensor([0.0, 1.0, 0.5, 0.25, 0.75], dtype=dtype)
        elif input_case == "broadcast6":
            x = torch.tensor(
                [[[0.1, 0.25, 0.4]], [[0.6, 0.75, 0.9]]], dtype=dtype
            ) + (0.025 if variant else 0)
            y = torch.tensor([0.0, 0.5, 1.0], dtype=dtype)
        elif input_case == "empty":
            x = torch.empty((0,), dtype=dtype)
            y = x.clone()
        elif input_case == "single":
            x = torch.tensor([0.2 if not variant else 0.35], dtype=dtype)
            y = torch.tensor([1.0 if not variant else 0.75], dtype=dtype)
        weight = (
            torch.full(shape, (1.5, 0.75, -0.5)[variant], dtype=dtype)
            if weighted
            else None
        )
        if variant == 2:
            expected = torch.full(shape, -5.0, dtype=dtype)
            actual = expected.clone()
        else:
            expected_base = torch.full(
                (8,), -7.0 if variant == 0 else -3.0, dtype=dtype
            )
            actual_base = expected_base.clone()
            offset = 2 if variant == 1 and entry == "explicit_fx" else 0
            expected = torch.as_strided(
                expected_base, shape, torch.empty(shape).stride(), offset
            )
            actual = torch.as_strided(
                actual_base, shape, torch.empty(shape).stride(), offset
            )
        reference = torch.ops.aten.binary_cross_entropy.out(
            x.clone(), y.clone(), weight, reduction, out=expected
        )
        if compiled is None:
            fx = torch.fx.Graph()
            px = fx.placeholder("x")
            py = fx.placeholder("y")
            pw = fx.placeholder("weight") if weighted else None
            po = fx.placeholder("out")
            call = fx.call_function(
                torch.ops.aten.binary_cross_entropy.out,
                (px, py, pw, reduction),
                {"out": po},
            )
            fx.output((call,))
            gm = torch.fx.GraphModule({}, fx)
            (OUT / f"kernel-{kernel_id:03d}.original_fx.txt").write_text(
                gm.code
            )
            native = TorchCompileBackend(compiler)(
                gm, [x, y] + ([weight] if weighted else []) + [actual]
            )

            def compiled(a, b, w, d, native=native):
                return native(*[a, b] + ([w] if weighted else []) + [d])[0]

        if variant:
            with no_host_math():
                result = compiled(x, y, weight, actual)
        else:
            result = compiled(x, y, weight, actual)
        assert result is actual and reference is expected, (
            "Original caller object identity lost"
        )
        same(actual, expected)
        same(storage(actual), storage(expected))
        assert len(compiler.imported_graphs) == 1
        records.append(
            {
                "kernel": kernel_id,
                "entry": entry,
                "dtype": str(dtype),
                "original_out_shape": shape,
                "reduction": reduction,
                "weighted": weighted,
                "variant": variant,
                "input": encoded(x),
                "target": encoded(y),
                "oracle": encoded(expected),
                "native": encoded(actual),
                "storage_oracle": encoded(storage(expected)),
                "storage_native": encoded(storage(actual)),
                "alias_is_caller": True,
            }
        )
    graph = compiler.imported_graphs[0]
    (OUT / f"kernel-{kernel_id:03d}.llvm.mlir").write_text(
        str(graph._imported_module)
    )
    kernels.append(
        {
            "id": kernel_id,
            "entry": entry,
            "dtype": str(dtype),
            "shape": shape,
            "reduction": reduction,
            "weighted": weighted,
            "schema": getattr(graph, "original_bce_out_schema", None),
            "native_graphs": len(compiler.imported_graphs),
        }
    )
    if (
        input_case == "vector2"
        and shape == (2,)
        and (reduction == 0)
        and (not weighted)
    ):
        for values in (
            [0.0, 1.0],
            [
                float(torch.finfo(dtype).tiny) / 2,
                1.0 - float(torch.finfo(dtype).eps),
            ],
        ):
            x, y = (
                torch.tensor(values, dtype=dtype),
                torch.tensor([0.0, 1.0], dtype=dtype),
            )
            eb = torch.full((8,), -11.0, dtype=dtype)
            ab = eb.clone()
            expected = torch.as_strided(eb, shape, (1,), 1)
            actual = torch.as_strided(ab, shape, (1,), 1)
            torch.ops.aten.binary_cross_entropy.out(
                x, y, None, reduction, out=expected
            )
            with no_host_math():
                returned = compiled(x, y, None, actual)
            same(actual, expected)
            same(ab, eb)
            assert returned is actual
            records.append(
                {
                    "kernel": kernel_id,
                    "entry": entry,
                    "boundary": True,
                    "input": encoded(x),
                    "oracle": encoded(expected),
                    "native": encoded(actual),
                    "storage_oracle": encoded(eb),
                    "storage_native": encoded(ab),
                }
            )
    if shape == (3,) and reduction == 1 and (not weighted):
        for bx, by in (
            ([1.2, 0.7], [1.0, 0.0]),
            ([0.2, 1.2], [1.0, 0.0]),
            ([0.2, 0.7], [1.0, -1.0]),
            ([1.2, 0.7], [-1.0, 0.0]),
            ([0.2, 1.2], [-1.0, 0.0]),
            ([0.2, float("nan")], [1.0, 0.0]),
        ):
            x, y = (
                torch.tensor(bx, dtype=dtype),
                torch.tensor(by, dtype=dtype),
            )
            eb = torch.full((8,), -11.0, dtype=dtype)
            ab = eb.clone()
            expected = torch.as_strided(eb, shape, (1,), 1)
            actual = torch.as_strided(ab, shape, (1,), 1)
            try:
                torch.ops.aten.binary_cross_entropy.out(
                    x, y, None, reduction, out=expected
                )
            except RuntimeError as error:
                message = str(error)
            else:
                raise AssertionError("Original invalid BCE accepted")
            try:
                with no_host_math():
                    compiled(x, y, None, actual)
            except RuntimeError as error:
                assert str(error) == message
            else:
                raise AssertionError("Native invalid BCE accepted")
            same(actual, expected)
            same(ab, eb)
            errors.append(
                {
                    "kernel": kernel_id,
                    "input": encoded(x),
                    "target": encoded(y),
                    "error": message,
                    "oracle": encoded(expected),
                    "native": encoded(actual),
                    "storage_oracle": encoded(eb),
                    "storage_native": encoded(ab),
                    "prefix_write": "matched",
                }
            )
        x, y = (
            torch.tensor([0.2, 0.7], dtype=dtype),
            torch.tensor([1.0, 0.0], dtype=dtype),
        )
        eb = torch.full((8,), -11.0, dtype=dtype)
        ab = eb.clone()
        expected = torch.as_strided(eb, shape, (1,), 1)
        actual = torch.as_strided(ab, shape, (1,), 1)
        torch.ops.aten.binary_cross_entropy.out(
            x, y, None, reduction, out=expected
        )
        with no_host_math():
            returned = compiled(x, y, None, actual)
        same(actual, expected)
        same(ab, eb)
        assert returned is actual
        records.append(
            {
                "kernel": kernel_id,
                "entry": entry,
                "recovery_after_errors": True,
                "oracle": encoded(expected),
                "native": encoded(actual),
                "storage_oracle": encoded(eb),
                "storage_native": encoded(ab),
            }
        )


try:
    pilot = "--pilot" in sys.argv
    profiles = [
        (dtype, shape, reduction, weight)
        for dtype in (torch.float32, torch.float64)
        for shape, reduction, weight in [
            ((), 1, False),
            ((3,), 1, False),
            ((1, 2), 0, True),
            ((0,), 2, False),
            ((2,), 0, False),
            ((2, 1), 2, True),
        ]
    ]
    for profile in profiles:
        run_profile(*profile, pilot=pilot)
    if not pilot:
        for dtype in (torch.float32, torch.float64):
            run_profile(dtype, (), 1, False, entry="dynamo")
        for dtype in (torch.float32, torch.float64):
            for input_case, shape, reduction, weighted in [
                ("vector5", (3,), 1, True),
                ("broadcast6", (2, 1, 3), 0, True),
                ("empty", (), 1, False),
                ("empty", (0,), 1, False),
                ("single", (3,), 1, True),
            ]:
                run_profile(
                    dtype, shape, reduction, weighted, input_case=input_case
                )
    status = {
        "status": "pass",
        "torch": torch.__version__,
        "torch_git": torch.version.git_version,
        "kernels": len(kernels),
        "native_success_calls": len(records),
        "native_error_calls": len(errors),
    }
except BaseException as error:
    status = {
        "status": "fail",
        "error": str(error),
        "type": type(error).__name__,
        "traceback": traceback.format_exc(),
        "kernels": len(kernels),
        "native_calls": len(records),
    }
for name, data in [
    ("status", status),
    ("records", records),
    ("kernels", kernels),
    ("errors", errors),
]:
    (OUT / (name + ".json")).write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
print(json.dumps(status, indent=2), flush=True)
if status["status"] == "pass":
    print(
        "BCE_OUT_CALLER_CONTRACT_PASS",
        status["kernels"],
        status["native_success_calls"],
        status["native_error_calls"],
    )
raise SystemExit(status["status"] != "pass")
