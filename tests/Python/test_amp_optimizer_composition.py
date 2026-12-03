# RUN: %PYTHON %s
"""Real AMP mutation followed by one original functional CPU optimizer."""

import runpy
import traceback
from pathlib import Path

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from buddy.compiler.ops import tosa

ROOT = Path(__file__).parent
namespace = runpy.run_path(str(ROOT / "test_functional_fused_optimizer.py"))
rows = []
kernels = calls = 0
for dtype in [torch.float16, torch.bfloat16, torch.float32, torch.float64]:
    for name in namespace["NAMES"]:
        target = getattr(
            getattr(torch.ops.aten, name.split(".")[0]), name.split(".")[1]
        )

        def make(target):
            def invoke(*args, found, inv_scale, **kwargs):
                torch.ops.aten._amp_foreach_non_finite_check_and_unscale_.default(
                    args[1], found, inv_scale
                )
                return target(*args, found_inf=found, **kwargs)

            return invoke

        call = make(target)
        torch._dynamo.reset()
        compiler = DynamoCompiler(primary_registry=tosa.ops_registry)
        compiled = torch.compile(
            call, backend=TorchCompileBackend(compiler), fullgraph=True
        )
        row = {"name": name, "dtype": str(dtype), "profiles": []}
        try:
            for case in ["finite", "nonfinite", "existing_flag"]:

                def inputs(name=name, dtype=dtype, case=case):
                    args, kwargs = namespace["factory"](name, dtype)
                    if case == "nonfinite":
                        args[1][0][1] = float("nan")
                        args[1][1][0, 1] = float("inf")
                    found = torch.tensor(
                        7.0 if case == "existing_flag" else 0.0
                    )
                    scale = torch.tensor(0.37)
                    return args, kwargs, found, scale

                actual_args, actual_kwargs, actual_flag, actual_scale = inputs()
                (
                    reference_args,
                    reference_kwargs,
                    reference_flag,
                    reference_scale,
                ) = inputs()
                expected = call(
                    *reference_args,
                    found=reference_flag,
                    inv_scale=reference_scale,
                    **reference_kwargs,
                )
                actual = compiled(
                    *actual_args,
                    found=actual_flag,
                    inv_scale=actual_scale,
                    **actual_kwargs,
                )
                namespace["equal"](actual, expected)
                namespace["equal"](
                    (actual_args, actual_kwargs, actual_flag, actual_scale),
                    (
                        reference_args,
                        reference_kwargs,
                        reference_flag,
                        reference_scale,
                    ),
                )
                for value, reference in zip(actual_args[1], reference_args[1]):
                    torch.testing.assert_close(
                        value, reference, rtol=0, atol=0, equal_nan=True
                    )
                assert len(compiler._imported_graphs) == 1
                assert actual_flag.item() == (
                    1.0
                    if case == "nonfinite"
                    else 7.0
                    if case == "existing_flag"
                    else 0.0
                )
                if case == "nonfinite":
                    for value, param in zip(actual[0], actual_args[0]):
                        torch.testing.assert_close(value, param, rtol=0, atol=0)
                else:
                    assert any(
                        not torch.equal(value, param)
                        for value, param in zip(actual[0], actual_args[0])
                    )
                row["profiles"].append(
                    {
                        "case": case,
                        "status": "pass",
                        "found_inf": actual_flag.item(),
                        "jit_graphs": 1,
                    }
                )
                calls += 1
            row["status"] = "pass"
            kernels += 1
        except Exception:
            row.update(status="fail", error=traceback.format_exc())
        rows.append(row)
        print(
            "AMP_OPTIMIZER_JOINT_CASE", name, dtype, row["status"], flush=True
        )
        if row["status"] == "fail":
            print(row["error"], flush=True)
            raise SystemExit(1)
assert kernels == 16 and calls == 48
print(f"AMP_OPTIMIZER_JOINT_PASS kernels={kernels} calls={calls}", flush=True)
