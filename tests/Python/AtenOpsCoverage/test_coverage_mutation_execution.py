# RUN: %PYTHON %s

"""Exercise the strict audit with real AOT mutation writeback and Buddy JIT."""

import torch
from aten_coverage_runner import _reset_dynamo_and_compiler, _run_numeric_check
from coverage_reporting import apply_comparison_policy


def main():
    apply_comparison_policy("strict")
    tensor = torch.tensor([-2.0, 3.0, -1.0])
    cases = (
        ("abs_.default", torch.ops.aten.abs_.default, (tensor,), {}),
        (
            "_foreach_abs_.default",
            torch.ops.aten._foreach_abs_.default,
            ([tensor, tensor + 1],),
            {},
        ),
        (
            "add.Scalar_out",
            torch.ops.aten.add.Scalar_out,
            (tensor, 3),
            {"out": torch.zeros_like(tensor)},
        ),
        (
            "cummax.out",
            torch.ops.aten.cummax.out,
            (tensor, 0),
            {
                "values": torch.zeros_like(tensor),
                "indices": torch.zeros_like(tensor, dtype=torch.int64),
            },
        ),
    )
    for name, op, args, kwargs in cases:
        result = _run_numeric_check(
            name,
            op,
            op._schema,
            args,
            kwargs,
            op,
            args,
            kwargs,
            _reset_dynamo_and_compiler(),
            metadata_only=False,
        )
        assert result.status == "pass", (name, result.reason)
        assert result.evidence_kind == "jit_reference_value_comparison", result
    torch.testing.assert_close(tensor, torch.tensor([-2.0, 3.0, -1.0]))


if __name__ == "__main__":
    main()
