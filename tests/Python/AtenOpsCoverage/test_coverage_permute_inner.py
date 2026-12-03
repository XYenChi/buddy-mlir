# RUN: %PYTHON %s
"""Cover TOSA negative permutations and their use by aten.inner."""

import torch
from coverage_reporting import apply_comparison_policy
from test_coverage_fold_rank_zero import check


def test_negative_axes():
    permute = torch.ops.aten.permute.default
    check(permute, (torch.arange(24.0).reshape(2, 3, 4), [-1, 0, -2]))
    check(permute, (torch.arange(4.0), [-1]))


def test_inner_and_out():
    inner = torch.ops.aten.inner
    for left, right in (
        (torch.tensor([2.0]), torch.tensor([-3.0])),
        (torch.arange(4.0), torch.tensor([0.5, -2.0, 3.0, 1.0])),
        (
            torch.arange(24.0).reshape(2, 3, 4),
            torch.arange(12.0).reshape(3, 4),
        ),
    ):
        check(inner.default, (left, right))
        out = torch.empty_like(inner.default(left, right))
        check(inner.out, (left, right), {"out": out})


if __name__ == "__main__":
    apply_comparison_policy("strict")
    test_negative_axes()
    test_inner_and_out()
