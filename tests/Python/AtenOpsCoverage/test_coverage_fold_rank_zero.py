# RUN: %PYTHON %s
"""Check the real JIT for Fold accumulation and rank-zero tensor results."""

import torch
from aten_coverage_runner import _reset_dynamo_and_compiler, _run_numeric_check
from coverage_reporting import apply_comparison_policy


def check(target, args, kwargs=None):
    kwargs = {} if kwargs is None else kwargs
    schema = target._schema
    operator = schema.name.removeprefix("aten::")
    name = f"{operator}.{schema.overload_name or 'default'}"
    result = _run_numeric_check(
        name,
        target,
        target._schema,
        args,
        kwargs,
        target,
        args,
        kwargs,
        _reset_dynamo_and_compiler(),
        metadata_only=False,
    )
    assert result.status == "pass", (name, result.reason)
    assert result.evidence_kind == "jit_reference_value_comparison", result
    print(f"STRICT_JIT_PASS {name}", flush=True)


def check_fold():
    # Each output pixel may receive multiple contributions from [2, 2] blocks.
    columns = torch.arange(36, dtype=torch.float32).reshape(1, 4, 9)
    args = (columns, [4, 4], [2, 2], [1, 1], [0, 0], [1, 1])
    check(torch.ops.aten.col2im.default, args)
    check(
        torch.ops.aten.col2im.out,
        args,
        {"out": torch.zeros(1, 1, 4, 4, dtype=torch.float32)},
    )

    # Unbatched, padded, dilated, and asymmetric stride. Some kernel
    # contributions fall outside the image and must not be loaded or stored.
    columns = torch.arange(126, dtype=torch.float32).reshape(6, 21) / 17
    check(
        torch.ops.aten.col2im.default,
        (columns, [6, 7], [2, 3], [2, 2], [1, 2], [2, 1]),
    )


def check_advanced_indexing():
    tensor = torch.zeros(2, 3, 4)
    index = torch.tensor([0, -1])
    for indices, values in (
        ([None, index, index], torch.arange(4.0).reshape(2, 2)),
        ([index, None, index], torch.arange(6.0).reshape(2, 3)),
    ):
        check(torch.ops.aten.index_put.default, (tensor, indices, values, True))


def check_rank_zero():
    singleton = torch.tensor([2.5])
    check(torch.ops.aten.squeeze.default, (singleton,))
    check(torch.ops.aten.squeeze.dim, (singleton, -1))
    check(torch.ops.aten.squeeze.dims, (singleton.reshape(1, 1), [0, 1]))
    check(torch.ops.aten.squeeze.default, (singleton.reshape(()),))


def check_empty_broadcast():
    empty = torch.empty(2, 0)
    bias = torch.ones(2, 1)
    add = torch.ops.aten.add.Tensor
    check(add, (empty, bias))
    check(add, (bias, empty))
    check(add, (empty, bias.to(torch.float64)))


def check_trapezoid():
    at = torch.ops.aten
    scalar = torch.tensor(2.5)
    check(at.mul.Scalar, (scalar, 1.5))
    check(at.slice.Tensor, (scalar.reshape(1), 0, 1))
    check(at.sum.dim_IntList, (torch.empty(2, 0), [1], True))
    check(at.sum.dim_IntList, (torch.empty(2, 0), [0]))

    for values in (torch.tensor([2.5]), torch.arange(8.0).reshape(4, 2)):
        dim = 0
        coordinates = torch.arange(
            values.size(dim), dtype=values.dtype
        ).square()
        for packet in (at.trapezoid, at.trapz):
            check(packet.dx, (values,), {"dx": -0.75, "dim": dim})
            check(packet.x, (values, coordinates), {"dim": dim})


if __name__ == "__main__":
    apply_comparison_policy("strict")
    check_fold()
    check_advanced_indexing()
    check_rank_zero()
    check_empty_broadcast()
    check_trapezoid()
