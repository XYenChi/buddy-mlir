"""Exact-schema CPU examples for distance operators; no operator substitutions."""

from __future__ import annotations

from functools import partial
from typing import Any

import torch

SCHEMAS = {
    "_cdist_backward.default": "aten::_cdist_backward(Tensor grad_output, Tensor x1, Tensor x2, float p, Tensor cdist) -> Tensor",
    "_cdist_backward.out": "aten::_cdist_backward.out(Tensor grad_output, Tensor x1, Tensor x2, float p, Tensor cdist, *, Tensor(a!) out) -> Tensor(a!)",
    "_pdist_backward.default": "aten::_pdist_backward(Tensor grad_output, Tensor self, float p, Tensor pdist) -> Tensor",
    "_pdist_backward.out": "aten::_pdist_backward.out(Tensor grad_output, Tensor self, float p, Tensor pdist, *, Tensor(a!) out) -> Tensor(a!)",
    "_pdist_forward.default": "aten::_pdist_forward(Tensor self, float p=2) -> Tensor",
    "_pdist_forward.out": "aten::_pdist_forward.out(Tensor self, float p=2, *, Tensor(a!) out) -> Tensor(a!)",
    "cdist.default": "aten::cdist(Tensor x1, Tensor x2, float p=2, int? compute_mode=None) -> Tensor",
    "pdist.default": "aten::pdist(Tensor self, float p=2) -> Tensor",
}
BACKWARD_NAMES = frozenset(name for name in SCHEMAS if "backward" in name)


def distance_fixture(
    name: str, schema
) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
    expected = SCHEMAS.get(name)
    if expected is None or str(torch._C.parse_schema(expected)) != str(schema):
        return None
    dtype = torch.get_default_dtype()
    x = torch.tensor([[0.0, 1.0], [3.0, -1.0], [0.0, 1.0]], dtype=dtype)
    if name.startswith("_cdist_backward") or name == "cdist.default":
        x = x.unsqueeze(0)
        y = torch.tensor(
            [[[0.0, 1.0], [-1.0, 2.0]], [[2.0, 1.0], [-2.0, 1.0]]], dtype=dtype
        )
        if name == "cdist.default":
            return (x, y, 1.0, 2), {}
        cached = torch.ops.aten._cdist_forward.default(x, y, 2.0, 2)
        grad = torch.linspace(-0.75, 1.25, 12, dtype=dtype).reshape(2, 3, 2)
        args = (grad, x, y, 2.0, cached)
        output_shape = (2, 3, 2)
    elif name.startswith("_pdist_backward"):
        cached = torch.ops.aten._pdist_forward.default(x, 2.0)
        args = (torch.tensor([0.5, -1.0, 0.25], dtype=dtype), x, 2.0, cached)
        output_shape = (3, 2)
    else:
        args = (x, 1.0)
        output_shape = (3,)
    kwargs = (
        {"out": torch.full(output_shape, float("nan"), dtype=dtype)}
        if name.endswith(".out")
        else {}
    )
    return args, kwargs


def _backward_factory(name: str):
    base, overload = name.rsplit(".", 1)
    schema = getattr(getattr(torch.ops.aten, base), overload)._schema
    result = distance_fixture(name, schema)
    if result is None:
        raise RuntimeError(f"unverified distance schema: {name}: {schema}")
    return result


def distance_backward_templates():
    return {name: partial(_backward_factory, name) for name in BACKWARD_NAMES}
