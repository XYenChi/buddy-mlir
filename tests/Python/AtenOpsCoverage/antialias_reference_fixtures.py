"""Legal optional-list inputs for the three antialias vec overloads."""

import torch

VERIFIED_ANTIALIAS_VEC_OVERLOADS = frozenset(
    f"_upsample_{family}2d_aa.vec"
    for family in ("bilinear", "bicubic", "lanczos")
)


def antialias_vec_fixture(name, schema):
    if name not in VERIFIED_ANTIALIAS_VEC_OVERLOADS:
        return None
    packet, overload = name.rsplit(".", 1)
    if schema.name != f"aten::{packet}" or schema.overload_name != overload:
        return None
    source = (
        torch.arange(70, dtype=torch.float32).reshape(1, 2, 5, 7) - 31
    ) / 17
    return [source, [3, 4], False, None], {}
