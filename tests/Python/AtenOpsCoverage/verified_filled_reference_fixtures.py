"""Exact verified fallback for legacy deterministic factory/out skips.

Successful caller fixtures always win. Unrelated exceptions and schema changes
keep their original outcome. The original requested overload still executes.
"""

from __future__ import annotations

import torch

VERIFIED_FILLED_OVERLOADS = {
    "full_like.out": (
        "aten::full_like.out(Tensor self, Scalar fill_value, *, MemoryFormat? memory_format=None, Tensor(a!) out) -> Tensor(a!)",
        "dynamo_fake_tensor_out_overload_bug",
    ),
    "heaviside_.default": (
        "aten::heaviside_(Tensor(a!) self, Tensor values) -> Tensor(a!)",
        "dynamo_inplace_shape_mismatch",
    ),
    "le.Scalar_out": (
        "aten::le.Scalar_out(Tensor self, Scalar other, *, Tensor(a!) out) -> Tensor(a!)",
        "meta_missing",
    ),
    "new_full.out": (
        "aten::new_full.out(Tensor self, SymInt[] size, Scalar fill_value, *, Tensor(a!) out) -> Tensor(a!)",
        "dynamo_out_overload_bug",
    ),
    "new_ones.out": (
        "aten::new_ones.out(Tensor self, SymInt[] size, *, Tensor(a!) out) -> Tensor(a!)",
        "dynamo_out_overload_bug",
    ),
    "ones_like.out": (
        "aten::ones_like.out(Tensor self, *, MemoryFormat? memory_format=None, Tensor(a!) out) -> Tensor(a!)",
        "dynamo_fake_tensor_out_variant_nyi",
    ),
    "upsample_bilinear2d.vec_out": (
        "aten::upsample_bilinear2d.vec_out(Tensor input, SymInt[]? output_size, bool align_corners, float[]? scale_factors, *, Tensor(a!) out) -> Tensor(a!)",
        "out_variant",
    ),
    "zeros_like.out": (
        "aten::zeros_like.out(Tensor self, *, MemoryFormat? memory_format=None, Tensor(a!) out) -> Tensor(a!)",
        "dynamo_fake_tensor_out_arg_mismatch",
    ),
}


def verified_filled_fixture(name, schema, template_error, allocate_out):
    spec = VERIFIED_FILLED_OVERLOADS.get(name)
    if spec is None:
        return None
    expected_schema, expected_reason = spec
    if str(schema) != expected_schema:
        return None
    if (
        type(template_error) is not RuntimeError
        or str(template_error) != expected_reason
    ):
        return None
    if name == "heaviside_.default":
        dtype = torch.get_default_dtype()
        return [
            torch.tensor([[-2.0, -0.25, 0.0], [0.0, 0.5, 2.0]], dtype=dtype),
            torch.tensor(0.25, dtype=dtype),
        ], {}
    # Shapes and dtypes come from the real functional sibling. This callback
    # also preserves caller templates and reports reference failures honestly.
    return allocate_out()
