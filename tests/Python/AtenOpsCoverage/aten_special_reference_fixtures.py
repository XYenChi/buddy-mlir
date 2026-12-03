"""Verified CPU examples for legacy-skipped special operation schemas.

A successful caller-supplied template takes precedence. A fallback requires
the exact ATen schema and its recorded legacy RuntimeError.
"""

from __future__ import annotations

import torch

POLYNOMIALS = frozenset(
    {
        "special_chebyshev_polynomial_t",
        "special_chebyshev_polynomial_u",
        "special_chebyshev_polynomial_v",
        "special_chebyshev_polynomial_w",
        "special_hermite_polynomial_h",
        "special_hermite_polynomial_he",
        "special_laguerre_polynomial_l",
        "special_legendre_polynomial_p",
    }
)
SHIFTED_POLYNOMIALS = frozenset(
    f"special_shifted_chebyshev_polynomial_{kind}" for kind in "tuvw"
)
POLYNOMIAL_VARIANTS = {
    "n_scalar": "Tensor x, Scalar n",
    "n_scalar_out": "Tensor x, Scalar n",
    "x_scalar": "Scalar x, Tensor n",
    "x_scalar_out": "Scalar x, Tensor n",
    "out": "Tensor x, Tensor n",
}

K_FUNCTIONS = frozenset(
    {
        "special_modified_bessel_k0",
        "special_modified_bessel_k1",
        "special_scaled_modified_bessel_k0",
        "special_scaled_modified_bessel_k1",
    }
)
BESSEL_AND_AIRY = frozenset(
    {
        "special_airy_ai",
        "special_bessel_j0",
        "special_bessel_j1",
        "special_bessel_y0",
        "special_bessel_y1",
    }
)

VERIFIED_SPECIAL_OUT_OVERLOADS = frozenset(
    f"{base}.out"
    for base in POLYNOMIALS
    | K_FUNCTIONS
    | BESSEL_AND_AIRY
    | {"special_xlog1py", "special_zeta"}
)


def _legacy_reason(base):
    if base in BESSEL_AND_AIRY:
        return "special_function_not_supported"
    if base in POLYNOMIALS and base != "special_legendre_polynomial_p":
        return "special_polynomial_not_supported"
    if base == "special_xlog1py":
        return "out_variant"
    return "missing_op_implementation"


def _expected_schema(base):
    if base in POLYNOMIALS:
        inputs = "Tensor x, Tensor n"
    elif base in {"special_xlog1py", "special_zeta"}:
        inputs = "Tensor self, Tensor other"
    elif base == "special_airy_ai" or base.startswith("special_scaled_"):
        inputs = "Tensor x"
    else:
        inputs = "Tensor self"
    return f"aten::{base}.out({inputs}, *, Tensor(a!) out) -> Tensor(a!)"


def verified_special_out_fixture(name, schema, template_error):
    """Replace only this exact observed legacy skip; do not suppress errors."""
    if name not in VERIFIED_SPECIAL_OUT_OVERLOADS:
        return None
    base = name.removesuffix(".out")
    if type(template_error) is not RuntimeError or str(
        template_error
    ) != _legacy_reason(base):
        return None
    if str(schema) != _expected_schema(base):
        return None

    dtype = torch.get_default_dtype()
    if base in POLYNOMIALS:
        args = [
            torch.tensor([-0.75, -0.25, 0.25, 0.75], dtype=dtype),
            torch.tensor([0, 1, 2, 3], dtype=dtype),
        ]
    elif base in BESSEL_AND_AIRY:
        points = (
            [0.125, 0.5, 4.999, 5, 5.001, 8, 24]
            if base.startswith("special_bessel_y")
            else [
                -12,
                -5.001,
                -2.091,
                -2.09,
                -1.0,
                -0.0,
                0.125,
                2.09,
                5.001,
                12,
            ]
        )
        args = [torch.tensor(points, dtype=dtype)]
    elif base == "special_zeta":
        args = [
            torch.tensor([2.25, 3.0, 4.0, 5.0], dtype=dtype),
            torch.tensor([0.25, 0.5, 1.0, 2.0], dtype=dtype),
        ]
    elif base == "special_xlog1py":
        args = [
            torch.tensor([0.25, 0.5, 1.0, 2.0], dtype=dtype),
            torch.tensor([0.125, 0.5, 1.0, 2.0], dtype=dtype),
        ]
    else:
        args = [torch.tensor([0.25, 0.5, 1.0, 2.0], dtype=dtype)]
    # Only buffer allocation uses the functional sibling. The caller still
    # executes the original requested out overload for reference and Buddy JIT.
    reference = getattr(torch.ops.aten, base).default(*args)
    return args, {"out": torch.empty_like(reference)}


def verified_polynomial_fixture(name, schema, template_error):
    """Exercise runtime degrees and broadcast for the exact skipped overload."""
    base, _, variant = name.rpartition(".")
    if base not in POLYNOMIALS | SHIFTED_POLYNOMIALS:
        return None
    if variant not in POLYNOMIAL_VARIANTS:
        return None
    if base in SHIFTED_POLYNOMIALS or (
        base == "special_laguerre_polynomial_l"
        and variant in {"n_scalar", "n_scalar_out", "x_scalar_out"}
    ):
        reason = "missing_op_implementation"
    else:
        reason = _legacy_reason(base)
    if (
        type(template_error) is not RuntimeError
        or str(template_error) != reason
    ):
        return None
    out = variant.endswith("out")
    inputs = POLYNOMIAL_VARIANTS[variant]
    signature = (
        f"aten::{name}({inputs}, *, Tensor(a!) out) -> Tensor(a!)"
        if out
        else f"aten::{name}({inputs}) -> Tensor"
    )
    if str(schema) != signature:
        return None

    points = torch.tensor(
        [-1.25, -1.0, -0.35, -0.0, 0.275, 1.0, 1.125], dtype=torch.float64
    )
    degrees = torch.tensor(
        [-3.5, 0.0, 0.99, 1.0, 2.0, 7.9, 19.75], dtype=torch.float64
    )
    if variant.startswith("n_scalar"):
        args = [points, 19.75]
    elif variant.startswith("x_scalar"):
        args = [-0.125, degrees]
    else:
        args = [points[:, None], degrees]
    if not out:
        return args, {}
    packet = getattr(torch.ops.aten, base)
    reference = getattr(
        packet, variant.removesuffix("_out") if variant != "out" else "default"
    )(*args)
    return args, {"out": torch.full_like(reference, 73)}


def verified_special_scalar_binary_fixture(name, schema, template_error):
    base, _, variant = name.partition(".")
    reasons = {
        "special_xlog1py": "missing_prims_scalar_tensor",
        "special_zeta": "missing_op_implementation",
    }
    if (
        base not in reasons
        or variant
        not in {
            "self_scalar",
            "other_scalar",
            "self_scalar_out",
            "other_scalar_out",
        }
        or type(template_error) is not RuntimeError
        or str(template_error) != reasons[base]
    ):
        return None
    self_scalar = variant.startswith("self")
    inputs = (
        "Scalar self, Tensor other"
        if self_scalar
        else "Tensor self, Scalar other"
    )
    writes = variant.endswith("_out")
    suffix = ", *, Tensor(a!) out) -> Tensor(a!)" if writes else ") -> Tensor"
    if str(schema) != f"aten::{name}({inputs}{suffix}":
        return None
    if base == "special_xlog1py":
        values = torch.tensor([-2.0, -1.0, -0.125, 0.0, 0.5, 2.0, float("nan")])
        args = [-2.25, values] if self_scalar else [values, 0.625]
    elif self_scalar:
        values = torch.tensor([-2.5, -1, -0.25, 0.125, 1, 6, 32])
        args = [4.0, values]
    else:
        values = torch.tensor([0.5, 1, 1.75, 2, 3, 4, 12])
        args = [values, -0.25]
    return args, ({"out": torch.full_like(values, -73)} if writes else {})
