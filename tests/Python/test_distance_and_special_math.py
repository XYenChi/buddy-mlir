# ===----------------------------------------------------------------------=== #
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# ===----------------------------------------------------------------------=== #
#
# Distance forward/backward and special math lowerings.
#
# RUN: %PYTHON %s

import torch
from Inputs.aten_test_utils import (
    check_native,
)


def test_distance_special():
    # cdist & pdist forward + backward
    xa = torch.tensor([[0.0, 1.0], [2.0, -1.0], [1.5, 0.5]])
    xb = torch.tensor([[1.0, 1.0], [-1.0, 2.0]])
    for p in (0.0, 1.0, 1.5, 2.0, 3.0, float("inf")):
        check_native(lambda a, b, p=p: torch.cdist(a, b, p=p), xa, xb)
        check_native(lambda a, p=p: torch.nn.functional.pdist(a, p=p), xa)
    check_native(
        lambda a, b: torch.cdist(
            a, b, p=2.0, compute_mode="use_mm_for_euclid_dist"
        ),
        torch.randn(2, 1, 4, 3),
        torch.randn(1, 3, 5, 3),
        atol=1e-3,
        rtol=1e-3,
    )
    cd = torch.cdist(xa, xb, p=2.0)
    check_native(
        lambda g, a, b, d: torch.ops.aten._cdist_backward(g, a, b, 2.0, d),
        torch.ones_like(cd),
        xa,
        xb,
        cd,
    )
    pd = torch.nn.functional.pdist(xa, p=2.0)
    check_native(
        lambda g, a, d: torch.ops.aten._pdist_backward(g, a, 2.0, d),
        torch.ones_like(pd),
        xa,
        pd,
    )

    # Orthogonal polynomials
    px = torch.tensor([-0.75, 0.0, 0.4, 0.9], dtype=torch.float32)
    pn = torch.tensor([0, 1, 3, 5], dtype=torch.int32)
    for fn in (
        torch.special.chebyshev_polynomial_t,
        torch.special.chebyshev_polynomial_u,
        torch.special.chebyshev_polynomial_v,
        torch.special.chebyshev_polynomial_w,
        torch.special.shifted_chebyshev_polynomial_t,
        torch.special.shifted_chebyshev_polynomial_u,
        torch.special.shifted_chebyshev_polynomial_v,
        torch.special.shifted_chebyshev_polynomial_w,
        torch.special.hermite_polynomial_h,
        torch.special.hermite_polynomial_he,
        torch.special.laguerre_polynomial_l,
        torch.special.legendre_polynomial_p,
    ):
        check_native(lambda x, n, f=fn: f(x, n), px, pn)
        check_native(lambda x, f=fn: f(x, 4), px)
        check_native(lambda n, f=fn: f(0.35, n), pn)

    # Bessel, Airy, Zeta, erfinv, ndtri
    bx_pos = torch.tensor([0.2, 1.0, 3.5, 9.5], dtype=torch.float32)
    bx_any = torch.tensor([-4.0, -0.5, 0.0, 1.25, 8.5], dtype=torch.float32)
    check_native(torch.special.bessel_j0, bx_any)
    check_native(torch.special.bessel_j1, bx_any)
    check_native(torch.special.bessel_y0, bx_pos)
    check_native(torch.special.bessel_y1, bx_pos)
    check_native(
        torch.special.airy_ai, torch.tensor([-3.0, -0.5, 0.0, 1.5, 4.0])
    )

    zs = torch.tensor([2.0, 3.5, 5.0], dtype=torch.float64)
    zq = torch.tensor([1.0, 2.25, 0.5], dtype=torch.float64)
    check_native(torch.special.zeta, zs, zq, atol=1e-6, rtol=1e-6)
    check_native(lambda q: torch.special.zeta(2.5, q), zq, atol=1e-6, rtol=1e-6)
    check_native(lambda s: torch.special.zeta(s, 1.5), zs, atol=1e-6, rtol=1e-6)

    check_native(
        torch.erfinv,
        torch.tensor([-1.0, -0.999, -0.5, 0.0, 0.75, 0.9999, 1.0]),
        atol=1e-5,
        rtol=1e-5,
    )
    check_native(
        torch.special.ndtri,
        torch.tensor(
            [0.0, 1e-10, 0.01, 0.25, 0.5, 0.9, 1.0 - 1e-10, 1.0],
            dtype=torch.float64,
        ),
        atol=1e-6,
        rtol=1e-6,
    )
    print("distance_special: OK")


if __name__ == "__main__":
    test_distance_special()
    print("PASS: test_distance_and_special_math")
