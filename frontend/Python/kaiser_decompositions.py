# ===- kaiser_decompositions.py -----------------------------------------------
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
# ===---------------------------------------------------------------------------
#
# Kaiser window factories using ATen's CPU opmath formula and Cephes I0.
#
# Cephes Math Library coefficients used by ATen follow this notice:
# Copyright (c) 2018, Steven Moshier
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
# * Redistributions of source code must retain the above copyright
#   notice, this list of conditions and the following disclaimer.
# * Redistributions in binary form must reproduce the above copyright
#   notice, this list of conditions and the following disclaimer in the
#   documentation and/or other materials provided with the distribution.
# * Neither the name of the copyright holder nor the names of its contributors
#   may be used to endorse or promote products derived from this software
#   without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL Steven Moshier BE LIABLE FOR ANY DIRECT,
# INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
# (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
# LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
# ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
# SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# ===---------------------------------------------------------------------------

from __future__ import annotations

import torch

_I0E_A = (
    -4.41534164647933937950e-18,
    3.33079451882223809783e-17,
    -2.43127984654795469359e-16,
    1.71539128555513303061e-15,
    -1.16853328779934516808e-14,
    7.67618549860493561688e-14,
    -4.85644678311192946090e-13,
    2.95505266312963983461e-12,
    -1.72682629144155570723e-11,
    9.67580903537323691224e-11,
    -5.18979560163526290666e-10,
    2.65982372468238665035e-9,
    -1.30002500998624804212e-8,
    6.04699502254191894932e-8,
    -2.67079385394061173391e-7,
    1.11738753912010371815e-6,
    -4.41673835845875056359e-6,
    1.64484480707288970893e-5,
    -5.75419501008210370398e-5,
    1.88502885095841655729e-4,
    -5.76375574538582365885e-4,
    1.63947561694133579842e-3,
    -4.32430999505057594430e-3,
    1.05464603945949983183e-2,
    -2.37374148058994688156e-2,
    4.93052842396707084878e-2,
    -9.49010970480476444210e-2,
    1.71620901522208775349e-1,
    -3.04682672343198398683e-1,
    6.76795274409476084995e-1,
)
_I0E_B = (
    -7.23318048787475395456e-18,
    -4.83050448594418207126e-18,
    4.46562142029675999901e-17,
    3.46122286769746109310e-17,
    -2.82762398051658348494e-16,
    -3.42548561967721913462e-16,
    1.77256013305652638360e-15,
    3.81168066935262242075e-15,
    -9.55484669882830764870e-15,
    -4.15056934728722208663e-14,
    1.54008621752140982691e-14,
    3.85277838274214270114e-13,
    7.18012445138366623367e-13,
    -1.79417853150680611778e-12,
    -1.32158118404477131188e-11,
    -3.14991652796324136454e-11,
    1.18891471078464383424e-11,
    4.94060238822496958910e-10,
    3.39623202570838634515e-9,
    2.26666899049817806459e-8,
    2.04891858946906374183e-7,
    2.89137052083475648297e-6,
    6.88975834691682398426e-5,
    3.36911647825569408990e-3,
    8.04490411014108831608e-1,
)


def _chebyshev(value, coefficients):
    current = torch.full_like(value, coefficients[0])
    previous = torch.zeros_like(value)
    previous_previous = previous
    for coefficient in coefficients[1:]:
        previous_previous, previous = previous, current
        current = value * previous - previous_previous + coefficient
    return (current - previous_previous) * 0.5


def _modified_bessel_i0(value):
    """ATen/Cephes two-interval I0, evaluated in float32 or float64 opmath."""
    if value.dtype not in (torch.float32, torch.float64):
        raise TypeError("I0 requires a float32 or float64 opmath tensor")
    magnitude = value.abs()
    boundary = torch.full_like(magnitude, 8.0)
    # Keep the unselected branch finite at zero and bounded in [0, 8].
    small = torch.minimum(magnitude, boundary)
    large = torch.maximum(magnitude, boundary)
    small_result = small.exp() * _chebyshev(small * 0.5 - 2.0, _I0E_A)
    large_result = (
        large.exp() * _chebyshev(32.0 / large - 2.0, _I0E_B) / large.sqrt()
    )
    return torch.where(magnitude <= 8.0, small_result, large_result)


def _kaiser_window(
    window_length,
    periodic=True,
    beta=12.0,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
):
    dtype = torch.get_default_dtype() if dtype is None else dtype
    if layout == torch.sparse_coo:
        raise RuntimeError("kaiser_window is not implemented for sparse types")
    if not (dtype.is_floating_point or dtype.is_complex):
        raise RuntimeError("kaiser_window expects floating point dtypes")
    if window_length < 0:
        raise RuntimeError("kaiser_window requires non-negative window_length")
    options = {
        "dtype": dtype,
        "layout": layout,
        "device": device,
        "pin_memory": pin_memory,
    }
    if window_length == 0:
        return torch.empty((0,), **options)
    if window_length == 1:
        return torch.ones((1,), **options)

    count = window_length + 1 if periodic else window_length
    # Native arange writes the requested dtype first, then casts to opmath.
    indices = torch.arange(count, **options)
    compute_dtype = (
        torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    )
    indices = indices.to(compute_dtype)
    alpha = torch.scalar_tensor(
        (count - 1) / 2.0, dtype=compute_dtype, device=indices.device
    )
    beta_value = torch.full_like(indices, beta)
    coordinate = (indices - alpha) / alpha
    argument = beta_value * (1.0 - coordinate.square()).abs().sqrt()
    window = _modified_bessel_i0(argument) / _modified_bessel_i0(beta_value)
    window = window.to(dtype)
    return window.narrow(0, 0, window_length) if periodic else window


def kaiser_decompositions(overrides=None):
    """Functional Kaiser schemas; AOT functionalization supplies out variants."""
    packet = getattr(torch.ops.aten, "kaiser_window", None)
    decompositions = {}
    for overload in ("default", "periodic", "beta"):
        target = getattr(packet, overload, None) if packet is not None else None
        if target is not None:
            decompositions[target] = _kaiser_window
    if overrides is not None:
        decompositions.update(overrides)
    return decompositions
