# ===- torch_decompositions.py ------------------------------------------------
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
# Default ATen decomposition registry for the Buddy frontend.
#
# ===---------------------------------------------------------------------------

from __future__ import annotations

import contextlib
import math

import torch
from torch._decomp import get_decompositions

from .amp_decompositions import amp_decompositions
from .fake_quant_decompositions import FAKE_QUANT_DECOMPOSITIONS
from .foreach_decompositions import foreach_decompositions
from .foreach_reductions import foreach_powsum, linalg_powsum
from .grouped_mm import grouped_mm
from .histogram_decompositions import HISTOGRAM_DECOMPOSITIONS
from .kaiser_decompositions import kaiser_decompositions
from .legacy_decompositions import LEGACY_DECOMPOSITIONS
from .linalg_decompositions import register_linalg_decompositions
from .optimizer_decompositions import optimizer_decompositions
from .range_decompositions import LOGSPACE_DECOMPOSITIONS
from .spatial_decompositions import (
    _NATIVE_OVERRIDDEN_INDUCTOR_TARGETS,
    _wrap_stock_grid_sampler_2d,
    spatial_decompositions,
)


def _register_overload(decompositions, name, overload, function):
    packet = getattr(torch.ops.aten, name, None)
    target = getattr(packet, overload, None) if packet is not None else None
    if target is not None:
        decompositions[target] = function


def _lookup_overload(name: str, overload: str):
    packet = getattr(torch.ops.aten, name, None)
    return getattr(packet, overload, None) if packet is not None else None


def _window_arguments(name, window_length, dtype, layout, device, pin_memory):
    dtype = torch.get_default_dtype() if dtype is None else dtype
    if layout == torch.sparse_coo:
        raise RuntimeError(f"{name} is not implemented for sparse types")
    if not (dtype.is_floating_point or dtype.is_complex):
        raise RuntimeError(f"{name} expects floating point dtypes")
    if window_length < 0:
        raise RuntimeError(f"{name} requires non-negative window_length")
    options = {
        "dtype": dtype,
        "layout": layout,
        "device": device,
        "pin_memory": pin_memory,
    }
    if window_length == 0:
        return options, torch.empty((0,), **options)
    if window_length == 1:
        return options, torch.ones((1,), **options)
    return options, None


def _window_scalar(value, options):
    # Native CPU window factories use in-place Scalar kernels. For Half and
    # BFloat16 those kernels convert the scalar to the tensor dtype before
    # arithmetic rather than promoting to float32 opmath.
    if options["dtype"] in (torch.float16, torch.bfloat16):
        return torch.scalar_tensor(
            value, dtype=options["dtype"], device=options["device"]
        )
    return value


def _bartlett_window(
    window_length,
    periodic=True,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
):
    options, special = _window_arguments(
        "bartlett_window", window_length, dtype, layout, device, pin_memory
    )
    if special is not None:
        return special
    count = window_length + 1 if periodic else window_length
    indices = torch.arange(count, **options)
    scaled = indices * _window_scalar(2.0 / (count - 1), options)
    first_half = ((count - 1) >> 1) + 1
    window = torch.where(
        indices < first_half,
        scaled,
        scaled * _window_scalar(-1, options) + _window_scalar(2, options),
    )
    return window.narrow(0, 0, window_length) if periodic else window


def _blackman_window(
    window_length,
    periodic=True,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
):
    options, special = _window_arguments(
        "blackman_window", window_length, dtype, layout, device, pin_memory
    )
    if special is not None:
        return special
    count = window_length + 1 if periodic else window_length
    phase = torch.arange(count, **options) * _window_scalar(
        math.pi / (count - 1), options
    )
    window = (
        (phase * _window_scalar(4, options)).cos()
        * _window_scalar(0.08, options)
        - (phase * _window_scalar(2, options)).cos()
        * _window_scalar(0.5, options)
        + _window_scalar(0.42, options)
    )
    return window.narrow(0, 0, window_length) if periodic else window


def _hamming_window(
    window_length,
    periodic=True,
    alpha=0.54,
    beta=0.46,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
):
    options, special = _window_arguments(
        "hamming_window", window_length, dtype, layout, device, pin_memory
    )
    if special is not None:
        return special
    count = window_length + 1 if periodic else window_length
    phase = torch.arange(count, **options) * _window_scalar(
        math.pi * 2.0 / (count - 1), options
    )
    window = phase.cos() * _window_scalar(-beta, options) + _window_scalar(
        alpha, options
    )
    return window.narrow(0, 0, window_length) if periodic else window


def _hann_window(
    window_length,
    periodic=True,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
):
    options, special = _window_arguments(
        "hann_window", window_length, dtype, layout, device, pin_memory
    )
    if special is not None:
        return special
    count = window_length + 1 if periodic else window_length
    phase = torch.arange(count, **options) * _window_scalar(
        math.pi * 2.0 / (count - 1), options
    )
    window = phase.cos() * _window_scalar(-0.5, options) + _window_scalar(
        0.5, options
    )
    return window.narrow(0, 0, window_length) if periodic else window


def window_decompositions(overrides=None):
    """Functional window factories; AOT functionalization handles out variants."""
    decompositions = {}
    for name, function, overloads in (
        ("bartlett_window", _bartlett_window, ("default", "periodic")),
        ("blackman_window", _blackman_window, ("default", "periodic")),
        ("hann_window", _hann_window, ("default", "periodic")),
        (
            "hamming_window",
            _hamming_window,
            ("default", "periodic", "periodic_alpha", "periodic_alpha_beta"),
        ),
    ):
        for overload in overloads:
            _register_overload(decompositions, name, overload, function)
    if overrides is not None:
        decompositions.update(overrides)
    return decompositions


def _aminmax(self, dim=None, keepdim=False):
    dims = () if dim is None else (dim,)
    return torch.amin(self, dims, keepdim), torch.amax(self, dims, keepdim)


def _copy_contiguous(value):
    destination = torch.zeros_like(value, memory_format=torch.contiguous_format)
    return torch.ops.aten.copy.default(destination, value)


def _select_copy(self, dim, index):
    return _copy_contiguous(torch.select(self, dim, index))


def _slice_copy(self, dim=0, start=None, end=None, step=1):
    if step <= 0:
        raise ValueError("slice step must be positive")
    start, end, step = slice(start, end, step).indices(self.shape[dim])
    indices = torch.arange(start, max(start, end), step, device=self.device)
    return torch.index_select(self, dim, indices)


def _detach_copy(self):
    return _copy_contiguous(self.detach())


def _add_relu(self, other, alpha=1):
    if self.dtype not in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float32,
        torch.float64,
    ):
        raise RuntimeError(f"_add_relu does not support {self.dtype}")

    dtype = torch.result_type(self, other)
    upper = (
        torch.finfo(self.dtype).max
        if self.dtype.is_floating_point
        else torch.iinfo(self.dtype).max
    )
    if dtype in (torch.float32, torch.float64):
        lhs = self.to(dtype)
        rhs = (
            other.to(dtype)
            if isinstance(other, torch.Tensor)
            else torch.scalar_tensor(other, dtype=dtype, device=self.device)
        )
        scale = torch.full_like(rhs, alpha)
        total = torch.ops.prims.fma.default(rhs, scale, lhs)
        return torch.where(
            total > 0,
            torch.clamp_max(total, float(upper)),
            torch.zeros_like(total),
        )

    bounds = torch.iinfo(dtype)
    alpha = int(alpha)
    if not bounds.min <= alpha <= bounds.max:
        raise RuntimeError("alpha is outside the result type")
    total = torch.add(self, other, alpha=alpha)
    return torch.clamp(total, min=0, max=min(bounds.max, upper))


def _search_value(boundaries, value):
    if isinstance(value, torch.SymFloat):
        sample = 0.0
    elif isinstance(value, torch.SymInt):
        sample = 0
    elif isinstance(value, torch.SymBool):
        sample = False
    else:
        sample = value
    dtype = torch.result_type(boundaries, sample)
    scalar = torch.ops.aten.scalar_tensor.default(
        value, dtype=dtype, device=boundaries.device
    )
    return boundaries.to(dtype), scalar


def _searchsorted_scalar(
    sorted_sequence,
    self,
    *,
    out_int32=False,
    right=False,
    side=None,
    sorter=None,
):
    boundaries, value = _search_value(sorted_sequence, self)
    return torch.ops.aten.searchsorted.Tensor(
        boundaries,
        value,
        out_int32=out_int32,
        right=right,
        side=side,
        sorter=sorter,
    )


def _searchsorted_scalar_out(
    sorted_sequence,
    self,
    *,
    out_int32=False,
    right=False,
    side=None,
    sorter=None,
    out,
):
    boundaries, value = _search_value(sorted_sequence, self)
    return torch.ops.aten.searchsorted.Tensor_out(
        boundaries,
        value,
        out_int32=out_int32,
        right=right,
        side=side,
        sorter=sorter,
        out=out,
    )


def _bucketize_scalar(self, boundaries, *, out_int32=False, right=False):
    boundaries, value = _search_value(boundaries, self)
    return torch.ops.aten.bucketize.Tensor(
        value, boundaries, out_int32=out_int32, right=right
    )


def _special_xlog1py(self, other):
    tensor = self if isinstance(self, torch.Tensor) else other
    result_dtype = torch.result_type(self, other)
    if result_dtype.is_complex:
        raise NotImplementedError(
            "ATen CPU special_xlog1py requires real inputs"
        )
    if not result_dtype.is_floating_point:
        result_dtype = torch.get_default_dtype()
    work_dtype = (
        torch.float32
        if result_dtype in (torch.float16, torch.bfloat16)
        else result_dtype
    )

    def convert(value):
        if isinstance(value, torch.Tensor):
            return value.to(work_dtype)
        return torch.scalar_tensor(
            value, dtype=work_dtype, device=tensor.device
        )

    left, right = convert(self), convert(other)
    product = left * torch.log1p(right)
    finite_or_zero = torch.where(left == 0, torch.zeros_like(product), product)
    return torch.where(torch.isnan(right), right, finite_or_zero).to(
        result_dtype
    )


def _trilinear(i1, i2, i3, expand1, expand2, expand3, sumdim, unroll_dim=1):
    rank = i1.ndim + len(expand1)
    if not 0 <= unroll_dim < rank:
        raise RuntimeError(f"unroll_dim must be in [0,{rank - 1}]")

    def expand(value, axes):
        for dim in sorted({axis % rank for axis in axes}):
            value = value.unsqueeze(dim)
        return value

    left, middle, right = (
        expand(value, axes)
        for value, axes in ((i1, expand1), (i2, expand2), (i3, expand3))
    )
    product = left * middle * right
    dims = sorted({axis % rank for axis in sumdim})
    return product.sum(dims, dtype=i1.dtype) if dims else product


def _bilinear(input1, input2, weight, bias=None):
    left = input1.flatten(0, -2) if input1.ndim > 1 else input1.unsqueeze(0)
    right = input2.flatten(0, -2) if input2.ndim > 1 else input2.unsqueeze(0)
    result = _trilinear(left, weight, right, (1, 3), (0,), (1, 2), (2, 3))
    result = result.reshape((*input1.shape[:-1], weight.shape[0]))
    return result if bias is None else result + bias


def default_decompositions(overrides=None):
    """Return Buddy defaults with explicit caller entries taking precedence."""
    decompositions = foreach_decompositions()
    decompositions.update(amp_decompositions())
    decompositions.update(optimizer_decompositions())
    decompositions.update(spatial_decompositions())
    decompositions.update(window_decompositions())
    decompositions.update(kaiser_decompositions())
    decompositions.update(LOGSPACE_DECOMPOSITIONS)
    decompositions.update(HISTOGRAM_DECOMPOSITIONS)
    linalg_table = register_linalg_decompositions({})
    decompositions.update(linalg_table)
    for upstream_name in (
        "_unsafe_masked_index_put_accumulate",
        "_euclidean_dist",
    ):
        upstream_packet = getattr(torch.ops.aten, upstream_name, None)
        if upstream_packet is not None:
            decompositions.update(get_decompositions([upstream_packet]))
    for name, overload, decompose in (
        ("linalg__powsum", "default", linalg_powsum),
        ("_foreach_powsum", "Scalar", foreach_powsum),
        ("_grouped_mm", "default", grouped_mm),
        ("_add_relu", "Tensor", _add_relu),
        ("_add_relu", "Scalar", _add_relu),
        ("_aminmax", "default", _aminmax),
        ("_aminmax", "dim", _aminmax),
        ("aminmax", "default", _aminmax),
        ("searchsorted", "Scalar", _searchsorted_scalar),
        ("searchsorted", "Scalar_out", _searchsorted_scalar_out),
        ("bucketize", "Scalar", _bucketize_scalar),
        ("select_copy", "int", _select_copy),
        ("slice_copy", "Tensor", _slice_copy),
        ("detach_copy", "default", _detach_copy),
        ("_trilinear", "default", _trilinear),
        ("bilinear", "default", _bilinear),
        ("special_xlog1py", "default", _special_xlog1py),
        ("special_xlog1py", "self_scalar", _special_xlog1py),
        ("special_xlog1py", "other_scalar", _special_xlog1py),
        *LEGACY_DECOMPOSITIONS,
        *FAKE_QUANT_DECOMPOSITIONS,
    ):
        _register_overload(decompositions, name, overload, decompose)

    if overrides:
        upstream = {}
        with contextlib.suppress(Exception):
            from torch._inductor.decomposition import decompositions as ind

            upstream = ind
        torch_refs = getattr(torch, "_refs", None)
        reference_eye = getattr(torch_refs, "eye", None)

        native_defaults = [
            *LOGSPACE_DECOMPOSITIONS,
            *HISTOGRAM_DECOMPOSITIONS,
            *linalg_table,
        ]
        for name, overloads in (
            ("searchsorted", ("Scalar", "Scalar_out")),
            ("bucketize", ("Scalar",)),
            (
                "bernoulli",
                ("default", "out", "p", "Tensor", "Tensor_out", "float_out"),
            ),
            ("bernoulli_", ("Tensor", "float")),
            ("_standard_gamma", ("default", "out")),
            ("_sample_dirichlet", ("default", "out")),
            ("binomial", ("default", "out")),
            ("poisson", ("default", "out")),
            ("multinomial", ("default", "out")),
            ("linalg_ldl_factor_ex", ("default",)),
            ("linalg_ldl_solve", ("default",)),
            ("linalg_eig", ("default",)),
            ("linalg_eigvals", ("default",)),
            ("geqrf", ("default",)),
            ("ormqr", ("default",)),
            ("linalg_householder_product", ("default",)),
            ("linalg_qr", ("default",)),
            ("cholesky", ("default", "out")),
            ("linalg_cholesky_ex", ("default",)),
            ("cholesky_solve", ("default",)),
            ("cholesky_inverse", ("default",)),
            ("linalg_lu_factor_ex", ("default",)),
            ("linalg_lu_solve", ("default", "out")),
            *_NATIVE_OVERRIDDEN_INDUCTOR_TARGETS,
        ):
            for ov in overloads:
                op = _lookup_overload(name, ov)
                if op is not None:
                    native_defaults.append(op)
        replaced_defaults = {
            target: upstream.get(target) for target in native_defaults
        }
        for ov in ("default", "m"):
            eye_op = _lookup_overload("eye", ov)
            if eye_op is not None:
                replaced_defaults[eye_op] = reference_eye

        gs_wrapped = {}
        for ov in ("default", "out"):
            gs_op = _lookup_overload("grid_sampler_2d", ov)
            if (
                gs_op is not None
                and gs_op in upstream
                and overrides.get(gs_op) is upstream[gs_op]
            ):
                gs_wrapped[gs_op] = _wrap_stock_grid_sampler_2d(upstream[gs_op])

        for target, function in overrides.items():
            if target in gs_wrapped:
                decompositions[target] = gs_wrapped[target]
            elif function is not replaced_defaults.get(target):
                decompositions[target] = function

    return decompositions
