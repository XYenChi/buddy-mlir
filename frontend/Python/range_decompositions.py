# ===- range_decompositions.py ------------------------------------------------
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
# Keep ATen CPU logspace endpoint arithmetic visible to the native frontend.
#
# ===---------------------------------------------------------------------------

from __future__ import annotations

import torch


@torch.library.custom_op(
    "buddy::range_logspace",
    mutates_args=(),
    schema="(Tensor start, Tensor end, int steps, float base, ScalarType dtype) -> Tensor",
)
def range_logspace(start, end, steps, base, dtype):
    return torch.ops.aten.logspace.Tensor_Tensor(
        start, end, steps, base, dtype=dtype
    )


@range_logspace.register_fake
def _range_logspace_fake(start, end, steps, base, dtype):
    return torch.empty((steps,), dtype=dtype, device=start.device)


def _endpoint(value, device):
    if isinstance(value, torch.Tensor):
        if value.ndim != 0:
            raise RuntimeError("logspace only supports 0-dimensional endpoints")
        return value.to(device=device)
    if isinstance(value, complex):
        dtype = torch.complex128
    elif isinstance(value, float):
        dtype = torch.float64
    elif isinstance(value, bool):
        dtype = torch.bool
    else:
        dtype = torch.int64
    return torch.scalar_tensor(value, dtype=dtype, device=device)


def _logspace(
    start,
    end,
    steps,
    base=10.0,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
):
    if steps < 0:
        raise RuntimeError("number of steps must be non-negative")
    if layout not in (None, torch.strided) or pin_memory:
        raise NotImplementedError(
            "native logspace requires strided unpinned output"
        )
    device = (
        torch.get_default_device() if device is None else torch.device(device)
    )
    start = _endpoint(start, device)
    end = _endpoint(end, device)
    complex_endpoints = start.is_complex() or end.is_complex()
    if dtype is None:
        dtype = torch.get_default_dtype()
        if complex_endpoints:
            complex_map = {
                torch.float32: torch.complex64,
                torch.float64: torch.complex128,
            }
            if hasattr(torch, "complex32"):
                complex_map[torch.float16] = torch.complex32
            dtype = complex_map[dtype]
    elif complex_endpoints and not dtype.is_complex:
        raise RuntimeError("logspace complex endpoints require complex output")
    return range_logspace(start, end, steps, base, dtype)


def _logspace_out(start, end, steps, base=10.0, *, out):
    result = _logspace(
        start, end, steps, base, dtype=out.dtype, device=out.device
    )
    if out.numel() != steps:
        out.resize_((steps,))
    return out.copy_(result.reshape(out.shape))


_LOGSPACE_PACKET = getattr(torch.ops.aten, "logspace", None)
LOGSPACE_DECOMPOSITIONS = {
    target: (_logspace_out if name.endswith("out") else _logspace)
    for name in (
        "default",
        "Tensor_Tensor",
        "Tensor_Scalar",
        "Scalar_Tensor",
        "out",
        "Tensor_Tensor_out",
        "Tensor_Scalar_out",
        "Scalar_Tensor_out",
    )
    if (
        target := (
            getattr(_LOGSPACE_PACKET, name, None)
            if _LOGSPACE_PACKET is not None
            else None
        )
    )
    is not None
}
