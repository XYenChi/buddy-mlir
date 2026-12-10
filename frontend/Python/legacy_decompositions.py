# ===- legacy_decompositions.py -----------------------------------------------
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
# CPU decompositions for legacy ATen FFT, softmax, GLU, eye, and linear
# combination overloads.
#
# ===---------------------------------------------------------------------------

from __future__ import annotations

import math

import torch


def _fft_step(n, d):
    product = n * d
    return (
        math.copysign(float("inf"), product) if product == 0 else 1.0 / product
    )


def _fft_options(dtype, layout, device, pin_memory):
    dtype = torch.get_default_dtype() if dtype is None else dtype
    if not dtype.is_floating_point:
        raise RuntimeError(
            "FFT frequency generation requires a floating point dtype"
        )
    return {
        "dtype": dtype,
        "layout": layout,
        "device": device,
        "pin_memory": pin_memory,
    }


def _fft_fftfreq(
    n, d=1.0, *, dtype=None, layout=None, device=None, pin_memory=None
):
    if n < 0:
        raise RuntimeError("fftfreq requires a nonnegative length")
    options = _fft_options(dtype, layout, device, pin_memory)
    first = torch.arange((n + 1) // 2, **options)
    if n == 0 or n == 1:
        return first * _fft_step(n, d)
    second = torch.arange(-(n // 2), 0, **options)
    return torch.cat((first, second)) * _fft_step(n, d)


def _fft_rfftfreq(
    n, d=1.0, *, dtype=None, layout=None, device=None, pin_memory=None
):
    options = _fft_options(dtype, layout, device, pin_memory)
    half = n // 2 if n >= 0 else -((-n) // 2)
    return torch.arange(half + 1, **options) * _fft_step(n, d)


def _softmax_dim(tensor, dim):
    return tensor.dim() - 1 if dim is None else dim


def _softmax_accumulator(value):
    if value.dtype in (torch.float16, torch.bfloat16):
        return value.to(torch.float32)
    return value


def _masked_softmax(self, mask, dim=None, mask_type=None):
    if self.device.type != "cpu":
        raise NotImplementedError("masked softmax decomposition is CPU-only")
    if mask.dtype != torch.bool:
        raise RuntimeError("mask must be a boolean tensor")
    if mask.dim() != 2 or self.dim() != 4:
        mask_type = 2
    if mask_type == 2:
        if mask.shape != self.shape:
            raise RuntimeError("the generic mask must match the input shape")
    elif mask_type == 1:
        if mask.shape != (self.size(0), self.size(2)):
            raise RuntimeError(
                "the padding mask must have shape (batch, sequence)"
            )
        mask = mask[:, None, None, :]
    elif mask_type == 0:
        if mask.shape != (self.size(2), self.size(2)):
            raise RuntimeError(
                "the attention mask must have shape (sequence, sequence)"
            )
        mask = mask[None, None, :, :]
    else:
        raise RuntimeError("mask_type must be 0, 1 or 2")

    shape = self.shape
    dim = _softmax_dim(self, dim)
    if self.dim() == 0:
        self, mask = self.reshape(1), mask.reshape(1)
    logits = torch.where(mask, -float("inf"), _softmax_accumulator(self))
    shifted = (logits - torch.amax(logits, dim=dim, keepdim=True)).to(
        self.dtype
    )
    values = torch.exp(_softmax_accumulator(shifted)).to(self.dtype)
    # The native CPU path stores the exponent in the input dtype before
    # summing and divides zero by zero for a wholly masked row.
    values = torch.where(mask, 0.0, _softmax_accumulator(values))
    normalizer = torch.reciprocal(torch.sum(values, dim=dim, keepdim=True))
    return (values * normalizer).to(self.dtype).reshape(shape)


def _masked_softmax_backward(grad_output, output, mask, dim=None):
    if grad_output.device.type != "cpu":
        raise NotImplementedError(
            "masked softmax backward decomposition is CPU-only"
        )
    if grad_output.shape != mask.shape or mask.dtype != torch.bool:
        raise RuntimeError("the boolean mask must match the gradient shape")
    shape = grad_output.shape
    dim = _softmax_dim(grad_output, dim)
    if grad_output.dim() == 0:
        grad_output, output, mask = (
            tensor.reshape(1) for tensor in (grad_output, output, mask)
        )
    grad_values = _softmax_accumulator(grad_output)
    output_values = _softmax_accumulator(output)
    products = (grad_values * output_values).to(grad_output.dtype)
    products = torch.where(mask, 0.0, _softmax_accumulator(products))
    row_sum = products.sum(dim=dim, keepdim=True)
    grad_input = output_values * (grad_values - row_sum)
    return (
        torch.where(mask, 0.0, grad_input).to(grad_output.dtype).reshape(shape)
    )


def _glu_jvp(glu, x, dx, dim):
    if x.device.type != "cpu" or x.dtype not in (torch.float32, torch.float64):
        raise NotImplementedError(
            "GLU JVP decomposition requires a CPU float or double input"
        )
    extent = x.size(dim)
    if extent % 2:
        raise RuntimeError("the GLU axis must have an even size")
    half = extent // 2
    b = torch.narrow(x, dim, half, half)
    da = torch.narrow(dx, dim, 0, half)
    db = torch.narrow(dx, dim, half, half)
    sigmoid = torch.reciprocal(1 + torch.exp(-b))
    return da * sigmoid + glu * (db - sigmoid * db)


def _eye(
    n,
    m=None,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
):
    if m is None:
        m = n
    if n < 0 or m < 0:
        raise RuntimeError("eye sizes must be nonnegative")
    if layout not in (None, torch.strided) or pin_memory:
        raise NotImplementedError("Buddy eye requires ordinary strided storage")
    dtype = torch.get_default_dtype() if dtype is None else dtype
    if n == 0 or m == 0:
        return torch.empty((n, m), dtype=dtype, device=device)
    rows = torch.arange(n, dtype=torch.int64, device=device).unsqueeze(1)
    columns = torch.arange(m, dtype=torch.int64, device=device).unsqueeze(0)
    return (rows == columns).to(dtype)


def _compute_linear_combination(input, coefficients, initial=None):
    """Accumulate terms in ATen order, including the supplied initial value."""
    if input.dim() < 1 or coefficients.dim() != 2:
        raise ValueError(
            "linear combination requires input and a coefficient matrix"
        )
    rows, terms = coefficients.shape
    if not input.numel() or not coefficients.numel() or terms > input.shape[0]:
        raise ValueError(
            "linear combination requires nonempty compatible operands"
        )
    supported = {
        torch.float32: torch.float32,
        torch.float64: torch.float64,
        torch.complex64: torch.float32,
        torch.complex128: torch.float64,
    }
    if supported.get(input.dtype) != coefficients.dtype:
        raise NotImplementedError(
            "linear combination requires real coefficients matching its input precision"
        )
    expected_shape = (rows, *input.shape[1:])
    if initial is not None and (
        initial.shape != expected_shape or initial.dtype != input.dtype
    ):
        raise ValueError(
            "linear combination out must have its result shape and dtype"
        )
    complex_input = input.is_complex()
    if complex_input:
        input = torch.view_as_real(input)
        accumulator = (
            torch.view_as_real(initial)
            if initial is not None
            else input.new_zeros((*expected_shape, 2))
        )
    else:
        accumulator = (
            initial if initial is not None else input.new_zeros(expected_shape)
        )
    coefficient_shape = (rows, *((1,) * (input.dim() - 1)))
    for term in range(terms):
        value = input.select(0, term).unsqueeze(0).expand_as(accumulator)
        weight = (
            coefficients.select(1, term)
            .reshape(coefficient_shape)
            .expand_as(accumulator)
        )
        accumulator = torch.ops.prims.fma.default(value, weight, accumulator)
    return torch.view_as_complex(accumulator) if complex_input else accumulator


def _compute_linear_combination_accumulating_out(input, coefficients, *, out):
    result = _compute_linear_combination(input, coefficients, initial=out)
    return torch.ops.aten.copy_.default(out, result)


LEGACY_DECOMPOSITIONS = (
    ("_compute_linear_combination", "default", _compute_linear_combination),
    ("eye", "default", _eye),
    ("eye", "m", _eye),
    ("fft_fftfreq", "default", _fft_fftfreq),
    ("fft_rfftfreq", "default", _fft_rfftfreq),
    ("_masked_softmax", "default", _masked_softmax),
    ("_masked_softmax_backward", "default", _masked_softmax_backward),
    ("glu_jvp", "default", _glu_jvp),
)
