"""ATen CPU fake-quantization decompositions with their cache masks."""

from __future__ import annotations

import torch


def _validate_range(quant_min, quant_max):
    if quant_min > quant_max:
        raise RuntimeError("quant_min must be less than or equal to quant_max")


def _round_even(value):
    # Beyond the mantissa precision the representable values are integral.
    # Keep non-finite and large values out of the round lowering's i64 cast.
    limit = 2**52 if value.dtype == torch.float64 else 2**23
    has_fraction = torch.abs(value) < limit
    rounded = torch.round(torch.where(has_fraction, value, 0.0))
    return torch.where(has_fraction, rounded, value)


def _to_int64(value, *, nan_is_upper):
    lower, upper = -(2**63), 2**63
    in_range = (value >= lower) & (value < upper)
    integer = torch.where(in_range, value, 0.0).to(torch.int64)
    endpoint = torch.where(
        value < lower,
        torch.full_like(integer, lower),
        torch.full_like(integer, upper - 1),
    )
    if not nan_is_upper:
        endpoint = torch.where(torch.isnan(value), lower, endpoint)
    return torch.where(in_range, integer, endpoint)


def _check_input(self):
    if self.device.type != "cpu":
        raise NotImplementedError("fake quantization decomposition is CPU-only")
    if self.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ):
        raise RuntimeError("fake quantization expects a floating-point input")


def _scaled_input(self, scale):
    dtype = torch.float64 if self.dtype == torch.float64 else torch.float32
    return self.to(dtype) * torch.reciprocal(scale).to(dtype)


def _quantize_tensor(self, scale, zero_point, quant_min, quant_max):
    value = _scaled_input(self, scale)
    shifted = _round_even(value) + zero_point.to(value.dtype)
    mask = (shifted >= quant_min) & (shifted <= quant_max)
    # std::fmin/std::fmax compare the quantization bounds in double and map
    # an unordered input to the lower bound.
    shifted = torch.where(
        torch.isnan(shifted), float(quant_min), shifted.to(torch.float64)
    )
    clipped = shifted.clamp(quant_min, quant_max)
    integer = _to_int64(clipped, nan_is_upper=False)
    # ATen multiplies the integral difference by the original float scale,
    # even for double input and output.
    output = (integer - zero_point).to(torch.float32) * scale
    return output.to(self.dtype), mask


def _tensor_scalar_params(self, scale, zero_point, quant_min, quant_max):
    _check_input(self)
    _validate_range(quant_min, quant_max)
    if not quant_min <= zero_point <= quant_max:
        raise RuntimeError("zero_point must be within the quantization range")
    scale = torch.scalar_tensor(scale, dtype=torch.float32, device=self.device)
    zero_point = torch.scalar_tensor(
        zero_point, dtype=torch.int64, device=self.device
    )
    return _quantize_tensor(self, scale, zero_point, quant_min, quant_max)


def _tensor_tensor_params(
    self, scale, zero_point, fake_quant_enabled, quant_min, quant_max
):
    _check_input(self)
    _validate_range(quant_min, quant_max)
    scale = scale.reshape(()).to(torch.float32)
    zero_point = zero_point.reshape(()).to(torch.int32).to(torch.int64)
    enabled = fake_quant_enabled.reshape(()).to(torch.int32) != 0
    output, mask = _quantize_tensor(
        self, scale, zero_point, quant_min, quant_max
    )
    return torch.where(enabled, output, self), mask | torch.logical_not(enabled)


def _learnable_tensor(
    self, scale, zero_point, quant_min, quant_max, grad_factor=1.0
):
    _check_input(self)
    _validate_range(quant_min, quant_max)
    scale = scale[0].to(torch.float32)
    rounded = _round_even(zero_point[0].to(torch.float32))
    zero_point = _to_int64(
        rounded.clamp(quant_min, quant_max), nan_is_upper=True
    )
    output, _ = _quantize_tensor(self, scale, zero_point, quant_min, quant_max)
    return output


def _channel_params(self, scale, zero_point, axis, quant_min, quant_max):
    _check_input(self)
    _validate_range(quant_min, quant_max)
    if not 0 <= axis < self.dim() or scale.dim() != 1 or zero_point.dim() != 1:
        raise RuntimeError(
            "per-channel fake quantization expects vector qparams on a valid axis"
        )
    if scale.numel() != self.size(axis) or zero_point.numel() != self.size(
        axis
    ):
        raise RuntimeError("per-channel qparams must cover every channel")
    if scale.dtype != torch.float32 or zero_point.dtype not in (
        torch.int32,
        torch.float16,
        torch.float32,
    ):
        raise RuntimeError("unsupported per-channel qparam dtype")
    shape = [1] * self.dim()
    shape[axis] = self.size(axis)
    scale = scale.reshape(shape)
    zero_point = zero_point.reshape(shape)
    if zero_point.dtype.is_floating_point:
        # The native CPU expression contracts x * inv_scale + zero_point
        # before the lrintf conversion, including immediately around ties.
        dtype = torch.float64 if self.dtype == torch.float64 else torch.float32
        shifted = torch.ops.prims.fma.default(
            self.to(dtype),
            torch.reciprocal(scale).to(dtype),
            zero_point.to(dtype),
        )
        rounded = _round_even(shifted.to(torch.float32))
    else:
        value = _scaled_input(self, scale)
        rounded = _round_even(value) + zero_point.to(value.dtype)
    integer = _to_int64(rounded, nan_is_upper=True)
    mask = (integer >= quant_min) & (integer <= quant_max)
    clipped = integer.to(torch.float64).clamp(quant_min, quant_max)
    output = (clipped - zero_point.to(torch.float64)) * scale.to(torch.float64)
    return output.to(self.dtype), mask


def _learnable_channel(
    self, scale, zero_point, axis, quant_min, quant_max, grad_factor=1.0
):
    rounded = _round_even(zero_point.to(torch.float32)).clamp(
        quant_min, quant_max
    )
    zero_point = rounded.to(torch.int32)
    output, _ = _channel_params(
        self, scale, zero_point, axis, quant_min, quant_max
    )
    return output


def _cachemask_backward(grad, mask):
    if mask.dtype != torch.bool or grad.numel() != mask.numel():
        raise RuntimeError(
            "expected a boolean mask with the gradient's element count"
        )
    return grad if grad.numel() == 0 else grad * mask


FAKE_QUANT_DECOMPOSITIONS = (
    (
        "fake_quantize_per_tensor_affine_cachemask",
        "default",
        _tensor_scalar_params,
    ),
    (
        "_fake_quantize_per_tensor_affine_cachemask_tensor_qparams",
        "default",
        _tensor_tensor_params,
    ),
    ("fake_quantize_per_channel_affine_cachemask", "default", _channel_params),
    (
        "_fake_quantize_learnable_per_tensor_affine",
        "default",
        _learnable_tensor,
    ),
    (
        "_fake_quantize_learnable_per_channel_affine",
        "default",
        _learnable_channel,
    ),
    (
        "fake_quantize_per_tensor_affine_cachemask_backward",
        "default",
        _cachemask_backward,
    ),
    (
        "fake_quantize_per_channel_affine_cachemask_backward",
        "default",
        _cachemask_backward,
    ),
)
