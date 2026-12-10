# ===- fake_quant_decompositions.py -------------------------------------------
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
# ATen CPU fake-quantization decompositions with their cache masks.
#
# ===---------------------------------------------------------------------------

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
    del grad_factor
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
    del grad_factor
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


def _learnable_tensor_backward(
    grad, self, scale, zero_point, quant_min, quant_max, grad_factor=1.0
):
    x_f = self.to(torch.float32)
    g_f = grad.to(torch.float32)
    s_f = scale.to(torch.float32).reshape(())
    zp = torch.clamp(
        torch.trunc(zero_point.to(torch.float32) + 0.5),
        quant_min,
        quant_max,
    ).reshape(())
    xq = x_f * (1.0 / s_f) + zp
    x_temp = _round_even(xq)
    lt_min = x_temp < quant_min
    gt_max = x_temp > quant_max
    d_x = torch.where(~(lt_min | gt_max), grad, torch.zeros_like(grad))
    q_x = torch.clamp(x_temp, quant_min, quant_max)
    d_scale_elem = (
        torch.where(
            lt_min,
            float(quant_min) - zp,
            torch.where(gt_max, float(quant_max) - zp, q_x - xq),
        )
        * g_f
        * grad_factor
    )
    d_zp_elem = torch.where(
        lt_min | gt_max,
        -s_f * g_f * grad_factor,
        torch.zeros_like(g_f),
    )
    d_scale = d_scale_elem.sum().reshape(scale.shape).to(scale.dtype)
    d_zp = d_zp_elem.sum().reshape(zero_point.shape).to(zero_point.dtype)
    return d_x, d_scale, d_zp


def _learnable_channel_backward(
    grad, self, scale, zero_point, axis, quant_min, quant_max, grad_factor=1.0
):
    rank = self.dim()
    axis = axis + rank if axis < 0 else axis
    shape = [1] * rank
    shape[axis] = self.size(axis)
    x_f = self.to(torch.float32)
    g_f = grad.to(torch.float32)
    s_f = scale.to(torch.float32).reshape(shape)
    zp = torch.clamp(
        torch.trunc(zero_point.to(torch.float32) + 0.5),
        quant_min,
        quant_max,
    ).reshape(shape)
    xq = x_f * (1.0 / s_f) + zp
    x_temp = _round_even(xq)
    lt_min = x_temp < quant_min
    gt_max = x_temp > quant_max
    d_x = torch.where(~(lt_min | gt_max), grad, torch.zeros_like(grad))
    q_x = torch.clamp(x_temp, quant_min, quant_max)
    d_scale_elem = (
        torch.where(
            lt_min,
            float(quant_min) - zp,
            torch.where(gt_max, float(quant_max) - zp, q_x - xq),
        )
        * g_f
        * grad_factor
    )
    d_zp_elem = torch.where(
        lt_min | gt_max,
        -s_f * g_f * grad_factor,
        torch.zeros_like(g_f),
    )
    red_dims = [d for d in range(rank) if d != axis]
    d_scale = (
        (d_scale_elem.sum(dim=red_dims) if red_dims else d_scale_elem)
        .reshape(scale.shape)
        .to(scale.dtype)
    )
    d_zp = (
        (d_zp_elem.sum(dim=red_dims) if red_dims else d_zp_elem)
        .reshape(zero_point.shape)
        .to(zero_point.dtype)
    )
    return d_x, d_scale, d_zp


def _fused_moving_avg_obs_fq_helper_functional(
    self,
    observer_on,
    fake_quant_on,
    running_min,
    running_max,
    scale,
    zero_point,
    averaging_const,
    quant_min,
    quant_max,
    ch_axis,
    per_row_fake_quant=False,
    symmetric_quant=False,
):
    if self.numel() == 0:
        return (
            self.clone(),
            torch.empty_like(self, dtype=torch.bool),
            running_min.clone(),
            running_max.clone(),
            scale.clone(),
            zero_point.clone(),
        )
    obs = (observer_on != 0).reshape(())
    fq = (fake_quant_on != 0).reshape(())
    if per_row_fake_quant:
        axis = ch_axis + self.dim() if ch_axis < 0 else ch_axis
        red_dims = [d for d in range(self.dim()) if d != axis]
        x_min = (
            (self.amin(dim=red_dims) if red_dims else self)
            .to(running_min.dtype)
            .reshape(running_min.shape)
        )
        x_max = (
            (self.amax(dim=red_dims) if red_dims else self)
            .to(running_max.dtype)
            .reshape(running_max.shape)
        )
    else:
        x_min = self.amin().to(running_min.dtype).reshape(running_min.shape)
        x_max = self.amax().to(running_max.dtype).reshape(running_max.shape)

    cand_rmin = torch.where(
        torch.isinf(running_min),
        x_min,
        running_min + averaging_const * (x_min - running_min),
    )
    cand_rmax = torch.where(
        torch.isinf(running_max),
        x_max,
        running_max + averaging_const * (x_max - running_max),
    )
    new_rmin = torch.where(obs, cand_rmin, running_min)
    new_rmax = torch.where(obs, cand_rmax, running_max)

    eps = torch.finfo(torch.float32).eps
    min_val = torch.minimum(new_rmin, torch.zeros_like(new_rmin))
    max_val = torch.maximum(new_rmax, torch.zeros_like(new_rmax))
    if symmetric_quant:
        qrange_half = float(quant_max - quant_min) / 2.0
        if (quant_max - quant_min) % 2 == 1:
            zp_val = int((quant_max + quant_min + 1) // 2)
            neg_denom = float(zp_val - quant_min)
            pos_denom = float(quant_max - zp_val)
        else:
            zp_val = int((quant_max + quant_min) // 2)
            neg_denom = qrange_half + 0.5
            pos_denom = qrange_half - 0.5
        calc_scale = torch.maximum(-min_val / neg_denom, max_val / pos_denom)
        calc_scale = torch.maximum(
            calc_scale.to(scale.dtype), torch.full_like(scale, eps)
        )
        calc_zp = torch.full_like(zero_point, zp_val)
    else:
        calc_scale_f64 = (
            max_val.to(torch.float64) - min_val.to(torch.float64)
        ) / float(quant_max - quant_min)
        zero_range = (calc_scale_f64 == 0.0) | torch.isinf(1.0 / calc_scale_f64)
        calc_scale_f64 = torch.where(
            zero_range, torch.full_like(calc_scale_f64, 0.1), calc_scale_f64
        )
        zp_from_min = (
            float(quant_min) - min_val.to(torch.float64) / calc_scale_f64
        )
        nudged_zp = torch.where(
            zp_from_min < quant_min,
            torch.full_like(zp_from_min, float(quant_min)),
            torch.where(
                zp_from_min > quant_max,
                torch.full_like(zp_from_min, float(quant_max)),
                _round_even(zp_from_min),
            ),
        )
        nudged_zp = torch.where(
            zero_range, torch.zeros_like(nudged_zp), nudged_zp
        )
        calc_scale = torch.maximum(
            calc_scale_f64.to(scale.dtype), torch.full_like(scale, eps)
        )
        calc_zp = nudged_zp.to(zero_point.dtype)

    new_scale = torch.where(fq, calc_scale.reshape(scale.shape), scale)
    new_zp = torch.where(fq, calc_zp.reshape(zero_point.shape), zero_point)

    if per_row_fake_quant:
        fq_out, fq_mask = _channel_params(
            self, new_scale, new_zp, ch_axis, quant_min, quant_max
        )
    else:
        fq_out, fq_mask = _tensor_tensor_params(
            self,
            new_scale.reshape([1]),
            new_zp.reshape([1]),
            fake_quant_on.reshape([1]),
            quant_min,
            quant_max,
        )
    out = torch.where(fq, fq_out, self.clone())
    mask = torch.where(fq, fq_mask, torch.ones_like(self, dtype=torch.bool))
    return out, mask, new_rmin, new_rmax, new_scale, new_zp


def _fused_moving_avg_obs_fq_helper(
    self,
    observer_on,
    fake_quant_on,
    running_min,
    running_max,
    scale,
    zero_point,
    averaging_const,
    quant_min,
    quant_max,
    ch_axis,
    per_row_fake_quant=False,
    symmetric_quant=False,
):
    out, mask, rmin, rmax, sc, zp = _fused_moving_avg_obs_fq_helper_functional(
        self,
        observer_on,
        fake_quant_on,
        running_min,
        running_max,
        scale,
        zero_point,
        averaging_const,
        quant_min,
        quant_max,
        ch_axis,
        per_row_fake_quant,
        symmetric_quant,
    )
    running_min.copy_(rmin)
    running_max.copy_(rmax)
    scale.copy_(sc)
    zero_point.copy_(zp)
    return out, mask


def _fused_moving_avg_obs_fake_quant(
    self,
    observer_on,
    fake_quant_on,
    running_min,
    running_max,
    scale,
    zero_point,
    averaging_const,
    quant_min,
    quant_max,
    ch_axis,
    per_row_fake_quant=False,
    symmetric_quant=False,
):
    out, _ = _fused_moving_avg_obs_fq_helper(
        self,
        observer_on,
        fake_quant_on,
        running_min,
        running_max,
        scale,
        zero_point,
        averaging_const,
        quant_min,
        quant_max,
        ch_axis,
        per_row_fake_quant,
        symmetric_quant,
    )
    return out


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
    (
        "_fake_quantize_learnable_per_tensor_affine_backward",
        "default",
        _learnable_tensor_backward,
    ),
    (
        "_fake_quantize_learnable_per_channel_affine_backward",
        "default",
        _learnable_channel_backward,
    ),
    (
        "_fused_moving_avg_obs_fq_helper_functional",
        "default",
        _fused_moving_avg_obs_fq_helper_functional,
    ),
    (
        "_fused_moving_avg_obs_fq_helper",
        "default",
        _fused_moving_avg_obs_fq_helper,
    ),
    (
        "fused_moving_avg_obs_fake_quant",
        "default",
        _fused_moving_avg_obs_fake_quant,
    ),
)
