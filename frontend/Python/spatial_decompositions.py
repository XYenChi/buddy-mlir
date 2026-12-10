# ===- spatial_decompositions.py -----------------------------------------------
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
# CPU decompositions and Inductor override filters for legacy/mode convolutions,
# pooling, padding, interpolation, and grid_sampler operators.
#
# ===---------------------------------------------------------------------------

from __future__ import annotations

import contextlib

import torch
import torch.nn.functional as F
from torch._decomp import get_decompositions


def _convolution(
    input,
    weight,
    bias,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
    benchmark,
    deterministic,
    cudnn_enabled,
    allow_tf32=True,
):
    if input.device.type != "cpu":
        raise NotImplementedError(
            "legacy convolution decomposition is CPU-only"
        )
    return torch.ops.aten.convolution.default(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
    )


def _spatial(value, rank):
    return [value] * rank if isinstance(value, int) else value


def _convolution_mode(input, weight, bias, stride, padding, dilation, groups):
    """Apply CPU 'same'/'valid' padding before ordinary convolution."""
    rank = weight.dim() - 2
    if rank not in (1, 2, 3) or input.dim() != weight.dim():
        raise ValueError(
            "convolution mode requires matching batched input and weight ranks"
        )
    stride = list(_spatial(stride, rank))
    dilation = list(_spatial(dilation, rank))
    if len(stride) == 1:
        stride *= rank
    if len(dilation) == 1:
        dilation *= rank
    if len(stride) != rank or len(dilation) != rank:
        raise ValueError(
            "convolution stride and dilation must match its spatial rank"
        )
    if padding == "same":
        if any(step != 1 for step in stride):
            raise ValueError("padding='same' requires unit stride")
        sides = []
        for size, spacing in reversed(list(zip(weight.shape[2:], dilation))):
            total = (size - 1) * spacing
            sides.extend((total // 2, total - total // 2))
        input = F.pad(input, sides)
    elif padding != "valid":
        raise ValueError(f"invalid convolution padding {padding!r}")

    return torch.ops.aten.convolution.default(
        input,
        weight,
        bias,
        stride,
        [0] * rank,
        dilation,
        False,
        [0] * rank,
        groups,
    )


def _conv_padding(
    input, weight, bias=None, stride=1, padding="valid", dilation=1, groups=1
):
    unbatched = input.dim() == weight.dim() - 1
    source = input.unsqueeze(0) if unbatched else input
    output = _convolution_mode(
        source, weight, bias, stride, padding, dilation, groups
    )
    return output.squeeze(0) if unbatched else output


def _slow_convolution(
    self, weight, kernel_size, bias=None, stride=1, padding=0, dilation=1
):
    spatial_rank = len(kernel_size)
    if spatial_rank == 2 and weight.dim() == 2:
        weight = weight.reshape(weight.shape[0], self.shape[-3], *kernel_size)
    if tuple(weight.shape[2:]) != tuple(kernel_size):
        raise RuntimeError("convolution kernel_size must match weight")
    stride = _spatial(stride, spatial_rank)
    padding = _spatial(padding, spatial_rank)
    dilation = _spatial(dilation, spatial_rank)
    unbatched = self.dim() == spatial_rank + 1
    source = self.unsqueeze(0) if unbatched else self
    output = torch.ops.aten.convolution.default(
        source,
        weight,
        bias,
        stride,
        padding,
        dilation,
        False,
        [0] * spatial_rank,
        1,
    )
    return output.squeeze(0) if unbatched else output


def _slow_transposed_convolution(
    self,
    weight,
    kernel_size,
    bias=None,
    stride=1,
    padding=0,
    output_padding=0,
    dilation=1,
):
    rank = len(kernel_size)
    stride, padding, output_padding, dilation = (
        _spatial(value, rank)
        for value in (stride, padding, output_padding, dilation)
    )
    if tuple(weight.shape[2:]) != tuple(kernel_size):
        raise RuntimeError(
            "transposed convolution kernel_size must match weight"
        )
    if any(
        extra >= step and extra >= dilate
        for extra, step, dilate in zip(output_padding, stride, dilation)
    ):
        raise RuntimeError(
            "output padding must be smaller than stride or dilation"
        )
    unbatched = self.dim() == rank + 1
    source = self.unsqueeze(0) if unbatched else self

    for axis, step in enumerate(stride, start=2):
        if step != 1:
            length = source.shape[axis]
            trailing = rank + 1 - axis
            source = F.pad(
                source.unsqueeze(axis + 1), (0, 0) * trailing + (0, step - 1)
            )
            source = source.flatten(axis, axis + 1)
            source = torch.ops.aten.slice.Tensor(
                source, axis, 0, (length - 1) * step + 1
            )

    pads = [
        dilate * (kernel - 1) - pad
        for kernel, pad, dilate in zip(kernel_size, padding, dilation)
    ]
    pad_spec = tuple(
        side
        for pad, extra in reversed(tuple(zip(pads, output_padding)))
        for side in (pad, pad + extra)
    )
    source = F.pad(source, pad_spec)
    reversed_weight = weight.transpose(0, 1).flip(tuple(range(2, rank + 2)))
    output = torch.ops.aten.convolution.default(
        source,
        reversed_weight,
        bias,
        [1] * rank,
        [0] * rank,
        dilation,
        False,
        [0] * rank,
        1,
    )
    return output.squeeze(0) if unbatched else output


def _conv_tbc(self, weight, bias, pad=0):
    if self.dim() != 3 or weight.dim() != 3 or bias.dim() != 1:
        raise RuntimeError(
            "conv_tbc expects rank-3 input and weight and rank-1 bias"
        )
    source = self.permute(1, 2, 0).unsqueeze(2)
    kernel = weight.permute(2, 1, 0).unsqueeze(2)
    output = torch.ops.aten.convolution.default(
        source, kernel, bias, [1, 1], [0, pad], [1, 1], False, [0, 0], 1
    )
    return output.squeeze(2).permute(2, 0, 1)


_CONVOLUTION_DECOMPOSITIONS = (
    ("_convolution", "default", _convolution),
    ("_convolution", "deprecated", _convolution),
    ("_convolution_mode", "default", _convolution_mode),
    ("conv1d", "padding", _conv_padding),
    ("conv2d", "padding", _conv_padding),
    ("conv3d", "padding", _conv_padding),
    ("_slow_conv2d_forward", "default", _slow_convolution),
    ("thnn_conv2d", "default", _slow_convolution),
    ("slow_conv3d", "default", _slow_convolution),
    ("slow_conv3d_forward", "default", _slow_convolution),
    ("slow_conv_dilated2d", "default", _slow_convolution),
    ("slow_conv_dilated3d", "default", _slow_convolution),
    ("slow_conv_transpose2d", "default", _slow_transposed_convolution),
    ("slow_conv_transpose3d", "default", _slow_transposed_convolution),
    ("conv_tbc", "default", _conv_tbc),
)

_FORWARD_PYTORCH_DECOMP_TARGETS = (
    ("replication_pad1d", ("default", "out")),
    ("upsample_nearest1d", ("default", "vec", "out")),
    ("upsample_nearest2d", ("default", "out")),
    ("upsample_nearest3d", ("default", "vec", "out")),
    ("_upsample_nearest_exact1d", ("default", "vec", "out")),
    ("_upsample_nearest_exact2d", ("default", "vec", "out")),
    ("_upsample_nearest_exact3d", ("default", "vec", "out")),
    ("upsample_linear1d", ("default", "out")),
    ("upsample_bilinear2d", ("default", "out")),
    ("upsample_bicubic2d", ("default", "vec", "out")),
    ("upsample_trilinear3d", ("vec", "out")),
)

_NATIVE_OVERRIDDEN_INDUCTOR_TARGETS = (
    ("adaptive_max_pool2d", ("default", "out")),
    ("adaptive_max_pool3d", ("default", "out")),
    ("adaptive_max_pool2d_backward", ("default", "grad_input")),
    ("adaptive_max_pool3d_backward", ("default", "grad_input")),
    ("fractional_max_pool2d_backward", ("default", "grad_input")),
    ("fractional_max_pool3d_backward", ("default", "grad_input")),
    ("max_pool2d_with_indices_backward", ("default", "grad_input")),
    ("max_pool3d_with_indices_backward", ("default", "grad_input")),
    ("reflection_pad1d_backward", ("default", "grad_input")),
    ("reflection_pad2d_backward", ("default", "grad_input")),
    ("reflection_pad3d_backward", ("default", "grad_input")),
    ("replication_pad1d_backward", ("default", "grad_input")),
    ("replication_pad2d_backward", ("default", "grad_input")),
    ("replication_pad3d_backward", ("default", "grad_input")),
    ("_convolution", ("default", "deprecated")),
    ("_convolution_mode", ("default",)),
    ("conv1d", ("padding",)),
    ("conv2d", ("padding",)),
    ("conv3d", ("padding",)),
)


def _lookup_overload(name: str, overload: str):
    packet = getattr(torch.ops.aten, name, None)
    return getattr(packet, overload, None) if packet is not None else None


def _wrap_stock_grid_sampler_2d(stock_fn):
    def _wrapped(
        a,
        grid,
        interpolation_mode=0,
        padding_mode=0,
        align_corners=False,
        *args,
        **kwargs,
    ):
        if (
            interpolation_mode != 0
            or padding_mode != 0
            or 0 in a.shape
            or 0 in grid.shape
            or a.dtype in (torch.float16, torch.bfloat16)
        ):
            return NotImplemented
        return stock_fn(
            a,
            grid,
            interpolation_mode,
            padding_mode,
            align_corners,
            *args,
            **kwargs,
        )

    return _wrapped


def spatial_decompositions() -> dict:
    table = {}
    targets = []
    for name, overloads in _FORWARD_PYTORCH_DECOMP_TARGETS:
        for ov in overloads:
            op = _lookup_overload(name, ov)
            if op is not None:
                targets.append(op)
    if targets:
        table.update(get_decompositions(targets))
    with contextlib.suppress(Exception):
        from torch._inductor.decomposition import decompositions as ind

        lin_vec = _lookup_overload("upsample_linear1d", "vec")
        if lin_vec is not None and lin_vec in ind:
            table[lin_vec] = ind[lin_vec]
    for name, overload, fn in _CONVOLUTION_DECOMPOSITIONS:
        op = _lookup_overload(name, overload)
        if op is not None:
            table[op] = fn
    return table


def merge_spatial_decompositions(overrides: dict | None) -> dict:
    table = spatial_decompositions()
    if not overrides:
        return table
    upstream = {}
    with contextlib.suppress(Exception):
        from torch._inductor.decomposition import decompositions as ind

        upstream = ind
    stripped = {}
    for name, overloads in _NATIVE_OVERRIDDEN_INDUCTOR_TARGETS:
        for ov in overloads:
            op = _lookup_overload(name, ov)
            if op is not None and op in upstream:
                stripped[op] = upstream[op]
    gs_wrapped = {}
    for ov in ("default", "out"):
        op = _lookup_overload("grid_sampler_2d", ov)
        if (
            op is not None
            and op in upstream
            and overrides.get(op) is upstream[op]
        ):
            gs_wrapped[op] = _wrap_stock_grid_sampler_2d(upstream[op])
    for target, fn in overrides.items():
        if target in gs_wrapped:
            table[target] = gs_wrapped[target]
        elif target in stripped and fn is stripped[target]:
            continue
        else:
            table[target] = fn
    return table
