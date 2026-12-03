"""CPU decompositions for legacy ATen overloads."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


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
    # These flags govern the CUDA selection path. Use the canonical CPU
    # convolution's shape, dtype and group checks with the same operands.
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

    # Expand the spatial axes by inserting zeros between input coordinates.
    # Correlating with the reversed kernel gives the transposed convolution.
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
    # Mapping TBC to NCHW with a singleton height retains the TBC
    # correlation order and uses the existing convolution kernel.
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
    ("_convolution", "default", _convolution),
    ("_convolution_mode", "default", _convolution_mode),
    ("conv1d", "padding", _conv_padding),
    ("conv2d", "padding", _conv_padding),
    ("conv3d", "padding", _conv_padding),
    ("_convolution", "deprecated", _convolution),
    ("_slow_conv2d_forward", "default", _slow_convolution),
    ("thnn_conv2d", "default", _slow_convolution),
    ("slow_conv3d", "default", _slow_convolution),
    ("slow_conv3d_forward", "default", _slow_convolution),
    ("slow_conv_dilated2d", "default", _slow_convolution),
    ("slow_conv_dilated3d", "default", _slow_convolution),
    ("slow_conv_transpose2d", "default", _slow_transposed_convolution),
    ("slow_conv_transpose3d", "default", _slow_transposed_convolution),
    ("conv_tbc", "default", _conv_tbc),
    ("fft_fftfreq", "default", _fft_fftfreq),
    ("fft_rfftfreq", "default", _fft_rfftfreq),
    ("_masked_softmax", "default", _masked_softmax),
    ("_masked_softmax_backward", "default", _masked_softmax_backward),
    ("glu_jvp", "default", _glu_jvp),
)
