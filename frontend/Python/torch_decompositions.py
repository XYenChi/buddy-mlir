"""Small ATen decompositions for the Buddy frontend.

Match ATen's CPU slow path: validate list cardinality, then invoke the
corresponding tensor operation. Its dtype promotion and alpha checks stay
with ATen. The decomposition table is private to each Buddy compiler.
"""

from __future__ import annotations

import math

import torch

from .amp_decompositions import amp_decompositions
from .fake_quant_decompositions import FAKE_QUANT_DECOMPOSITIONS
from .foreach_reductions import foreach_powsum, linalg_powsum
from .histogram_decompositions import HISTOGRAM_DECOMPOSITIONS
from .kaiser_decompositions import kaiser_decompositions
from .legacy_decompositions import LEGACY_DECOMPOSITIONS
from .optimizer_decompositions import optimizer_decompositions
from .range_decompositions import LOGSPACE_DECOMPOSITIONS

_UNARY = (
    "abs",
    "neg",
    "exp",
    "log",
    "sqrt",
    "rsqrt",
    "reciprocal",
    "sigmoid",
    "tanh",
    "ceil",
    "floor",
    "round",
    "trunc",
    "sign",
    "acos",
    "asin",
    "atan",
    "cos",
    "cosh",
    "erf",
    "erfc",
    "expm1",
    "frac",
    "lgamma",
    "log10",
    "log1p",
    "log2",
    "sin",
    "sinh",
    "tan",
)
_BINARY = {
    "add": torch.add,
    "sub": torch.sub,
    "mul": torch.mul,
    "div": torch.div,
    "clamp_min": torch.clamp_min,
    "clamp_max": torch.clamp_max,
    # The legacy foreach names use the same slow kernels as clamp_min/max.
    "maximum": torch.clamp_min,
    "minimum": torch.clamp_max,
}


def _check_tensors(tensors):
    if not isinstance(tensors, (list, tuple)):
        raise TypeError("Expected a tensor list")
    if not tensors:
        raise RuntimeError("Tensor list must have at least one tensor.")
    if not all(isinstance(tensor, torch.Tensor) for tensor in tensors):
        raise TypeError("Expected a tensor list")


def _check_length(tensors, other):
    if len(tensors) != len(other):
        raise RuntimeError("Tensor lists must have the same number of elements")


def _unary(op):
    def decompose(self):
        _check_tensors(self)
        return [op(tensor) for tensor in self]

    return decompose


def _binary_list(op):
    def decompose(self, other, **kwargs):
        _check_tensors(self)
        _check_tensors(other)
        _check_length(self, other)
        return [op(left, right, **kwargs) for left, right in zip(self, other)]

    return decompose


def _binary_scalar(op):
    def decompose(self, scalar):
        _check_tensors(self)
        return [op(tensor, scalar) for tensor in self]

    return decompose


def _binary_scalar_list(op):
    def decompose(self, scalars):
        _check_tensors(self)
        _check_length(self, scalars)
        return [op(tensor, scalar) for tensor, scalar in zip(self, scalars)]

    return decompose


def _binary_tensor(op):
    def decompose(self, other, **kwargs):
        _check_tensors(self)
        if other.dim() != 0:
            raise RuntimeError("expected a rank-zero scalar tensor")
        return [op(tensor, other, **kwargs) for tensor in self]

    return decompose


def _foreach_pow(self, exponent):
    _check_tensors(self)
    if isinstance(exponent, (tuple, list)):
        _check_length(self, exponent)
        return [
            torch.pow(tensor, power) for tensor, power in zip(self, exponent)
        ]
    return [torch.pow(tensor, exponent) for tensor in self]


def _foreach_scalar_pow(self, exponent):
    _check_tensors(exponent)
    return [torch.pow(self, power) for power in exponent]


def _match_tensor_lists(first, *others):
    _check_tensors(first)
    for other in others:
        _check_tensors(other)
        _check_length(first, other)


def _pointwise_scalar(op):
    def decompose(self, tensor1, tensor2, value=1):
        _match_tensor_lists(self, tensor1, tensor2)
        return [
            op(base, lhs, rhs, value=value)
            for base, lhs, rhs in zip(self, tensor1, tensor2)
        ]

    return decompose


def _pointwise_scalar_list(op):
    def decompose(self, tensor1, tensor2, scalars):
        _match_tensor_lists(self, tensor1, tensor2)
        _check_length(self, scalars)
        return [
            op(base, lhs, rhs, value=value)
            for base, lhs, rhs, value in zip(self, tensor1, tensor2, scalars)
        ]

    return decompose


def _foreach_lerp_list(self, tensors1, weights):
    _match_tensor_lists(self, tensors1, weights)
    return [torch.lerp(a, b, w) for a, b, w in zip(self, tensors1, weights)]


def _foreach_lerp_scalar(self, tensors1, weight):
    _match_tensor_lists(self, tensors1)
    if isinstance(weight, (list, tuple)):
        _check_length(self, weight)
        return [torch.lerp(a, b, w) for a, b, w in zip(self, tensors1, weight)]
    return [torch.lerp(a, b, weight) for a, b in zip(self, tensors1)]


def _foreach_clone(self, *, memory_format=None):
    _check_tensors(self)
    return [torch.clone(tensor, memory_format=memory_format) for tensor in self]


def _foreach_copy(self, src, non_blocking=False):
    _match_tensor_lists(self, src)
    return [
        torch.ops.aten.copy.default(dst, source, non_blocking=non_blocking)
        for dst, source in zip(self, src)
    ]


def _foreach_mm(self, mat2):
    _match_tensor_lists(self, mat2)
    return [torch.mm(left, right) for left, right in zip(self, mat2)]


def _foreach_norm(self, ord=2, dtype=None):
    _check_tensors(self)
    return [
        torch.linalg.vector_norm(tensor, ord, dtype=dtype) for tensor in self
    ]


def _register_overload(decompositions, name, overload, function):
    packet = getattr(torch.ops.aten, name, None)
    target = getattr(packet, overload, None)
    if target is not None:
        decompositions[target] = function


def foreach_decompositions(overrides=None):
    """Return backend defaults without mutating the caller or Torch tables.

    Explicit caller entries take precedence. In-place variants are handled by
    AOTAutograd functionalization; only functional overloads are registered.
    """
    decompositions = {}
    for name in _UNARY:
        _register_overload(
            decompositions,
            "_foreach_" + name,
            "default",
            _unary(getattr(torch, name)),
        )
    for name, op in _BINARY.items():
        for overload, factory in (
            ("List", _binary_list),
            ("Scalar", _binary_scalar),
            ("ScalarList", _binary_scalar_list),
        ):
            _register_overload(
                decompositions, "_foreach_" + name, overload, factory(op)
            )
    for name in ("add", "mul", "div"):
        _register_overload(
            decompositions,
            "_foreach_" + name,
            "Tensor",
            _binary_tensor(_BINARY[name]),
        )
    for name in ("addcmul", "addcdiv"):
        op = getattr(torch, name)
        _register_overload(
            decompositions, "_foreach_" + name, "Scalar", _pointwise_scalar(op)
        )
        _register_overload(
            decompositions,
            "_foreach_" + name,
            "ScalarList",
            _pointwise_scalar_list(op),
        )
    for name, overload, function in (
        ("pow", "List", _foreach_pow),
        ("pow", "Scalar", _foreach_pow),
        ("pow", "ScalarList", _foreach_pow),
        ("pow", "ScalarAndTensor", _foreach_scalar_pow),
        ("lerp", "List", _foreach_lerp_list),
        ("lerp", "Scalar", _foreach_lerp_scalar),
        ("lerp", "ScalarList", _foreach_lerp_scalar),
        ("clone", "default", _foreach_clone),
        ("copy", "default", _foreach_copy),
        ("zero", "default", _unary(torch.ops.aten.zero.default)),
        ("max", "default", _unary(torch.max)),
        ("norm", "Scalar", _foreach_norm),
        ("mm", "default", _foreach_mm),
        ("powsum", "Scalar", foreach_powsum),
    ):
        _register_overload(
            decompositions, "_foreach_" + name, overload, function
        )
    if overrides is not None:
        decompositions.update(overrides)
    return decompositions


def _window_arguments(name, window_length, dtype, layout, device, pin_memory):
    # Match native/TensorFactories.cpp before handling the length-zero/one
    # cases: integral dtypes and sparse COO are invalid even for empty windows.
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
    # arithmetic. A Python scalar in an out-of-place op instead keeps its
    # opmath precision. Preserve the native rounding at each operation.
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


def window_decompositions(overrides=None):
    """Functional window factories; AOT functionalization handles out variants.

    Preserve native operation order and dtype rather than computing the window
    in Python. Explicit caller decompositions take precedence.
    """
    decompositions = {}
    for name, function, overloads in (
        ("bartlett_window", _bartlett_window, ("default", "periodic")),
        ("blackman_window", _blackman_window, ("default", "periodic")),
        (
            "hamming_window",
            _hamming_window,
            ("default", "periodic", "periodic_alpha", "periodic_alpha_beta"),
        ),
    ):
        packet = getattr(torch.ops.aten, name, None)
        for overload in overloads:
            target = getattr(packet, overload, None)
            if target is not None:
                decompositions[target] = function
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
    # The fused native kernel clamps to the largest value of self's dtype.
    # Its integral arithmetic first converts to the promoted result dtype.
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
    # The eager CPU scalar is a wrapped number, so rank and dtype promotion
    # match ordinary binary operations on a tensor and a Python scalar.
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
    # A NaN right operand takes priority over the zero left operand.
    finite_or_zero = torch.where(left == 0, torch.zeros_like(product), product)
    return torch.where(torch.isnan(right), right, finite_or_zero).to(
        result_dtype
    )


def default_decompositions(overrides=None):
    """Return Buddy defaults with caller entries taking precedence."""
    decompositions = foreach_decompositions()
    decompositions.update(amp_decompositions())
    decompositions.update(optimizer_decompositions())
    decompositions.update(window_decompositions())
    decompositions.update(kaiser_decompositions())
    decompositions.update(LOGSPACE_DECOMPOSITIONS)
    decompositions.update(HISTOGRAM_DECOMPOSITIONS)
    for name, overload, decompose in (
        ("linalg__powsum", "default", linalg_powsum),
        ("_add_relu", "Tensor", _add_relu),
        ("_add_relu", "Scalar", _add_relu),
        ("_aminmax", "default", _aminmax),
        ("_aminmax", "dim", _aminmax),
        ("searchsorted", "Scalar", _searchsorted_scalar),
        ("searchsorted", "Scalar_out", _searchsorted_scalar_out),
        ("bucketize", "Scalar", _bucketize_scalar),
        ("select_copy", "int", _select_copy),
        ("slice_copy", "Tensor", _slice_copy),
        ("detach_copy", "default", _detach_copy),
        ("special_xlog1py", "default", _special_xlog1py),
        ("special_xlog1py", "self_scalar", _special_xlog1py),
        ("special_xlog1py", "other_scalar", _special_xlog1py),
    ):
        _register_overload(decompositions, name, overload, decompose)
    for name, overload, decompose in (
        *LEGACY_DECOMPOSITIONS,
        *FAKE_QUANT_DECOMPOSITIONS,
    ):
        _register_overload(decompositions, name, overload, decompose)
    if overrides is not None:
        # Torch's built-in eye decomposition narrows the coordinates to an
        # unsigned iota whose eager CPU kernel can be missing. Keep Buddy's
        # wide coordinates for that implementation, and honor caller entries.
        from torch._inductor import decomposition as inductor_decomposition

        torch_refs = getattr(torch, "_refs", None)
        reference_eye = getattr(torch_refs, "eye", None)
        # Keep Buddy's native embedding lowering and explicit padding
        # arithmetic when the override is PyTorch's stock implementation.
        upstream = inductor_decomposition.decompositions
        native_defaults = (
            torch.ops.aten.searchsorted.Scalar,
            torch.ops.aten.searchsorted.Scalar_out,
            torch.ops.aten.bucketize.Scalar,
            *LOGSPACE_DECOMPOSITIONS,
            *HISTOGRAM_DECOMPOSITIONS,
            torch.ops.aten.adaptive_max_pool2d_backward.default,
            torch.ops.aten.adaptive_max_pool2d_backward.grad_input,
            torch.ops.aten.adaptive_max_pool3d_backward.default,
            torch.ops.aten.adaptive_max_pool3d_backward.grad_input,
            torch.ops.aten.fractional_max_pool2d_backward.default,
            torch.ops.aten.fractional_max_pool2d_backward.grad_input,
            torch.ops.aten.fractional_max_pool3d_backward.default,
            torch.ops.aten.fractional_max_pool3d_backward.grad_input,
            torch.ops.aten.max_pool3d_with_indices_backward.default,
            torch.ops.aten.max_pool3d_with_indices_backward.grad_input,
            torch.ops.aten.reflection_pad1d_backward.default,
            torch.ops.aten.reflection_pad1d_backward.grad_input,
            torch.ops.aten.reflection_pad2d_backward.default,
            torch.ops.aten.reflection_pad2d_backward.grad_input,
            torch.ops.aten.reflection_pad3d_backward.default,
            torch.ops.aten.reflection_pad3d_backward.grad_input,
            torch.ops.aten.replication_pad1d_backward.default,
            torch.ops.aten.replication_pad1d_backward.grad_input,
            torch.ops.aten.replication_pad2d_backward.default,
            torch.ops.aten.replication_pad2d_backward.grad_input,
            torch.ops.aten.replication_pad3d_backward.default,
            torch.ops.aten.replication_pad3d_backward.grad_input,
            torch.ops.aten.embedding_dense_backward.default,
            torch.ops.aten._convolution_mode.default,
            torch.ops.aten.conv1d.padding,
            torch.ops.aten.conv2d.padding,
            torch.ops.aten.conv3d.padding,
        )
        replaced_defaults = {
            target: upstream.get(target) for target in native_defaults
        }
        replaced_defaults.update(
            {
                torch.ops.aten.eye.default: reference_eye,
                torch.ops.aten.eye.m: reference_eye,
            }
        )
        decompositions.update(
            (target, function)
            for target, function in overrides.items()
            if function is not replaced_defaults.get(target)
        )
    return decompositions
