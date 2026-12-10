# ===- foreach_decompositions.py ----------------------------------------------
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
# Foreach and alias-preserving out decompositions for the Buddy frontend.
#
# ===---------------------------------------------------------------------------

import copy

import torch

from .foreach_reductions import foreach_powsum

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
    # Legacy foreach names delegate to the same slow kernels as clamp_min/max.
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


def _match_tensor_lists(first, *others):
    _check_tensors(first)
    for other in others:
        _check_tensors(other)
        _check_length(first, other)


def _unary(op):
    def decompose(self):
        _check_tensors(self)
        return [op(tensor) for tensor in self]

    return decompose


def _binary_list(op):
    def decompose(self, other, **kwargs):
        _match_tensor_lists(self, other)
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


def _validate_packed_scalars(self, scalars):
    if not isinstance(scalars, torch.Tensor):
        raise TypeError("Expected packed scalar Tensor")
    if scalars.dim() != 1:
        raise RuntimeError(
            f"Expected packed scalar Tensor to be of dimension 1. "
            f"Got {scalars.dim()} instead."
        )
    if scalars.numel() != len(self):
        raise RuntimeError(
            f"Expected length of scalars to match input of length "
            f"{len(self)} but got {scalars.numel()} instead."
        )


def _opmath_dtype(dtype: torch.dtype) -> torch.dtype:
    if dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    return dtype


def _extract_packed_scalar(scalars: torch.Tensor, index: int, work_dtype):
    raw = scalars[index]
    if work_dtype.is_complex:
        return raw.to(torch.complex128).to(work_dtype)
    if work_dtype.is_floating_point:
        return raw.to(torch.float64).to(work_dtype)
    return raw.to(torch.int64).to(work_dtype)


def foreach_addcmul_tensor(self, tensor1, tensor2, scalars):
    _match_tensor_lists(self, tensor1, tensor2)
    _validate_packed_scalars(self, scalars)
    results = []
    for index, (base, lhs, rhs) in enumerate(zip(self, tensor1, tensor2)):
        out_dtype = torch.promote_types(
            base.dtype, torch.promote_types(lhs.dtype, rhs.dtype)
        )
        work_dtype = _opmath_dtype(out_dtype)
        scale = _extract_packed_scalar(scalars, index, work_dtype)
        term = lhs.to(work_dtype) * rhs.to(work_dtype) * scale
        results.append((base.to(work_dtype) + term).to(out_dtype))
    return results


def foreach_addcdiv_tensor(self, tensor1, tensor2, scalars):
    _match_tensor_lists(self, tensor1, tensor2)
    _validate_packed_scalars(self, scalars)
    results = []
    for index, (base, lhs, rhs) in enumerate(zip(self, tensor1, tensor2)):
        out_dtype = torch.promote_types(
            base.dtype, torch.promote_types(lhs.dtype, rhs.dtype)
        )
        work_dtype = _opmath_dtype(out_dtype)
        scale = _extract_packed_scalar(scalars, index, work_dtype)
        term = (lhs.to(work_dtype) / rhs.to(work_dtype)) * scale
        results.append((base.to(work_dtype) + term).to(out_dtype))
    return results


def _make_inplace_pointwise_tensor(functional_fn):
    def _inplace(self, tensor1, tensor2, scalars):
        for dst, src in zip(
            self, functional_fn(self, tensor1, tensor2, scalars)
        ):
            dst.copy_(src)
        return None

    return _inplace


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


def _lift_out(self, *, out):
    return out.copy_(self)


def _register_overload(decompositions, name, overload, function):
    packet = getattr(torch.ops.aten, name, None)
    target = getattr(packet, overload, None) if packet is not None else None
    if target is not None:
        decompositions[target] = function


def foreach_decompositions():
    """Return functional foreach decompositions for AOTAutograd."""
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
    for name, tensor_fn in (
        ("addcmul", foreach_addcmul_tensor),
        ("addcdiv", foreach_addcdiv_tensor),
    ):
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
        _register_overload(
            decompositions, "_foreach_" + name, "Tensor", tensor_fn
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
    return decompositions


def prepare_pre_aot_foreach_graph(gm):
    """Rewrite ops whose upstream C++ dispatch rejects Meta inputs pre-AOT."""
    pre_aot_rewrites = {}
    for name, functional_fn in (
        ("_foreach_addcmul_", foreach_addcmul_tensor),
        ("_foreach_addcdiv_", foreach_addcdiv_tensor),
    ):
        packet = getattr(torch.ops.aten, name, None)
        target = getattr(packet, "Tensor", None) if packet is not None else None
        if target is not None:
            pre_aot_rewrites[target] = _make_inplace_pointwise_tensor(
                functional_fn
            )
    lift_packet = getattr(torch.ops.aten, "lift", None)
    lift_out_target = (
        getattr(lift_packet, "out", None) if lift_packet is not None else None
    )
    if lift_out_target is not None:
        pre_aot_rewrites[lift_out_target] = _lift_out

    replacements = {
        node.name: pre_aot_rewrites[node.target]
        for node in gm.graph.nodes
        if node.op == "call_function" and node.target in pre_aot_rewrites
    }
    if not replacements:
        return gm
    graph = copy.deepcopy(gm.graph)
    for node in graph.nodes:
        if node.name in replacements:
            node.target = replacements[node.name]
    return torch.fx.GraphModule(gm, graph)
