# ===- histogram_decompositions.py --------------------------------------------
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
# Explicit ATen CPU histogram decompositions with runtime edges and weights.
#
# ===---------------------------------------------------------------------------

from __future__ import annotations

import copy
import math

import torch


@torch.library.custom_op("buddy::histogram_linspace", mutates_args=())
def _histogram_linspace(
    left: torch.Tensor, right: torch.Tensor, bins: int
) -> torch.Tensor:
    return torch.ops.aten.linspace.Tensor_Tensor(
        left, right, bins + 1, dtype=left.dtype, device=left.device
    )


@_histogram_linspace.register_fake
def _histogram_linspace_fake(left, right, bins):
    if left.ndim != 0 or right.ndim != 0 or left.dtype != right.dtype:
        raise ValueError("histogram endpoints must be matching scalar tensors")
    if type(bins) is not int or bins <= 0:
        raise ValueError("histogram needs a positive static bin count")
    return left.new_empty((bins + 1,))


def _matrix(source):
    if source.dim() < 2 or source.shape[-1] <= 0:
        raise NotImplementedError("histogramdd requires at least one dimension")
    if source.dtype not in (torch.float32, torch.float64):
        raise NotImplementedError(
            "histogram requires a float32/float64 CPU tensor"
        )
    if source.device.type != "cpu":
        raise NotImplementedError("the histogram decomposition is for CPU")
    return source.reshape(-1, source.shape[-1])


def _regular_edges(matrix, bins, limits):
    dimensions = matrix.shape[1]
    bins = tuple(bins)
    if len(bins) != dimensions or any(
        type(n) is not int or n <= 0 for n in bins
    ):
        raise ValueError(
            "histogramdd needs one positive bin count per dimension"
        )
    if limits is not None and len(limits) != 2 * dimensions:
        raise ValueError("histogramdd range needs two endpoints per dimension")
    edges = []
    for axis, count in enumerate(bins):
        if limits is None and matrix.shape[0] != 0:
            column = matrix[:, axis]
            left = torch.amin(column).to(torch.float64)
            right = torch.amax(column).to(torch.float64)
            finite = torch.isfinite(left) & torch.isfinite(right)
            torch.ops.aten._assert_async.msg(finite, _RANGE_ERROR)
            equal = left == right
            left = torch.where(equal, left - 0.5, left)
            right = torch.where(equal, right + 0.5, right)
        else:
            lower, upper = (
                (0.0, 1.0)
                if limits is None
                else limits[2 * axis : 2 * axis + 2]
            )
            if not (
                math.isfinite(lower) and math.isfinite(upper) and lower <= upper
            ):
                raise ValueError("histogramdd requires an ordered finite range")
            if lower == upper:
                lower -= 0.5
                upper += 0.5
            left = matrix.new_full((), lower)
            right = matrix.new_full((), upper)
        edges.append(
            _histogram_linspace(
                left.to(matrix.dtype), right.to(matrix.dtype), count
            )
        )
    return edges


def _histogram(matrix, edges, weights, density):
    if len(edges) != matrix.shape[-1]:
        raise ValueError("histogramdd needs one edge sequence per dimension")
    if any(
        edge.ndim != 1
        or edge.numel() < 2
        or edge.dtype != matrix.dtype
        or edge.device != matrix.device
        for edge in edges
    ):
        raise ValueError(
            "histogram requires matching 1D bin edges with two or more entries"
        )
    if weights is not None and (
        weights.dtype != matrix.dtype
        or weights.device != matrix.device
        or weights.numel() != matrix.shape[0]
    ):
        raise ValueError(
            "histogram weights must match the type and sample count"
        )
    counts = tuple(edge.numel() - 1 for edge in edges)
    total_bins = math.prod(counts)
    if matrix.shape[0] == 0:
        hist = matrix.new_zeros(counts)
    else:
        indices = None
        valid = None
        for axis, (edge, count) in enumerate(zip(edges, counts)):
            column = matrix[:, axis].contiguous()
            edge = edge.contiguous()
            included = (column >= edge[0]) & (column <= edge[-1])
            right = torch.ops.aten.searchsorted.Tensor(edge, column, right=True)
            position = torch.clamp(right - 1, 0, count - 1)
            indices = (
                position if indices is None else indices * count + position
            )
            valid = included if valid is None else valid & included
        # Discard out-of-range samples in a separate bin. This also excludes
        # their weights from the density sum and keeps real bin additions ordered.
        index = torch.where(valid, indices, total_bins)
        values = (
            matrix.new_ones(matrix.shape[0])
            if weights is None
            else weights.reshape(-1)
        )
        all_bins = matrix.new_zeros(total_bins + 1).scatter_add(
            0, index, values
        )
        hist = all_bins[:total_bins].reshape(counts)
    if density:
        hist = hist / hist.sum()
        for axis, (edge, count) in enumerate(zip(edges, counts)):
            width = edge[1:] - edge[:-1]
            shape = [1] * len(counts)
            shape[axis] = count
            hist = hist / width.reshape(shape)
    return hist


def _weight_for_nd(source, weight):
    if weight is not None and (
        tuple(weight.shape) != tuple(source.shape[:-1])
        and not (weight.dim() == 0 and tuple(source.shape[:-1]) == (1,))
    ):
        raise ValueError("histogramdd weights must match all sample dimensions")
    return weight


def histogram_tensor(self, bins, *, weight=None, density=False):
    matrix = _matrix(self.reshape(-1, 1))
    result = _histogram(matrix, (bins,), weight, density)
    return result, bins.clone(memory_format=torch.contiguous_format)


def histogram_count(self, bins=100, *, range=None, weight=None, density=False):
    matrix = _matrix(self.reshape(-1, 1))
    edges = _regular_edges(matrix, (bins,), range)
    return _histogram(matrix, edges, weight, density), edges[0]


def histogramdd_edges(self, bins, *, range=None, weight=None, density=False):
    return _regular_edges(_matrix(self), bins, range)


def histogramdd_from_counts(
    self, bins, *, range=None, weight=None, density=False
):
    hist, _ = histogramdd_counts(self, bins, range, weight, density)
    return hist


def histogramdd_from_edges(self, bins, *, weight=None, density=False):
    return _histogram(
        _matrix(self), bins, _weight_for_nd(self, weight), density
    )


def histogramdd_counts(self, bins, range=None, weight=None, density=False):
    matrix = _matrix(self)
    edges = _regular_edges(matrix, bins, range)
    return _histogram(
        matrix, edges, _weight_for_nd(self, weight), density
    ), edges


def histogramdd_count(self, bins, range=None, weight=None, density=False):
    return histogramdd_counts(
        self, (bins,) * self.shape[-1], range, weight, density
    )


def histogramdd_tensors(self, bins, range=None, weight=None, density=False):
    hist = histogramdd_from_edges(self, bins, weight=weight, density=density)
    return hist, list(bins)


def _lookup_overload(name: str, overload: str):
    packet = getattr(torch.ops.aten, name, None)
    return getattr(packet, overload, None) if packet is not None else None


HISTOGRAM_DECOMPOSITIONS = {
    op: fn
    for name, overload, fn in (
        ("histogram", "bins_tensor", histogram_tensor),
        ("histogram", "bin_ct", histogram_count),
        ("_histogramdd_bin_edges", "default", histogramdd_edges),
        ("_histogramdd_from_bin_cts", "default", histogramdd_from_counts),
        ("_histogramdd_from_bin_tensors", "default", histogramdd_from_edges),
        ("histogramdd", "default", histogramdd_counts),
        ("histogramdd", "int_bins", histogramdd_count),
        ("histogramdd", "TensorList_bins", histogramdd_tensors),
    )
    if (op := _lookup_overload(name, overload)) is not None
}


_RANGE_ERROR = "torch.histogramdd: inferred range is not finite"
_RANGE_OVERLOADS = {
    op: (func_op, param_idx)
    for (name, ov), (fname, fov), param_idx in (
        (("histogram", "bin_ct"), ("histogram", "bin_ct"), None),
        (("histogram", "bin_ct_out"), ("histogram", "bin_ct"), None),
        (
            ("_histogramdd_bin_edges", "default"),
            ("_histogramdd_bin_edges", "default"),
            None,
        ),
        (
            ("_histogramdd_bin_edges", "out"),
            ("_histogramdd_bin_edges", "default"),
            None,
        ),
        (
            ("_histogramdd_from_bin_cts", "default"),
            ("_histogramdd_from_bin_cts", "default"),
            None,
        ),
        (
            ("_histogramdd_from_bin_cts", "out"),
            ("_histogramdd_from_bin_cts", "default"),
            None,
        ),
        (("histogramdd", "default"), ("histogramdd", "default"), 2),
        (("histogramdd", "int_bins"), ("histogramdd", "int_bins"), 2),
    )
    if (op := _lookup_overload(name, ov)) is not None
    and (func_op := _lookup_overload(fname, fov)) is not None
}


def _inferred_range_source(node, range_index):
    given_range = node.kwargs.get("range")
    if (
        given_range is None
        and range_index is not None
        and len(node.args) > range_index
    ):
        given_range = node.args[range_index]
    if given_range is not None:
        return None
    source = node.args[0] if node.args else node.kwargs.get("self")
    if not isinstance(source, torch.fx.Node):
        return None
    example = source.meta.get("example_value", source.meta.get("val"))
    if (
        isinstance(example, torch.Tensor)
        and example.device.type == "cpu"
        and example.dtype in (torch.float32, torch.float64)
        and not any(type(dim) is int and dim == 0 for dim in example.shape)
    ):
        return source, example
    return None


def prepare_histogram_assertions(graph_module, decompositions):
    """Place range validation ahead of AOT's delayed mutation writeback."""
    guarded = set()
    for node in graph_module.graph.nodes:
        if node.op != "call_function" or node.target not in _RANGE_OVERLOADS:
            continue
        functional, parameter = _RANGE_OVERLOADS[node.target]
        if (
            decompositions.get(functional)
            is HISTOGRAM_DECOMPOSITIONS.get(functional)
            and _inferred_range_source(node, parameter) is not None
        ):
            guarded.add(node.name)
    if not guarded:
        return graph_module

    graph = copy.deepcopy(graph_module.graph)
    aten = torch.ops.aten
    for node in list(graph.nodes):
        if node.name not in guarded:
            continue
        source, example = _inferred_range_source(
            node, _RANGE_OVERLOADS[node.target][1]
        )
        with graph.inserting_before(node):
            finite = graph.call_function(aten.isfinite.default, (source,))
            condition = graph.call_function(aten.all.default, (finite,))
            condition.meta["example_value"] = example.new_empty(
                (), dtype=torch.bool
            )
            graph.call_function(
                aten._assert_async.msg, (condition, _RANGE_ERROR)
            )
    return torch.fx.GraphModule(graph_module, graph)
