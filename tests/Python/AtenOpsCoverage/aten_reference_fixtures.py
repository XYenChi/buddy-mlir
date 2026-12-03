"""Deterministic CPU examples for shape-constrained ATen schemas.

These are small reference inputs, not operator implementations. Convolution
shapes follow the existing batch_001 _conv2d_base fixture; pooling uses the
N,C,spatial convention in sample_inputs_adaptive_avg_pool1d/2d/3d
from PyTorch's torch/testing/_internal/common_methods_invocations.py. The caller
still executes the exact requested ATen overload and validates its result.
No OpInfo test dependencies or runtime randomness are required.
"""

from __future__ import annotations

import re
from typing import Any

import torch
from distance_reference_fixtures import distance_fixture

Args = tuple[Any, ...]
Kwargs = dict[str, Any]


def _tensor(shape: tuple[int, ...], *, offset: float = 0.0) -> torch.Tensor:
    count = 1
    for size in shape:
        count *= size
    return (
        torch.arange(count, dtype=torch.get_default_dtype()).reshape(shape)
        + offset
    ) / 16


def _bind(schema, values: dict[str, Any]) -> tuple[Args, Kwargs] | None:
    args, kwargs = [], {}
    for argument in schema.arguments:
        if argument.name in values:
            value = values[argument.name]
        elif argument.has_default_value():
            value = argument.default_value
        else:
            return None
        if argument.kwarg_only:
            kwargs[argument.name] = value
        else:
            args.append(value)
    return tuple(args), kwargs


_HISTOGRAM_FIXTURE_NAMES = frozenset(
    (
        "histogram.bins_tensor",
        "histogram.bin_ct",
        "_histogramdd_bin_edges.default",
        "_histogramdd_from_bin_cts.default",
        "_histogramdd_from_bin_tensors.default",
        "histogramdd.default",
        "histogramdd.int_bins",
        "histogramdd.TensorList_bins",
    )
)


def _histogram_fixture(name, schema):
    dtype = torch.get_default_dtype()
    samples = torch.tensor([-2, -1, -0.5, 0, 0.5, 1, 2, 3], dtype=dtype)
    weight = torch.tensor([1, 2, 0.5, 0, 1.5, 2.5, 3, 4], dtype=dtype)
    first = torch.tensor([-1, 0.5, 1.5, 2], dtype=dtype)
    second = torch.tensor([-2, -0.5, 1, 1.5, 3], dtype=dtype)
    if name.startswith("histogram."):
        return _bind(
            schema,
            {
                "self": samples,
                "bins": first if name.endswith("bins_tensor") else 6,
                "weight": weight,
            },
        )
    if name == "histogramdd.int_bins":
        bins = 4
    elif name.endswith(("_bin_tensors.default", ".TensorList_bins")):
        bins = [first, second]
    else:
        bins = [3, 4]
    return _bind(
        schema,
        {
            "self": torch.stack((samples, samples.flip(0)), dim=1),
            "bins": bins,
            "weight": weight,
        },
    )


_PHILOX_KEY_FIXTURES = {
    "_philox_key_split.default",
    "_philox_key_fold_in.default",
    "_philox_key_fold_in.Tensor",
}
_PHILOX_UNIFORM_FIXTURES = {
    "_philox_uniform.default",
    "_philox_uniform_.default",
    "_philox_uniform.Tensor",
    "_philox_uniform_.Tensor",
    "_philox_normal.default",
    "_philox_normal_.default",
    "_philox_randint.default",
    "_philox_randint_.default",
}


def _philox_fixture(name, schema):
    key = torch.tensor([0xAA010001CA02EE4F, (1 << 64) - 2], dtype=torch.uint64)
    if name in _PHILOX_KEY_FIXTURES:
        return _bind(
            schema,
            {
                "key": key,
                "num_splits": 3,
                "data": (
                    torch.tensor((1 << 64) - 9, dtype=torch.uint64)
                    if name.endswith(".Tensor")
                    else -9
                ),
            },
        )
    source = _tensor((2, 5), offset=-7)
    if name.startswith("_philox_randint"):
        return _bind(
            schema,
            {
                "self": torch.full((2, 7), -13, dtype=torch.int64),
                "key": key,
                "low": -13,
                "high": 117,
            },
        )
    if name.startswith("_philox_normal"):
        return _bind(
            schema, {"self": source, "key": key, "mean": -0.375, "stddev": 1.25}
        )
    if name.endswith(".Tensor"):
        return _bind(
            schema,
            {
                "self": source,
                "key": key,
                "low": torch.tensor(-1.25),
                "high": torch.tensor([1.25, 2.0, 3.25, 4.0, 5.0]),
            },
        )
    return _bind(schema, {"self": source, "key": key})


def reference_fixture(name: str, schema) -> tuple[Args, Kwargs] | None:
    """Return CPU inputs for a handled exact schema, otherwise None.

    The caller must validate actual CPU dispatch and eager execution before
    granting coverage. Shape validity alone never establishes backend support.

    Out buffers are deliberately allocated by the caller's existing
    functional-reference path. Explicit caller templates must take priority.
    """
    expected = (
        schema.name.removeprefix("aten::")
        + "."
        + (schema.overload_name or "default")
    )
    if not schema.name.startswith("aten::") or name != expected:
        return None
    distance = distance_fixture(name, schema)
    if distance is not None:
        return distance
    if name in {
        "_compute_linear_combination.default",
        "_compute_linear_combination.out",
    }:
        return _bind(
            schema,
            {
                "input": _tensor((3, 2), offset=-2.0),
                "coefficients": _tensor((2, 2), offset=4.0),
                # This particular out operator reads the entire destination.
                "out": torch.full((2, 2), 3.0, dtype=torch.get_default_dtype()),
            },
        )
    if any(
        a.kwarg_only and a.alias_info is not None and a.alias_info.is_write
        for a in schema.arguments
    ):
        return None
    if name in _PHILOX_KEY_FIXTURES or name in _PHILOX_UNIFORM_FIXTURES:
        return _philox_fixture(name, schema)
    if name == "hash_tensor.default":
        return _bind(schema, {"self": _tensor((3, 5), offset=-19), "dim": [1]})
    if name in _HISTOGRAM_FIXTURE_NAMES:
        return _histogram_fixture(name, schema)
    base, overload = name.rsplit(".", 1)
    dtype = torch.get_default_dtype()
    values = None
    # CPU-valid profiles for catalog-only forward aliases. Out overloads use
    # the existing functional-reference allocator, so their original mutable
    # ATen call and correctly typed out buffers are still executed by the JIT.
    if name == "_foreach_mm.default" and str(schema) == (
        "aten::_foreach_mm(Tensor[] self, Tensor[] mat2) -> Tensor[]"
    ):
        return _bind(
            schema,
            {
                "self": [_tensor((3, 2), offset=-2), _tensor((1, 3), offset=1)],
                "mat2": [_tensor((2, 4), offset=3), _tensor((3, 1), offset=-1)],
            },
        )
    if name == "_chunk_cat.default":
        return _bind(
            schema,
            {
                "tensors": [
                    torch.arange(6, dtype=dtype).reshape(2, 3),
                    torch.arange(12, dtype=dtype).reshape(4, 3),
                ],
                "dim": 0,
                "num_chunks": 2,
            },
        )
    if name == "multilabel_margin_loss.default":
        return _bind(
            schema,
            {
                "self": torch.tensor(
                    [[0.2, 0.4, 0.8, 0.1], [0.1, 0.9, 0.3, 0.7]], dtype=dtype
                ),
                "target": torch.tensor(
                    [[0, 1, -1, -1], [2, -1, -1, -1]], dtype=torch.int64
                ),
                "reduction": 1,
            },
        )
    if name == "nll_loss2d.default":
        return _bind(
            schema,
            {
                "self": (
                    torch.arange(24, dtype=dtype).reshape(2, 3, 2, 2) / 13
                ).log_softmax(1),
                "target": torch.tensor(
                    [[[0, 1], [2, 0]], [[1, 2], [0, 2]]], dtype=torch.int64
                ),
                "weight": torch.tensor([0.75, 1.25, 2.0], dtype=dtype),
                "reduction": 1,
                "ignore_index": -100,
            },
        )
    if name == "special_multigammaln.default":
        return _bind(
            schema,
            {"self": torch.tensor([2.0, 2.5, 3.0, 4.0], dtype=dtype), "p": 2},
        )
    if name in {
        "_convolution_mode.default",
        "conv1d.padding",
        "conv2d.padding",
        "conv3d.padding",
    }:
        dims = 2 if base == "_convolution_mode" else int(base[4])
        return _bind(
            schema,
            {
                "input": _tensor((1, 2, *(5,) * dims), offset=-3),
                "weight": _tensor((3, 2, *(2,) * dims), offset=1),
                "bias": _tensor((3,), offset=2),
                "stride": [1] * dims,
                "padding": "same",
                "dilation": [1] * dims,
                "groups": 1,
            },
        )
    if name == "einsum.default":
        return _bind(
            schema,
            {
                "equation": "bij,bjk->bik",
                "tensors": [
                    _tensor((2, 3, 4), offset=-1),
                    _tensor((2, 4, 2), offset=3),
                ],
            },
        )
    pool = re.fullmatch(r"_?adaptive_avg_pool([123])d", base)
    if pool:
        dims = int(pool.group(1))
        values = {
            "self": _tensor((1, 2) + (4,) * dims),
            "output_size": [2] * dims,
        }
    elif base == "avg_pool1d":
        values = {
            "self": _tensor((1, 2, 6)),
            "kernel_size": [2],
            "stride": [2],
            "padding": [0],
        }
    elif base.startswith("_upsample_") and (
        match := re.search(r"([123])d", base)
    ):
        dims = int(match.group(1))
        values = {
            "self": _tensor((1, 2) + (4,) * dims),
            "output_size": [2] * dims,
            "align_corners": False,
            "scales": None,
            "scales_h": None,
            "scales_w": None,
            "scales_d": None,
        }
    elif base in {
        "_convolution",
        "_slow_conv2d_forward",
        "thnn_conv2d",
        "slow_conv3d",
        "slow_conv3d_forward",
        "slow_conv_dilated2d",
        "slow_conv_dilated3d",
        "slow_conv_transpose2d",
        "slow_conv_transpose3d",
    }:
        dims = 3 if "3d" in base else 2
        transposed = "transpose" in base
        tensor = _tensor((1, 2) + (4,) * dims)
        weight = _tensor(
            ((2, 3) if transposed else (3, 2)) + (2,) * dims, offset=1
        )
        values = {
            "self": tensor,
            "input": tensor,
            "weight": weight,
            "bias": _tensor((3,), offset=1),
            "kernel_size": [2] * dims,
            "stride": [1] * dims,
            "padding": [0] * dims,
            "dilation": [1] * dims,
            "transposed": transposed,
            "output_padding": [0] * dims,
            "groups": 1,
            "benchmark": False,
            "deterministic": False,
            "cudnn_enabled": False,
            "allow_tf32": False,
        }
    elif base == "conv_tbc":
        values = {
            "self": _tensor((4, 2, 2)),
            "weight": _tensor((2, 2, 3), offset=1),
            "bias": _tensor((3,)),
            "pad": 0,
        }
    elif base in {"linalg_matrix_power", "matrix_power"}:
        values = {
            "self": torch.eye(3, dtype=dtype) * 2
            + torch.ones((3, 3), dtype=dtype) / 10,
            "n": 2,
        }
    elif base in {"linalg_multi_dot", "chain_matmul"}:
        chain = [
            _tensor((2, 3), offset=1),
            _tensor((3, 4), offset=1),
            _tensor((4, 2), offset=1),
        ]
        values = {"tensors": chain, "matrices": chain}
    elif base in {"linalg_matrix_norm", "linalg_norm"}:
        values = {
            "self": _tensor((2, 3), offset=1),
            "ord": "fro" if "str" in overload else 1,
            "p": 2,
            "dim": [0, 1],
            "keepdim": False,
            "dtype": dtype,
        }
    elif base == "take_along_dim" and overload == "default":
        values = {
            "self": torch.arange(6, dtype=dtype).reshape(2, 3),
            "indices": torch.tensor([[2, 0], [1, 2]], dtype=torch.int64),
            "dim": 1,
        }
    elif base == "cross":
        values = {
            "self": _tensor((2, 3), offset=1),
            "other": _tensor((2, 3), offset=3).flip(-1),
            "dim": 1,
        }
    elif base == "addr_":
        values = {
            "self": _tensor((3, 3)),
            "vec1": _tensor((3,), offset=1),
            "vec2": _tensor((3,), offset=3),
            "beta": 1,
            "alpha": 1,
        }
    elif base == "fill_diagonal_":
        values = {"self": _tensor((4, 4)), "fill_value": 2.5, "wrap": False}
    elif base in {"put", "put_"}:
        values = {
            "self": _tensor((2, 3)),
            "index": torch.tensor([0, 4], dtype=torch.int64),
            "source": torch.tensor([-0.5, 0.75], dtype=dtype),
            "accumulate": False,
        }
    elif base == "_unsafe_view":
        values = {"self": _tensor((6,)), "size": [2, 3]}
    elif base in {"_euclidean_dist", "_cdist_forward"}:
        values = {
            "x1": _tensor((3, 2), offset=1),
            "x2": _tensor((4, 2), offset=2),
            "p": 2.0,
            "compute_mode": 0,
        }
    elif base == "_masked_softmax":
        values = {
            "self": _tensor((2, 3)),
            "mask": torch.tensor([[False, True, False], [True, False, False]]),
            "dim": 1,
            "mask_type": 2,
        }
    elif base == "glu_jvp":
        tensor = _tensor((2, 4), offset=1)
        values = {
            "glu": torch.nn.functional.glu(tensor, dim=1),
            "x": tensor,
            "dx": torch.ones_like(tensor) / 4,
            "dim": 1,
        }
    elif (
        base.rstrip("_")
        in {"_foreach_add", "_foreach_sub", "_foreach_mul", "_foreach_div"}
        and overload == "Tensor"
    ):
        values = {
            "self": [_tensor((2, 3), offset=1), _tensor((3,), offset=2)],
            "other": torch.tensor(0.5, dtype=dtype),
            "alpha": 1,
        }
    return _bind(schema, values) if values is not None else None
