# ===----------------------------------------------------------------------=== #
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
# ===----------------------------------------------------------------------=== #
#
# Legacy ATen and Torch decomposition lowerings.
#
# RUN: %PYTHON %s

import torch
from Inputs.aten_test_utils import (
    check_native,
    has_cpu_kernel,
)


def test_legacy_decomp_misc():
    # Decompositions & bce_out
    i1 = torch.randn(2, 3)
    i2 = torch.randn(5, 3, 4)
    i3 = torch.randn(2, 4)
    check_native(
        lambda a, b, c: torch.ops.aten._trilinear(
            a, b, c, [1, 3], [0], [1, 2], [2, 3], 1
        ),
        i1,
        i2,
        i3,
    )
    check_native(
        lambda a, b, w, bias: torch.nn.functional.bilinear(a, b, w, bias),
        torch.randn(3, 2),
        torch.randn(3, 4),
        torch.randn(5, 2, 4),
        torch.randn(5),
    )
    check_native(
        lambda a, b: torch.special.xlog1py(a, b),
        torch.tensor([0.0, 1.5, -2.0]),
        torch.tensor([float("nan"), 0.5, 2.0]),
    )
    check_native(
        lambda b: torch.special.xlog1py(0.0, b),
        torch.tensor([float("nan"), 0.5]),
    )
    check_native(
        lambda a, b: torch.ops.aten._add_relu.Tensor(a, b, alpha=2.0),
        torch.tensor([-3.0, 1.0]),
        torch.tensor([1.0, 2.0]),
    )
    check_native(
        lambda x: torch.aminmax(x, dim=-1), torch.tensor([[3.0, -1.0, 2.0]])
    )
    check_native(
        lambda s: torch.searchsorted(s, 2.5),
        torch.tensor([1.0, 2.0, 3.0, float("nan")]),
    )
    check_native(
        lambda s, v: torch.searchsorted(s, v),
        torch.tensor([1.0, 2.0, float("nan")]),
        torch.tensor([0.5, 2.0, float("nan")]),
    )
    check_native(
        lambda b: torch.bucketize(2.0, b, right=True),
        torch.tensor([1.0, 2.0, 4.0]),
    )
    check_native(
        lambda x: (
            torch.select_copy(x, 0, 1),
            torch.slice_copy(x, 1, 0, 2),
            torch.ops.aten.detach_copy.default(x),
        ),
        torch.randn(3, 4),
    )
    mask = torch.tensor([[False, True, False], [True, False, False]])
    check_native(
        lambda x, m: torch.ops.aten._masked_softmax(x, m, dim=-1),
        torch.randn(2, 3),
        mask,
    )
    check_native(
        lambda x, v: torch.ops.aten.glu_jvp(
            torch.nn.functional.glu(x), x, v, -1
        ),
        torch.randn(2, 4),
        torch.randn(2, 4),
    )
    check_native(
        lambda x, c: torch.ops.aten._compute_linear_combination(x, c),
        torch.randn(3, 2, 4),
        torch.randn(2, 3),
    )
    check_native(lambda: torch.eye(3, 4, dtype=torch.float32))

    # binary_cross_entropy.out direct compile path
    bce_in = torch.tensor([0.2, 0.7, 0.9], dtype=torch.float32)
    bce_tgt = torch.tensor([0.0, 1.0, 1.0], dtype=torch.float32)
    bce_out_buf = torch.empty((), dtype=torch.float32)
    check_native(
        lambda x, t, o: (
            torch.nn.functional.binary_cross_entropy(x, t, reduction="mean")
            if o is None
            else torch.ops.aten.binary_cross_entropy.out(x, t, None, 1, out=o)
        ),
        bce_in,
        bce_tgt,
        bce_out_buf,
        require_graphs=False,
    )

    # ldexp, hash_tensor, scatter_reduce/index_reduce, logcumsumexp, sort, etc.
    check_native(
        lambda x, e: torch.ldexp(x, e),
        torch.tensor([1.5, -0.75]),
        torch.tensor([2, -1], dtype=torch.int32),
    )
    ld_out = torch.empty(2, dtype=torch.float32)
    check_native(
        lambda x, e, o: torch.ldexp(x, e, out=o),
        torch.tensor([1.5, -0.75], dtype=torch.float32),
        torch.tensor([2, -1], dtype=torch.int32),
        ld_out,
    )
    if has_cpu_kernel("hash_tensor.default"):
        check_native(
            lambda x: torch.ops.aten.hash_tensor.default(x, [1]),
            torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int64),
        )
        check_native(
            lambda x: torch.ops.aten.hash_tensor.default(x, [1]),
            torch.empty((0, 3), dtype=torch.int32),
        )

    check_native(
        lambda src, idx, upd: torch.scatter_reduce(
            src, 0, idx, upd, reduce="mean", include_self=True
        ),
        torch.tensor([1.0, 2.0, 3.0]),
        torch.tensor([0, 1, 0]),
        torch.tensor([3.0, 4.0, 5.0]),
    )
    check_native(
        lambda src, idx, upd: torch.index_reduce(
            src, 0, idx, upd, reduce="amax", include_self=False
        ),
        torch.tensor([10.0, 20.0]),
        torch.tensor([0, 1, 0]),
        torch.tensor([3.0, 25.0, 7.0]),
    )
    check_native(
        lambda x: torch.logcumsumexp(x, dim=-1),
        torch.tensor([[-float("inf"), 0.0, 1.0], [2.0, -1.0, 0.5]]),
    )
    check_native(
        lambda x: torch.sort(x, dim=-1),
        torch.tensor([[3.0, float("nan"), -1.0, 2.0]]),
    )
    check_native(
        lambda x: torch.sort(x, descending=True),
        torch.tensor([5, 1, 200, 128], dtype=torch.uint8),
    )
    check_native(
        lambda x, v: x.index_put(
            (torch.tensor([-1, 0]), torch.tensor([1, -2])), v
        ),
        torch.zeros((2, 3)),
        torch.tensor([9.0, 7.0]),
    )
    check_native(
        lambda x, m: torch.masked_select(x, m),
        torch.tensor([[1.0], [2.0]]),
        torch.tensor([[True, False, True], [False, True, False]]),
    )
    check_native(
        lambda x: (
            torch.clamp(x, -128, 127),
            x.permute(-1, 0),
            torch.sum(x, dim=[]),
        ),
        torch.tensor([[1, -2], [3, 4]], dtype=torch.int8),
    )
    check_native(
        lambda x: torch.clamp(x, 10, 200),
        torch.tensor([0, 50, 250], dtype=torch.uint8),
    )

    # Grouped conv1d / conv2d & conv3d
    check_native(
        lambda x, w, b: torch.nn.functional.conv1d(
            x, w, b, stride=2, padding=1, groups=2
        ),
        torch.randn(1, 4, 7),
        torch.randn(6, 2, 3),
        torch.randn(6),
    )
    check_native(
        lambda x, w, b: torch.nn.functional.conv2d(
            x, w, b, stride=2, padding=1, groups=2
        ),
        torch.randn(1, 4, 5, 5),
        torch.randn(6, 2, 3, 3),
        torch.randn(6),
    )
    check_native(
        lambda x, w, b: torch.nn.functional.conv3d(
            x, w, b, stride=2, padding=1, groups=2
        ),
        torch.randn(1, 4, 4, 5, 5),
        torch.randn(4, 2, 2, 2, 2),
        torch.randn(4),
    )

    # tile, lerp, squeeze(all-1s), _stack, shifts, zero_, view/copy aliases
    check_native(
        lambda x: (
            torch.tile(x, (2, 1, 3)),
            torch.squeeze(torch.ones((1, 1, 1))),
        ),
        torch.tensor([[1.0, 2.0]]),
    )
    check_native(
        lambda a, b, w: torch.lerp(a, b, w),
        torch.tensor([[1.0, 10.0]]),
        torch.tensor([[5.0], [20.0]]),
        torch.tensor([0.25, 0.85]),
    )
    check_native(
        lambda a, b: (
            torch.ops.aten._stack.default([a, b], 0),
            a << 2,
            b >> 1,
            torch.ops.aten.zero.default(a),
            torch.ops.aten._neg_view_copy.default(a),
        ),
        torch.tensor([3, 7], dtype=torch.int32),
        torch.tensor([8, 16], dtype=torch.int32),
    )
    check_native(
        lambda z: (
            torch.view_as_real_copy(torch.view_as_complex_copy(z)),
            torch.ops.aten._conj_copy.default(torch.view_as_complex_copy(z)),
        ),
        torch.tensor([[1.0, -2.0], [3.5, 4.0]]),
    )
    print("legacy_decomp_misc: OK")


if __name__ == "__main__":
    test_legacy_decomp_misc()
    print("PASS: test_legacy_decompositions")
