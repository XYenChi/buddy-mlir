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
# Adaptive and fractional max pooling forward lowerings.
#
# RUN: %PYTHON %s

import torch
from Inputs.aten_test_utils import (
    assert_match,
    compile_native,
)


def test_adaptive_and_fractional_max_pool():
    torch.manual_seed(0)
    # Non-divisible 2D & 3D adaptive_max_pool (.default & .out) + NaN
    for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        x2 = torch.randn(2, 2, 5, 7, dtype=dt)
        fn2, comp2 = compile_native(
            lambda t: torch.ops.aten.adaptive_max_pool2d.default(t, [3, 4])
        )
        assert_match(
            fn2(x2),
            torch.ops.aten.adaptive_max_pool2d.default(x2, [3, 4]),
            dt,
        )
        assert comp2.imported_graphs

        x3 = torch.randn(1, 2, 5, 6, 7, dtype=dt)
        fn3, comp3 = compile_native(
            lambda t: torch.ops.aten.adaptive_max_pool3d.default(t, [2, 4, 3])
        )
        assert_match(
            fn3(x3),
            torch.ops.aten.adaptive_max_pool3d.default(x3, [2, 4, 3]),
            dt,
        )
        assert comp3.imported_graphs

    # Divisible adaptive_max_pool3d with Inductor (must not emit inductor_force_stride_order)
    x3_div = torch.randn(2, 4, 6, 8, dtype=torch.float32)  # 4D CDHW
    fn3_div, _ = compile_native(
        lambda t: torch.ops.aten.adaptive_max_pool3d.default(t, [2, 3, 4])
    )
    assert_match(
        fn3_div(x3_div),
        torch.ops.aten.adaptive_max_pool3d.default(x3_div, [2, 3, 4]),
    )

    # .out overload + NaN propagation
    x_nan = torch.tensor(
        [[[[1.0, float("nan"), 3.0], [4.0, 5.0, 6.0]]]], dtype=torch.float32
    )
    o_val = torch.empty((1, 1, 1, 2), dtype=torch.float32)
    o_idx = torch.empty((1, 1, 1, 2), dtype=torch.int64)
    fn_out, _ = compile_native(
        lambda t, ov, oi: torch.ops.aten.adaptive_max_pool2d.out(
            t, [1, 2], out=ov, indices=oi
        )
    )
    ref_out = torch.ops.aten.adaptive_max_pool2d.out(
        x_nan, [1, 2], out=o_val.clone(), indices=o_idx.clone()
    )
    assert_match(fn_out(x_nan, o_val, o_idx), ref_out)

    o3_val = torch.empty((1, 1, 2, 2, 2), dtype=torch.float32)
    o3_idx = torch.empty((1, 1, 2, 2, 2), dtype=torch.int64)
    x3_small = torch.randn(1, 1, 3, 4, 5, dtype=torch.float32)
    fn3_out, _ = compile_native(
        lambda t, ov, oi: torch.ops.aten.adaptive_max_pool3d.out(
            t, [2, 2, 2], out=ov, indices=oi
        )
    )
    assert_match(
        fn3_out(x3_small, o3_val, o3_idx),
        torch.ops.aten.adaptive_max_pool3d.out(
            x3_small, [2, 2, 2], out=o3_val.clone(), indices=o3_idx.clone()
        ),
    )

    # Exact fractional_max_pool2d & fractional_max_pool3d (.default & .output)
    for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        xf2 = torch.randn(2, 3, 7, 8, dtype=dt)
        rs2 = torch.rand(2, 3, 2, dtype=dt).clamp(0.05, 0.95)
        fn_f2, _ = compile_native(
            lambda t, s: torch.ops.aten.fractional_max_pool2d.default(
                t, [2, 3], [4, 4], s
            )
        )
        assert_match(
            fn_f2(xf2, rs2),
            torch.ops.aten.fractional_max_pool2d.default(
                xf2, [2, 3], [4, 4], rs2
            ),
            dt,
        )

        xf3 = torch.randn(1, 2, 6, 7, 8, dtype=dt)
        rs3 = torch.rand(1, 2, 3, dtype=dt).clamp(0.05, 0.95)
        fn_f3, _ = compile_native(
            lambda t, s: torch.ops.aten.fractional_max_pool3d.default(
                t, [2, 2, 3], [3, 4, 4], s
            )
        )
        assert_match(
            fn_f3(xf3, rs3),
            torch.ops.aten.fractional_max_pool3d.default(
                xf3, [2, 2, 3], [3, 4, 4], rs3
            ),
            dt,
        )

    fo3 = torch.empty((1, 2, 3, 4, 4), dtype=torch.float32)
    fi3 = torch.empty((1, 2, 3, 4, 4), dtype=torch.int64)
    xf3_f = torch.randn(1, 2, 6, 7, 8, dtype=torch.float32)
    rs3_f = torch.rand(1, 2, 3, dtype=torch.float32).clamp(0.05, 0.95)
    fn_f3_out, _ = compile_native(
        lambda t, s, ov, oi: torch.ops.aten.fractional_max_pool3d.output(
            t, [2, 2, 3], [3, 4, 4], s, output=ov, indices=oi
        )
    )
    assert_match(
        fn_f3_out(xf3_f, rs3_f, fo3, fi3),
        torch.ops.aten.fractional_max_pool3d.output(
            xf3_f,
            [2, 2, 3],
            [3, 4, 4],
            rs3_f,
            output=fo3.clone(),
            indices=fi3.clone(),
        ),
    )


if __name__ == "__main__":
    test_adaptive_and_fractional_max_pool()
    print("PASS: test_adaptive_and_fractional_pool")
