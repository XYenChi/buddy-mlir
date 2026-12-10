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
# Max and average pooling backward lowerings for 1D, 2D and 3D windows.
#
# RUN: %PYTHON %s

import torch
from Inputs.aten_test_utils import (
    assert_match,
    compile_native,
)


def test_pooling_backward():
    torch.manual_seed(1)
    for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        # _adaptive_avg_pool{2,3}d_backward
        x2 = torch.randn(1, 2, 5, 7, dtype=dt)
        g2 = torch.randn(1, 2, 3, 4, dtype=dt)
        fn_aa2, _ = compile_native(
            lambda g, x: torch.ops.aten._adaptive_avg_pool2d_backward.default(
                g, x
            )
        )
        assert_match(
            fn_aa2(g2, x2),
            torch.ops.aten._adaptive_avg_pool2d_backward.default(g2, x2),
            dt,
        )

        x3 = torch.randn(1, 2, 4, 5, 6, dtype=dt)
        g3 = torch.randn(1, 2, 2, 3, 3, dtype=dt)
        fn_aa3, _ = compile_native(
            lambda g, x: torch.ops.aten._adaptive_avg_pool3d_backward.default(
                g, x
            )
        )
        assert_match(
            fn_aa3(g3, x3),
            torch.ops.aten._adaptive_avg_pool3d_backward.default(g3, x3),
            dt,
        )

        # avg_pool2d_backward across all dtypes; avg_pool3d_backward on f32/f64
        # (eager PyTorch CPU lacks Half/BFloat16 kernels for avg_pool3d*)
        y2 = torch.ops.aten.avg_pool2d.default(
            x2, [2, 3], [2, 2], [1, 1], True, False, None
        )
        gy2 = torch.randn_like(y2)
        for inc_pad, div in ((True, None), (False, None), (False, 5)):
            fn_ap2, _ = compile_native(
                lambda g, x, ip=inc_pad, d=div: (
                    torch.ops.aten.avg_pool2d_backward.default(
                        g, x, [2, 3], [2, 2], [1, 1], True, ip, d
                    )
                )
            )
            assert_match(
                fn_ap2(gy2, x2),
                torch.ops.aten.avg_pool2d_backward.default(
                    gy2, x2, [2, 3], [2, 2], [1, 1], True, inc_pad, div
                ),
                dt,
            )

        if dt in (torch.float32, torch.float64):
            y3 = torch.ops.aten.avg_pool3d.default(
                x3, [2, 3, 2], [2, 2, 2], [1, 1, 0], True, False, None
            )
            gy3 = torch.randn_like(y3)
            for inc_pad, div in ((True, None), (False, None), (False, 5)):
                fn_ap3, _ = compile_native(
                    lambda g, x, ip=inc_pad, d=div: (
                        torch.ops.aten.avg_pool3d_backward.default(
                            g, x, [2, 3, 2], [2, 2, 2], [1, 1, 0], True, ip, d
                        )
                    )
                )
                assert_match(
                    fn_ap3(gy3, x3),
                    torch.ops.aten.avg_pool3d_backward.default(
                        gy3,
                        x3,
                        [2, 3, 2],
                        [2, 2, 2],
                        [1, 1, 0],
                        True,
                        inc_pad,
                        div,
                    ),
                    dt,
                )

        # Indexed max_pool backward (adaptive 2d/3d, fractional 2d/3d, max_pool 2d/3d)
        _, idx_am2 = torch.ops.aten.adaptive_max_pool2d.default(x2, [3, 4])
        fn_am2b, _ = compile_native(
            lambda g, x, i: torch.ops.aten.adaptive_max_pool2d_backward.default(
                g, x, i
            )
        )
        assert_match(
            fn_am2b(g2, x2, idx_am2),
            torch.ops.aten.adaptive_max_pool2d_backward.default(
                g2, x2, idx_am2
            ),
            dt,
        )

        _, idx_am3 = torch.ops.aten.adaptive_max_pool3d.default(x3, [2, 3, 3])
        fn_am3b, _ = compile_native(
            lambda g, x, i: torch.ops.aten.adaptive_max_pool3d_backward.default(
                g, x, i
            )
        )
        assert_match(
            fn_am3b(g3, x3, idx_am3),
            torch.ops.aten.adaptive_max_pool3d_backward.default(
                g3, x3, idx_am3
            ),
            dt,
        )

        rs2 = torch.rand(1, 2, 2, dtype=dt).clamp(0.1, 0.9)
        y_fm2, idx_fm2 = torch.ops.aten.fractional_max_pool2d.default(
            x2, [2, 2], [3, 4], rs2
        )
        g_fm2 = torch.randn_like(y_fm2)
        fn_fm2b, _ = compile_native(
            lambda g, x, i: (
                torch.ops.aten.fractional_max_pool2d_backward.default(
                    g, x, [2, 2], [3, 4], i
                )
            )
        )
        assert_match(
            fn_fm2b(g_fm2, x2, idx_fm2),
            torch.ops.aten.fractional_max_pool2d_backward.default(
                g_fm2, x2, [2, 2], [3, 4], idx_fm2
            ),
            dt,
        )

        rs3 = torch.rand(1, 2, 3, dtype=dt).clamp(0.1, 0.9)
        y_fm3, idx_fm3 = torch.ops.aten.fractional_max_pool3d.default(
            x3, [2, 2, 2], [2, 3, 3], rs3
        )
        g_fm3 = torch.randn_like(y_fm3)
        fn_fm3b, _ = compile_native(
            lambda g, x, i: (
                torch.ops.aten.fractional_max_pool3d_backward.default(
                    g, x, [2, 2, 2], [2, 3, 3], i
                )
            )
        )
        assert_match(
            fn_fm3b(g_fm3, x3, idx_fm3),
            torch.ops.aten.fractional_max_pool3d_backward.default(
                g_fm3, x3, [2, 2, 2], [2, 3, 3], idx_fm3
            ),
            dt,
        )

        y_mp3, idx_mp3 = torch.ops.aten.max_pool3d_with_indices.default(
            x3, [2, 2, 2], [1, 2, 2], [0, 0, 0], [1, 1, 1], False
        )
        g_mp3 = torch.randn_like(y_mp3)
        fn_mp3b, _ = compile_native(
            lambda g, x, i: (
                torch.ops.aten.max_pool3d_with_indices_backward.default(
                    g, x, [2, 2, 2], [1, 2, 2], [0, 0, 0], [1, 1, 1], False, i
                )
            )
        )
        assert_match(
            fn_mp3b(g_mp3, x3, idx_mp3),
            torch.ops.aten.max_pool3d_with_indices_backward.default(
                g_mp3,
                x3,
                [2, 2, 2],
                [1, 2, 2],
                [0, 0, 0],
                [1, 1, 1],
                False,
                idx_mp3,
            ),
            dt,
        )


if __name__ == "__main__":
    test_pooling_backward()
    print("PASS: test_pooling_backward")
