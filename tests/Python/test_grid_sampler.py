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
# grid_sampler 2D and 3D forward and backward lowerings.
#
# RUN: %PYTHON %s

import torch
from Inputs.aten_test_utils import (
    assert_match,
    compile_native,
)


def test_grid_sampler_forward_and_backward():
    torch.manual_seed(4)
    # 2D: all 18 mode combinations + f16/bf16/f32/f64 + output_mask=[False, True]
    x2 = torch.randn(2, 2, 4, 5, dtype=torch.float64)
    g2 = (torch.rand(2, 3, 4, 2, dtype=torch.float64) * 3.0) - 1.5
    go2 = torch.randn(2, 2, 3, 4, dtype=torch.float64)
    combos = [(pad, align) for pad in (0, 1, 2) for align in (False, True)]
    for interp in (0, 1, 2):
        fn_f, _ = compile_native(
            lambda x, g, im=interp: tuple(
                torch.ops.aten.grid_sampler_2d.default(x, g, im, pm, al)
                for pm, al in combos
            )
        )
        assert_match(
            fn_f(x2, g2),
            tuple(
                torch.ops.aten.grid_sampler_2d.default(x2, g2, interp, pm, al)
                for pm, al in combos
            ),
        )
        fn_f_native, _ = compile_native(
            lambda x, g, im=interp: tuple(
                torch.ops.aten.grid_sampler_2d.default(x, g, im, pm, al)
                for pm, al in combos
            ),
            use_inductor=False,
        )
        assert_match(
            fn_f_native(x2, g2),
            tuple(
                torch.ops.aten.grid_sampler_2d.default(x2, g2, interp, pm, al)
                for pm, al in combos
            ),
        )
        fn_b, _ = compile_native(
            lambda go, x, g, im=interp: tuple(
                torch.ops.aten.grid_sampler_2d_backward.default(
                    go, x, g, im, pm, al, [True, True]
                )
                for pm, al in combos
            )
        )
        assert_match(
            fn_b(go2, x2, g2),
            tuple(
                torch.ops.aten.grid_sampler_2d_backward.default(
                    go2, x2, g2, interp, pm, al, [True, True]
                )
                for pm, al in combos
            ),
        )

    for dt in (torch.float16, torch.bfloat16, torch.float32):
        xd = x2.to(dt)
        gd = g2.to(dt)
        god = go2.to(dt)
        fn_f, _ = compile_native(
            lambda x, g: torch.ops.aten.grid_sampler_2d.default(
                x, g, 2, 2, False
            )
        )
        ref_f = torch.ops.aten.grid_sampler_2d.default(
            xd.float(), gd.float(), 2, 2, False
        ).to(dt)
        assert_match(fn_f(xd, gd), ref_f, dt)
        fn_b_mask, _ = compile_native(
            lambda go, x, g: torch.ops.aten.grid_sampler_2d_backward.default(
                go, x, g, 0, 2, True, [False, True]
            )
        )
        _, ref_gg2 = torch.ops.aten.grid_sampler_2d_backward.default(
            god.float(), xd.float(), gd.float(), 0, 2, True, [False, True]
        )
        assert_match(fn_b_mask(god, xd, gd), (None, ref_gg2.to(dt)), dt)

    # 3D: all 12 mode combinations + f16/bf16/f32/f64 + output_mask=[False, True]
    x3 = torch.randn(1, 2, 3, 4, 5, dtype=torch.float64)
    g3 = (torch.rand(1, 2, 3, 3, 3, dtype=torch.float64) * 3.0) - 1.5
    go3 = torch.randn(1, 2, 2, 3, 3, dtype=torch.float64)
    for interp in (0, 1):
        fn_f3, _ = compile_native(
            lambda x, g, im=interp: tuple(
                torch.ops.aten.grid_sampler_3d.default(x, g, im, pm, al)
                for pm, al in combos
            )
        )
        assert_match(
            fn_f3(x3, g3),
            tuple(
                torch.ops.aten.grid_sampler_3d.default(x3, g3, interp, pm, al)
                for pm, al in combos
            ),
        )
        fn_b3, _ = compile_native(
            lambda go, x, g, im=interp: tuple(
                torch.ops.aten.grid_sampler_3d_backward.default(
                    go, x, g, im, pm, al, [True, True]
                )
                for pm, al in combos
            )
        )
        assert_match(
            fn_b3(go3, x3, g3),
            tuple(
                torch.ops.aten.grid_sampler_3d_backward.default(
                    go3, x3, g3, interp, pm, al, [True, True]
                )
                for pm, al in combos
            ),
        )

    for dt in (torch.float16, torch.bfloat16):
        x3d, g3d, go3d = x3.to(dt), g3.to(dt), go3.to(dt)
        fn_b3m, _ = compile_native(
            lambda go, x, g: torch.ops.aten.grid_sampler_3d_backward.default(
                go, x, g, 0, 2, False, [False, True]
            )
        )
        _, ref_gg3 = torch.ops.aten.grid_sampler_3d_backward.default(
            go3d.float(), x3d.float(), g3d.float(), 0, 2, False, [False, True]
        )
        assert_match(fn_b3m(go3d, x3d, g3d), (None, ref_gg3.to(dt)), dt)

    # Strided trailing-axis select / unbind / view_as_complex regression check
    fn_strided, _ = compile_native(
        lambda g: (
            g.select(3, 0) + g.select(3, 1),
            torch.unbind(g, dim=3)[0] - torch.unbind(g, dim=3)[1],
            torch.view_as_real(torch.view_as_complex(g.contiguous())),
        )
    )
    assert_match(
        fn_strided(g2),
        (
            g2.select(3, 0) + g2.select(3, 1),
            torch.unbind(g2, dim=3)[0] - torch.unbind(g2, dim=3)[1],
            torch.view_as_real(torch.view_as_complex(g2.contiguous())),
        ),
    )


if __name__ == "__main__":
    test_grid_sampler_forward_and_backward()
    print("PASS: test_grid_sampler")
