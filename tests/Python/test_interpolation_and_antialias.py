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
# Interpolation and antialiased resize lowerings.
#
# RUN: %PYTHON %s

import torch
from Inputs.aten_test_utils import (
    assert_match,
    compile_native,
)


def test_interpolation_and_antialias():
    torch.manual_seed(3)
    # Nearest & nearest_exact backward 1D/2D/3D
    nearest_cases = [
        ("upsample_nearest1d_backward", [5], [2, 2, 3], (None,)),
        ("_upsample_nearest_exact1d_backward", [5], [2, 2, 3], (None,)),
        ("upsample_nearest2d_backward", [5, 7], [1, 2, 3, 4], (None, None)),
        (
            "_upsample_nearest_exact2d_backward",
            [5, 7],
            [1, 2, 3, 4],
            (None, None),
        ),
        (
            "upsample_nearest3d_backward",
            [4, 5, 6],
            [1, 2, 2, 3, 4],
            (None, None, None),
        ),
        (
            "_upsample_nearest_exact3d_backward",
            [4, 5, 6],
            [1, 2, 2, 3, 4],
            (None, None, None),
        ),
    ]
    for name, out_sz, in_sz, scales in nearest_cases:
        pkt = getattr(torch.ops.aten, name)
        for dt in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            g = torch.randn([*in_sz[:2], *out_sz], dtype=dt)
            fn, _ = compile_native(
                lambda go, os=out_sz, isz=in_sz, sc=scales, op=pkt: op.default(
                    go, os, isz, *sc
                )
            )
            assert_match(fn(g), pkt.default(g, out_sz, in_sz, *scales), dt)

    # Linear1D, Bilinear2D, Bicubic2D, Trilinear3D backward
    interp_cases = [
        ("upsample_linear1d_backward", [7], [2, 2, 4], (None,)),
        ("upsample_bilinear2d_backward", [6, 7], [1, 2, 3, 4], (None, None)),
        ("upsample_bicubic2d_backward", [6, 7], [1, 2, 4, 5], (None, None)),
        (
            "upsample_trilinear3d_backward",
            [4, 5, 6],
            [1, 2, 2, 3, 4],
            (None, None, None),
        ),
    ]
    for name, out_sz, in_sz, scales in interp_cases:
        pkt = getattr(torch.ops.aten, name)
        for align in (False, True):
            for dt in (
                torch.float16,
                torch.bfloat16,
                torch.float32,
                torch.float64,
            ):
                g = torch.randn([*in_sz[:2], *out_sz], dtype=dt)
                fn, _ = compile_native(
                    lambda go, os=out_sz, isz=in_sz, al=align, sc=scales, op=pkt: (
                        op.default(go, os, isz, al, *sc)
                    )
                )
                assert_match(
                    fn(g), pkt.default(g, out_sz, in_sz, align, *scales), dt
                )

    # Antialias bilinear2d, bicubic2d, lanczos2d forward (.default, .vec, .out, uint8/f32/f64) & backward
    for base in (
        "_upsample_bilinear2d_aa",
        "_upsample_bicubic2d_aa",
        "_upsample_lanczos2d_aa",
    ):
        pkt = getattr(torch.ops.aten, base, None)
        if pkt is None:
            continue
        for dt in (torch.uint8, torch.float32, torch.float64):
            x = (
                torch.randint(0, 256, (1, 2, 6, 8), dtype=dt)
                if dt == torch.uint8
                else torch.randn(1, 2, 6, 8, dtype=dt)
            )
            fn_f, _ = compile_native(
                lambda t, op=pkt: op.default(t, [3, 5], False)
            )
            assert_match(fn_f(x), pkt.default(x, [3, 5], False), dt)

            fn_v, _ = compile_native(
                lambda t, op=pkt: op.vec(t, [4, 4], True, None)
            )
            assert_match(fn_v(x), pkt.vec(x, [4, 4], True, None), dt)

        bwd = getattr(torch.ops.aten, base + "_backward", None)
        if bwd is not None:
            for dt in (torch.float32, torch.float64):
                g = torch.randn(1, 2, 3, 5, dtype=dt)
                fn_b, _ = compile_native(
                    lambda go, op=bwd: op.default(
                        go, [3, 5], [1, 2, 6, 8], False
                    )
                )
                assert_match(
                    fn_b(g), bwd.default(g, [3, 5], [1, 2, 6, 8], False), dt
                )


if __name__ == "__main__":
    test_interpolation_and_antialias()
    print("PASS: test_interpolation_and_antialias")
