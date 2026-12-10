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
# Legacy convolutions and convolution backward lowerings.
#
# RUN: %PYTHON %s

import torch
from Inputs.aten_test_utils import (
    assert_match,
    compile_native,
)


def test_legacy_and_backward_convolutions():
    torch.manual_seed(5)
    # convolution_backward.out + f16/bf16 + 3D convolution_backward
    x = torch.randn(1, 2, 4, 4, dtype=torch.float16)
    w = torch.randn(2, 2, 3, 3, dtype=torch.float16)
    g = torch.randn(1, 2, 2, 2, dtype=torch.float16)
    o0, o1, o2 = (
        torch.empty_like(x),
        torch.empty_like(w),
        torch.empty(2, dtype=torch.float16),
    )
    fn_cbo, _ = compile_native(
        lambda go, inp, wt, d0, d1, d2: torch.ops.aten.convolution_backward.out(
            go,
            inp,
            wt,
            [2],
            [1, 1],
            [0, 0],
            [1, 1],
            False,
            [0, 0],
            1,
            [True, True, True],
            out0=d0,
            out1=d1,
            out2=d2,
        )
    )
    assert_match(
        fn_cbo(g, x, w, o0, o1, o2),
        torch.ops.aten.convolution_backward.out(
            g,
            x,
            w,
            [2],
            [1, 1],
            [0, 0],
            [1, 1],
            False,
            [0, 0],
            1,
            [True, True, True],
            out0=o0.clone(),
            out1=o1.clone(),
            out2=o2.clone(),
        ),
        torch.float16,
    )

    x3 = torch.randn(1, 2, 3, 4, 4)
    w3 = torch.randn(2, 2, 2, 2, 2)
    g3 = torch.randn(1, 2, 2, 3, 3)
    fn_cb3, _ = compile_native(
        lambda go, inp, wt: torch.ops.aten.convolution_backward.default(
            go,
            inp,
            wt,
            None,
            [1, 1, 1],
            [0, 0, 0],
            [1, 1, 1],
            False,
            [0, 0, 0],
            1,
            [True, True, False],
        )
    )
    assert_match(
        fn_cb3(g3, x3, w3),
        torch.ops.aten.convolution_backward.default(
            g3,
            x3,
            w3,
            None,
            [1, 1, 1],
            [0, 0, 0],
            [1, 1, 1],
            False,
            [0, 0, 0],
            1,
            [True, True, False],
        ),
    )

    # Legacy & padding-mode convolutions (both default & inductor modes)
    xc2 = torch.randn(1, 2, 5, 6)
    wc2 = torch.randn(3, 2, 3, 4)
    bc2 = torch.randn(3)
    for use_ind in (False, True):
        fn_cm, _ = compile_native(
            lambda inp, wt, b: torch.ops.aten._convolution_mode.default(
                inp, wt, b, [1, 1], "same", [1, 1], 1
            ),
            use_inductor=use_ind,
        )
        assert_match(
            fn_cm(xc2, wc2, bc2),
            torch.ops.aten._convolution_mode.default(
                xc2, wc2, bc2, [1, 1], "same", [1, 1], 1
            ),
        )

        fn_cp, _ = compile_native(
            lambda inp, wt, b: torch.ops.aten.conv2d.padding(
                inp, wt, b, [1, 1], "same", [1, 1], 1
            ),
            use_inductor=use_ind,
        )
        assert_match(
            fn_cp(xc2, wc2, bc2),
            torch.ops.aten.conv2d.padding(
                xc2, wc2, bc2, [1, 1], "same", [1, 1], 1
            ),
        )

    fn_leg, _ = compile_native(
        lambda inp, wt, b: torch.ops.aten._convolution.default(
            inp,
            wt,
            b,
            [1, 1],
            [1, 1],
            [1, 1],
            False,
            [0, 0],
            1,
            False,
            False,
            True,
            True,
        ),
        use_inductor=False,
    )
    assert_match(
        fn_leg(xc2, wc2, bc2),
        torch.ops.aten._convolution.default(
            xc2,
            wc2,
            bc2,
            [1, 1],
            [1, 1],
            [1, 1],
            False,
            [0, 0],
            1,
            False,
            False,
            True,
            True,
        ),
    )

    fn_sc2, _ = compile_native(
        lambda inp, wt, b: torch.ops.aten._slow_conv2d_forward.default(
            inp, wt, [3, 4], b, [1, 1], [1, 1]
        ),
        use_inductor=False,
    )
    assert_match(
        fn_sc2(xc2, wc2, bc2),
        torch.ops.aten._slow_conv2d_forward.default(
            xc2, wc2, [3, 4], bc2, [1, 1], [1, 1]
        ),
    )

    wt_tr = torch.randn(2, 3, 3, 3)
    fn_tr2, _ = compile_native(
        lambda inp, wt, b: torch.ops.aten.slow_conv_transpose2d.default(
            inp, wt, [3, 3], b, [2, 2], [1, 1], [1, 1], [1, 1]
        ),
        use_inductor=False,
    )
    assert_match(
        fn_tr2(xc2, wt_tr, bc2),
        torch.ops.aten.slow_conv_transpose2d.default(
            xc2, wt_tr, [3, 3], bc2, [2, 2], [1, 1], [1, 1], [1, 1]
        ),
    )

    xtbc = torch.randn(5, 2, 3)
    wtbc = torch.randn(3, 3, 4)
    btbc = torch.randn(4)
    fn_tbc, _ = compile_native(
        lambda inp, wt, b: torch.ops.aten.conv_tbc.default(inp, wt, b, 1),
        use_inductor=False,
    )
    assert_match(
        fn_tbc(xtbc, wtbc, btbc),
        torch.ops.aten.conv_tbc.default(xtbc, wtbc, btbc, 1),
    )


if __name__ == "__main__":
    test_legacy_and_backward_convolutions()
    print("PASS: test_convolution_backward")
