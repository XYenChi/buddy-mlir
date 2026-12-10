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
# aten.native_dropout, aten.baddbmm, aten.addbmm and the reduction,
# group_norm and batch_norm fixes.
#
# RUN: %PYTHON %s

import math

import torch
from Inputs.aten_test_utils import (
    compile_native_callable,
)


def _check_dropout_and_scaling():
    # native_dropout.default across 0D, 2D, empty, NaN/-0.0, and float dtypes
    for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        x2d = torch.tensor([[1.5, -0.0], [float("nan"), -2.0]], dtype=dtype)
        x0d = torch.tensor(2.0, dtype=dtype)
        x_empty = torch.empty((0, 3), dtype=dtype)

        for p, train in ((0.0, True), (0.5, False), (1.0, True)):

            def run_drop(t, p_val=p, tr=train):
                return torch.ops.aten.native_dropout.default(t, p_val, tr)

            compiled_drop = compile_native_callable(run_drop)
            for sample in (x2d, x0d, x_empty):
                got_out, got_mask = compiled_drop(sample)
                ref_out, ref_mask = run_drop(sample)
                assert got_mask.dtype == ref_mask.dtype
                assert got_mask.shape == ref_mask.shape
                torch.testing.assert_close(got_out, ref_out, equal_nan=True)
                torch.testing.assert_close(got_mask, ref_mask)
                if p == 1.0 and train and sample.numel() == 4:
                    assert math.copysign(1.0, float(got_out[0, 1])) == -1.0

        # Deterministic scaled pass-through when 0 < p < 1 and train=True
        def run_drop_train(t):
            return torch.ops.aten.native_dropout.default(t, 0.25, True)

        compiled_train = compile_native_callable(run_drop_train)
        clean = torch.tensor([1.5, -3.0], dtype=dtype)
        got_out, got_mask = compiled_train(clean)
        expected = clean * (1.0 / 0.75)
        torch.testing.assert_close(got_out, expected, atol=1e-2, rtol=1e-2)
        assert got_mask.dtype == torch.bool and bool(got_mask.all())

    # native_dropout.out
    def run_drop_out(t):
        out0 = torch.empty_like(t)
        out1 = torch.empty(t.shape, dtype=torch.bool)
        torch.ops.aten.native_dropout.out(t, 0.0, True, out0=out0, out1=out1)
        return out0, out1

    t_in = torch.tensor([[1.0, -2.0], [3.0, 4.0]])
    g0, g1 = compile_native_callable(run_drop_out)(t_in)
    r0, r1 = run_drop_out(t_in)
    torch.testing.assert_close(g0, r0)
    torch.testing.assert_close(g1, r1)

    # baddbmm & addbmm with alpha/beta, beta=0 NaN-ignore, and broadcast bias
    def run_bmm_ops(a3, b3, c3, bias1d, nan_in):
        r1 = torch.baddbmm(a3, b3, c3, beta=0.5, alpha=2.0)
        r2 = torch.baddbmm(bias1d, b3, c3, beta=1.5, alpha=-0.5)
        r3 = torch.baddbmm(nan_in, b3, c3, beta=0.0, alpha=1.25)
        r4 = torch.addbmm(bias1d, b3, c3, beta=0.5, alpha=1.5)
        return r1, r2, r3, r4

    a3 = torch.randn(2, 3, 4)
    b3 = torch.randn(2, 3, 5)
    c3 = torch.randn(2, 5, 4)
    bias1d = torch.randn(4)
    nan_in = torch.full((2, 3, 4), float("nan"))
    for g_item, r_item in zip(
        compile_native_callable(run_bmm_ops)(a3, b3, c3, bias1d, nan_in),
        run_bmm_ops(a3, b3, c3, bias1d, nan_in),
    ):
        torch.testing.assert_close(g_item, r_item, atol=1e-5, rtol=1e-5)

    # Reductions / group_norm / batch_norm fixed 4-arg tosa.MulOp lowerings
    def run_reductions_and_norms(x, w, b, rm, rv):
        s = torch.ops.aten.std.default(x, True)
        v = torch.ops.aten.var.default(x, False)
        n = torch.ops.aten.norm.Scalar(x, 2.0)
        gn = torch.ops.aten.native_group_norm.default(
            x, w, b, 2, 4, 6, 2, 1e-5
        )[0]
        bn_eval = torch.ops.aten._native_batch_norm_legit.default(
            x, w, b, rm, rv, False, 0.1, 1e-5
        )[0]
        return s, v, n, gn, bn_eval

    x4d = torch.randn(2, 4, 2, 3)
    w4 = torch.randn(4)
    b4 = torch.randn(4)
    rm4 = torch.randn(4)
    rv4 = torch.rand(4) + 0.5
    for g_item, r_item in zip(
        compile_native_callable(run_reductions_and_norms)(
            x4d, w4, b4, rm4, rv4
        ),
        run_reductions_and_norms(x4d, w4, b4, rm4, rv4),
    ):
        torch.testing.assert_close(g_item, r_item, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    _check_dropout_and_scaling()
    print("PASS: test_native_dropout_and_reductions")
