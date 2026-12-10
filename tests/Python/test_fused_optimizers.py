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
# CPU fused optimizer lowerings: aten._fused_adam, aten._fused_adamw,
# aten._fused_sgd and aten._fused_adagrad.
#
# RUN: %PYTHON %s

import torch
from Inputs.aten_test_utils import (
    compile_native_callable,
)


def _check_fused_optimizers():
    # _fused_adam (functional, tensor_lr, out, in-place, AMP grad_scale & found_inf)
    for dtype, atol, rtol in (
        (torch.float32, 1e-6, 1e-5),
        (torch.float64, 1e-10, 1e-10),
        (torch.float16, 2e-3, 2e-3),
        (torch.bfloat16, 2e-2, 2e-2),
    ):
        p = [torch.tensor([1.25, -2.5, 0.75], dtype=dtype)]
        g = [torch.tensor([0.5, -0.75, 0.25], dtype=dtype)]
        ea = [torch.tensor([0.1, -0.2, 0.05], dtype=dtype)]
        eas = [torch.tensor([0.05, 0.08, 0.02], dtype=dtype)]
        meas = [torch.tensor([0.06, 0.07, 0.03], dtype=dtype)]
        st = [torch.tensor(2.0, dtype=torch.float32)]
        gs = torch.tensor(2.0, dtype=torch.float32)
        fi_zero = torch.tensor(0.0, dtype=torch.float32)

        def run_adam(p0, g0, ea0, eas0, meas0, st0, gs0, fi0):
            return torch.ops.aten._fused_adam.default(
                [p0],
                [g0],
                [ea0],
                [eas0],
                [meas0],
                [st0],
                lr=1e-2,
                beta1=0.9,
                beta2=0.99,
                weight_decay=0.02,
                eps=1e-6,
                amsgrad=True,
                maximize=False,
                grad_scale=gs0,
                found_inf=fi0,
            )

        compiled_adam = compile_native_callable(run_adam)
        ref = run_adam(
            p[0].clone(),
            g[0].clone(),
            ea[0].clone(),
            eas[0].clone(),
            meas[0].clone(),
            st[0].clone(),
            gs,
            fi_zero,
        )
        got = compiled_adam(
            p[0].clone(),
            g[0].clone(),
            ea[0].clone(),
            eas[0].clone(),
            meas[0].clone(),
            st[0].clone(),
            gs,
            fi_zero,
        )
        for got_group, ref_group in zip(got, ref):
            torch.testing.assert_close(
                got_group[0], ref_group[0], atol=atol, rtol=rtol
            )

    # found_inf=1.0 preserves state; also test in-place _fused_adam_ and tensor_lr
    p0 = torch.tensor([1.25, -2.5], dtype=torch.float32)
    g0 = torch.tensor([0.5, -0.75], dtype=torch.float32)
    ea0 = torch.tensor([0.1, -0.2], dtype=torch.float32)
    eas0 = torch.tensor([0.05, 0.08], dtype=torch.float32)
    meas0 = torch.tensor([0.06, 0.07], dtype=torch.float32)
    st0 = torch.tensor(3.0, dtype=torch.float32)
    lr_t = torch.tensor(1e-2, dtype=torch.float32)
    fi_one = torch.tensor(1.0, dtype=torch.float32)

    def run_adam_inplace(p_in, g_in, ea_in, eas_in, meas_in, st_in, lr_in):
        torch.ops.aten._fused_adam_.tensor_lr(
            [p_in],
            [g_in],
            [ea_in],
            [eas_in],
            [meas_in],
            [st_in],
            lr=lr_in,
            beta1=0.9,
            beta2=0.999,
            weight_decay=0.01,
            eps=1e-8,
            amsgrad=True,
            maximize=False,
        )
        return p_in, ea_in, eas_in, meas_in

    compiled_adam_inplace = compile_native_callable(run_adam_inplace)
    rp, rea, reas, rmeas = (
        p0.clone(),
        ea0.clone(),
        eas0.clone(),
        meas0.clone(),
    )
    torch.ops.aten._fused_adam_.tensor_lr(
        [rp],
        [g0.clone()],
        [rea],
        [reas],
        [rmeas],
        [st0.clone()],
        lr=lr_t,
        beta1=0.9,
        beta2=0.999,
        weight_decay=0.01,
        eps=1e-8,
        amsgrad=True,
        maximize=False,
    )
    gp, gea, geas, gmeas = (
        p0.clone(),
        ea0.clone(),
        eas0.clone(),
        meas0.clone(),
    )
    compiled_adam_inplace(
        gp, g0.clone(), gea, geas, gmeas, st0.clone(), lr_t.clone()
    )
    torch.testing.assert_close(gp, rp)
    torch.testing.assert_close(gea, rea)
    torch.testing.assert_close(geas, reas)
    torch.testing.assert_close(gmeas, rmeas)

    def run_adamw_inf(p_in, g_in, ea_in, eas_in, meas_in, st_in, fi_in):
        return torch.ops.aten._fused_adamw.default(
            [p_in],
            [g_in],
            [ea_in],
            [eas_in],
            [meas_in],
            [st_in],
            lr=2e-2,
            beta1=0.9,
            beta2=0.99,
            weight_decay=0.05,
            eps=1e-8,
            amsgrad=True,
            maximize=True,
            found_inf=fi_in,
        )[0][0]

    compiled_adamw = compile_native_callable(run_adamw_inf)
    torch.testing.assert_close(
        compiled_adamw(
            p0.clone(),
            g0.clone(),
            ea0.clone(),
            eas0.clone(),
            meas0.clone(),
            st0.clone(),
            fi_one,
        ),
        p0,
    )
    ref_adamw = run_adamw_inf(
        p0.clone(),
        g0.clone(),
        ea0.clone(),
        eas0.clone(),
        meas0.clone(),
        st0.clone(),
        torch.tensor(0.0),
    )
    got_adamw = compiled_adamw(
        p0.clone(),
        g0.clone(),
        ea0.clone(),
        eas0.clone(),
        meas0.clone(),
        st0.clone(),
        torch.tensor(0.0),
    )
    torch.testing.assert_close(got_adamw, ref_adamw)

    # _fused_sgd (functional + in-place, first_step & subsequent step, nesterov)
    mb0 = torch.tensor([0.15, -0.25], dtype=torch.float32)
    for is_first in (True, False):

        def run_sgd(p_in, g_in, mb_in, first=is_first):
            return torch.ops.aten._fused_sgd.default(
                [p_in],
                [g_in],
                [mb_in],
                weight_decay=0.05,
                momentum=0.9,
                lr=0.02,
                dampening=0.1,
                nesterov=True,
                maximize=False,
                is_first_step=first,
            )

        compiled_sgd = compile_native_callable(run_sgd)
        rp, rg, rmb = p0.clone(), g0.clone(), mb0.clone()
        torch.ops.aten._fused_sgd_.default(
            [rp],
            [rg],
            [rmb],
            weight_decay=0.05,
            momentum=0.9,
            lr=0.02,
            dampening=0.1,
            nesterov=True,
            maximize=False,
            is_first_step=is_first,
        )
        gp_list, _, gmb_list = compiled_sgd(p0.clone(), g0.clone(), mb0.clone())
        torch.testing.assert_close(gp_list[0], rp)
        torch.testing.assert_close(gmb_list[0], rmb)

    # _fused_adagrad (functional + in-place)
    ss0 = torch.tensor([0.04, 0.09], dtype=torch.float32)
    st_ada = torch.tensor(1.0, dtype=torch.float32)

    def run_adagrad(p_in, g_in, ss_in, st_in):
        return torch.ops.aten._fused_adagrad.default(
            [p_in],
            [g_in],
            [ss_in],
            [st_in],
            lr=0.05,
            lr_decay=0.01,
            weight_decay=0.02,
            eps=1e-8,
            maximize=False,
        )

    compiled_adagrad = compile_native_callable(run_adagrad)
    rp, rg, rss, rst = p0.clone(), g0.clone(), ss0.clone(), st_ada.clone()
    torch.ops.aten._fused_adagrad_.default(
        [rp],
        [rg],
        [rss],
        [rst],
        lr=0.05,
        lr_decay=0.01,
        weight_decay=0.02,
        eps=1e-8,
        maximize=False,
    )
    gp_list, _, gss_list, gst_list = compiled_adagrad(
        p0.clone(), g0.clone(), ss0.clone(), st_ada.clone()
    )
    torch.testing.assert_close(gp_list[0], rp)
    torch.testing.assert_close(gss_list[0], rss)
    torch.testing.assert_close(gst_list[0], rst)


if __name__ == "__main__":
    _check_fused_optimizers()
    print("PASS: test_fused_optimizers")
