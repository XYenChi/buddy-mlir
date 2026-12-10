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
# Batched real and complex QR, Cholesky and LU factorizations.
#
# REQUIRES: buddy-lapack, torch-lapack
# RUN: %PYTHON %s

import torch
from Inputs.aten_test_utils import (
    assert_runtime_error,
    compile_native,
)

_ATEN = torch.ops.aten


def run_qr_cholesky_lu():
    dtypes = (torch.float32, torch.float64, torch.complex64, torch.complex128)
    tols = {
        torch.float32: (1e-4, 1e-4),
        torch.float64: (1e-10, 1e-10),
        torch.complex64: (2e-4, 2e-4),
        torch.complex128: (1e-10, 1e-10),
    }

    # QR family: geqrf, orgqr, linalg_householder_product, ormqr, linalg_qr.
    for dtype in dtypes:
        rtol, atol = tols[dtype]
        torch.manual_seed(11)
        for shape in ((5, 3), (3, 5), (2, 4, 3)):
            a = torch.randn(shape, dtype=dtype)
            m, n = shape[-2], shape[-1]
            k = min(m, n)

            fn_geqrf, _ = compile_native(lambda x: _ATEN.geqrf.default(x))
            qr_got, tau_got = fn_geqrf(a)
            h_in = qr_got if m >= n else qr_got[..., :, :k].contiguous()

            fn_hp, _ = compile_native(
                lambda q_in, t_in: torch.linalg.householder_product(q_in, t_in)
            )
            q_got = fn_hp(h_in, tau_got)
            r_got = torch.triu(qr_got[..., :k, :])
            torch.testing.assert_close(q_got @ r_got, a, rtol=rtol, atol=atol)
            eye_k = torch.eye(k, dtype=dtype).expand(*shape[:-2], k, k)
            torch.testing.assert_close(
                q_got.mH @ q_got, eye_k, rtol=rtol, atol=atol
            )

            # orgqr & .out
            fn_org, _ = compile_native(
                lambda q_in, t_in: torch.orgqr(q_in, t_in)
            )
            torch.testing.assert_close(
                fn_org(h_in, tau_got), q_got, rtol=rtol, atol=atol
            )

            # ormqr across left=True/False and transpose=False/True
            for left in (True, False):
                c_shape = (*shape[:-2], m, 2) if left else (*shape[:-2], 2, m)
                c_mat = torch.randn(c_shape, dtype=dtype)
                for trans in (False, True):
                    fn_orm, _ = compile_native(
                        lambda q_in, t_in, c_in, lf=left, tr=trans: torch.ormqr(
                            q_in, t_in, c_in, left=lf, transpose=tr
                        )
                    )
                    # Build full M x M Q via householder_product on padded QR
                    fn_qr_full, _ = compile_native(
                        lambda x: torch.linalg.qr(x, mode="complete")
                    )
                    q_full, r_full = fn_qr_full(a)
                    torch.testing.assert_close(
                        q_full @ r_full, a, rtol=rtol, atol=atol
                    )
                    # Compare ormqr against explicit Q_fullFromGeqrf
                    q_pad = torch.zeros((*shape[:-2], m, m), dtype=dtype)
                    q_pad[..., :, :k] = qr_got[..., :, :k]
                    q_from_geqrf = torch.linalg.householder_product(
                        q_pad, tau_got
                    )
                    op_q = (
                        (
                            q_from_geqrf.mH
                            if dtype.is_complex
                            else q_from_geqrf.mT
                        )
                        if trans
                        else q_from_geqrf
                    )
                    expected_orm = (op_q @ c_mat) if left else (c_mat @ op_q)
                    torch.testing.assert_close(
                        fn_orm(qr_got, tau_got, c_mat),
                        expected_orm,
                        rtol=rtol,
                        atol=atol,
                    )

            for mode in ("reduced", "complete", "r"):
                fn_qr, _ = compile_native(
                    lambda x, md=mode: torch.linalg.qr(x, mode=md)
                )
                qg, rg = fn_qr(a)
                qr_ref_q, qr_ref_r = torch.linalg.qr(a, mode=mode)
                assert qg.shape == qr_ref_q.shape
                assert rg.shape == qr_ref_r.shape
                if mode == "r":
                    assert qg.shape == (0,)
                else:
                    torch.testing.assert_close(qg @ rg, a, rtol=rtol, atol=atol)
                    q_cols = qg.shape[-1]
                    eye_q = torch.eye(q_cols, dtype=dtype).expand(
                        *shape[:-2], q_cols, q_cols
                    )
                    torch.testing.assert_close(
                        qg.mH @ qg, eye_q, rtol=rtol, atol=atol
                    )

            # linalg_qr.out
            fn_qr_out, _ = compile_native(
                lambda x, qo, ro: torch.linalg.qr(
                    x, mode="reduced", out=(qo, ro)
                )
            )
            qo_buf = torch.empty((*shape[:-2], m, k), dtype=dtype)
            ro_buf = torch.empty((*shape[:-2], k, n), dtype=dtype)
            fn_qr_out(a, qo_buf, ro_buf)
            torch.testing.assert_close(qo_buf @ ro_buf, a, rtol=rtol, atol=atol)

    # Batched real/complex Cholesky, cholesky_ex, cholesky_solve, cholesky_inverse.
    for dtype in dtypes:
        rtol, atol = tols[dtype]
        torch.manual_seed(23)
        raw = torch.randn((2, 4, 4), dtype=dtype)
        spd = raw @ raw.mH + 4.0 * torch.eye(4, dtype=dtype)
        rhs = torch.randn((2, 4, 3), dtype=dtype)
        for upper in (False, True):
            fn_chol, _ = compile_native(
                lambda x, up=upper: torch.linalg.cholesky(x, upper=up)
            )
            chol_g = fn_chol(spd)
            chol_r = torch.linalg.cholesky(spd, upper=upper)
            torch.testing.assert_close(chol_g, chol_r, rtol=rtol, atol=atol)

            fn_cs, _ = compile_native(
                lambda b, c, up=upper: torch.cholesky_solve(b, c, upper=up)
            )
            torch.testing.assert_close(
                fn_cs(rhs, chol_r),
                torch.cholesky_solve(rhs, chol_r, upper=upper),
                rtol=rtol,
                atol=atol,
            )

            fn_cso, _ = compile_native(
                lambda b, c, o, up=upper: torch.cholesky_solve(
                    b, c, upper=up, out=o
                )
            )
            cso_buf = torch.empty_like(rhs)
            fn_cso(rhs, chol_r, cso_buf)
            torch.testing.assert_close(
                cso_buf,
                torch.cholesky_solve(rhs, chol_r, upper=upper),
                rtol=rtol,
                atol=atol,
            )

            fn_ci, _ = compile_native(
                lambda c, up=upper: torch.cholesky_inverse(c, upper=up)
            )
            torch.testing.assert_close(
                fn_ci(chol_r),
                torch.cholesky_inverse(chol_r, upper=upper),
                rtol=rtol,
                atol=atol,
            )

    bad_spd = torch.tensor([[1.0, 2.0], [2.0, 1.0]], dtype=torch.float64)
    fn_cex_f, _ = compile_native(
        lambda x: torch.linalg.cholesky_ex(x, check_errors=False)
    )
    _, info_bad = fn_cex_f(bad_spd)
    assert int(info_bad.item()) > 0
    fn_cex_t, _ = compile_native(
        lambda x: torch.linalg.cholesky_ex(x, check_errors=True)
    )
    assert_runtime_error(fn_cex_t, bad_spd)
    fn_chol_err, _ = compile_native(lambda x: torch.linalg.cholesky(x))
    assert_runtime_error(fn_chol_err, bad_spd)

    # LU solve, solve_ex, lu_solve (left/adjoint), tensorsolve, det, slogdet.
    for dtype in dtypes:
        rtol, atol = tols[dtype]
        torch.manual_seed(37)
        a = torch.randn((2, 4, 4), dtype=dtype) + 3.0 * torch.eye(
            4, dtype=dtype
        )
        b_mat = torch.randn((2, 4, 3), dtype=dtype)
        b_vec = torch.randn((2, 4), dtype=dtype)
        b_right = torch.randn((2, 3, 4), dtype=dtype)

        fn_sv, _ = compile_native(lambda x, y: torch.linalg.solve(x, y))
        torch.testing.assert_close(
            fn_sv(a, b_mat),
            torch.linalg.solve(a, b_mat),
            rtol=rtol,
            atol=atol,
        )
        torch.testing.assert_close(
            fn_sv(a, b_vec),
            torch.linalg.solve(a, b_vec),
            rtol=rtol,
            atol=atol,
        )
        fn_svr, _ = compile_native(
            lambda x, y: torch.linalg.solve(x, y, left=False)
        )
        torch.testing.assert_close(
            fn_svr(a, b_right),
            torch.linalg.solve(a, b_right, left=False),
            rtol=rtol,
            atol=atol,
        )

        lu, piv = torch.linalg.lu_factor(a)
        for left in (True, False):
            rhs_lu = b_mat if left else b_right
            for adj in (False, True):
                fn_lus, _ = compile_native(
                    lambda f, p, r, lf=left, ad=adj: torch.linalg.lu_solve(
                        f, p, r, left=lf, adjoint=ad
                    )
                )
                torch.testing.assert_close(
                    fn_lus(lu, piv, rhs_lu),
                    torch.linalg.lu_solve(
                        lu, piv, rhs_lu, left=left, adjoint=adj
                    ),
                    rtol=rtol,
                    atol=atol,
                )

        fn_det, _ = compile_native(lambda x: torch.linalg.det(x))
        torch.testing.assert_close(
            fn_det(a), torch.linalg.det(a), rtol=rtol, atol=atol
        )
        fn_sdet, _ = compile_native(lambda x: torch.linalg.slogdet(x))
        sg, lg = fn_sdet(a)
        sr, lr = torch.linalg.slogdet(a)
        torch.testing.assert_close(sg, sr, rtol=rtol, atol=atol)
        torch.testing.assert_close(lg, lr, rtol=rtol, atol=atol)

    # tensorsolve with default dims and permuted dims.
    torch.manual_seed(41)
    ts_a = torch.randn(2, 3, 6, dtype=torch.float64) + torch.eye(
        6, dtype=torch.float64
    ).reshape(2, 3, 6)
    ts_b = torch.randn(2, 3, dtype=torch.float64)
    fn_ts, _ = compile_native(lambda x, y: torch.linalg.tensorsolve(x, y))
    torch.testing.assert_close(
        fn_ts(ts_a, ts_b),
        torch.linalg.tensorsolve(ts_a, ts_b),
        rtol=1e-10,
        atol=1e-10,
    )

    sing = torch.tensor([[1.0, 2.0], [2.0, 4.0]], dtype=torch.float64)
    rhs_s = torch.tensor([[1.0], [3.0]], dtype=torch.float64)
    fn_sex, _ = compile_native(
        lambda x, y: torch.linalg.solve_ex(x, y, check_errors=False)
    )
    _, s_info = fn_sex(sing, rhs_s)
    assert int(s_info.item()) > 0
    fn_s_err, _ = compile_native(lambda x, y: torch.linalg.solve(x, y))
    assert_runtime_error(fn_s_err, sing, rhs_s)

    print("PASS qr_cholesky_lu")


if __name__ == "__main__":
    run_qr_cholesky_lu()
    print("PASS: test_linalg_factorizations")
