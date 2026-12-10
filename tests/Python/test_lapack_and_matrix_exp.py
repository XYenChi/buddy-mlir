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
# Bunch-Kaufman LDL, nonsymmetric eig/eigvals and matrix_exp.
#
# REQUIRES: buddy-lapack, torch-lapack
# RUN: %PYTHON %s

import torch
from Inputs.aten_test_utils import (
    assert_runtime_error,
    compile_native,
)

_ATEN = torch.ops.aten


def _sort_complex_vec(v: torch.Tensor) -> torch.Tensor:
    """Sort complex eigenvectors by rounded (real, imag), as ATen does not."""
    flat = v.reshape(-1, v.shape[-1])
    out = []
    for row in flat:
        keys = sorted(
            range(row.numel()),
            key=lambda i: (
                round(float(row[i].real.item()), 4),
                round(float(row[i].imag.item()), 4),
            ),
        )
        out.append(row[torch.tensor(keys, dtype=torch.int64)])
    return torch.stack(out, dim=0).reshape(v.shape)


def run_ldl_eig_matrix_exp():
    dtypes = (torch.float32, torch.float64, torch.complex64, torch.complex128)
    tols = {
        torch.float32: (2e-4, 2e-4),
        torch.float64: (1e-10, 1e-10),
        torch.complex64: (3e-4, 3e-4),
        torch.complex128: (1e-10, 1e-10),
    }

    # Bunch-Kaufman LDL factor / factor_ex / solve (including indefinite!).
    for dtype in dtypes:
        rtol, atol = tols[dtype]
        torch.manual_seed(53)
        raw = torch.randn((2, 4, 4), dtype=dtype)
        # Indefinite symmetric / Hermitian matrices!
        sym = raw + raw.mT
        herm = raw + raw.mH
        b_rhs = torch.randn((2, 4, 3), dtype=dtype)
        b_single = torch.randn((4, 2), dtype=dtype)

        for herm_flag, mat in (
            [(False, sym), (True, herm)] if dtype.is_complex else [(False, sym)]
        ):
            fn_ldlf, _ = compile_native(
                lambda x, h=herm_flag: torch.linalg.ldl_factor(x, hermitian=h)
            )
            ld_g, piv_g = fn_ldlf(mat)
            ld_r, piv_r = torch.linalg.ldl_factor(mat, hermitian=herm_flag)
            torch.testing.assert_close(ld_g, ld_r, rtol=rtol, atol=atol)
            assert torch.equal(piv_g, piv_r)

            fn_ldls, _ = compile_native(
                lambda f, p, y, h=herm_flag: torch.linalg.ldl_solve(
                    f, p, y, hermitian=h
                )
            )
            sol_g = fn_ldls(ld_g, piv_g, b_rhs)
            sol_r = torch.linalg.ldl_solve(
                ld_r, piv_r, b_rhs, hermitian=herm_flag
            )
            torch.testing.assert_close(sol_g, sol_r, rtol=rtol, atol=atol)
            torch.testing.assert_close(mat @ sol_g, b_rhs, rtol=rtol, atol=atol)

            # Broadcasted batch dims in ldl_solve (.default and .out).
            sol_bc = fn_ldls(ld_g, piv_g, b_single)
            torch.testing.assert_close(
                sol_bc,
                torch.linalg.ldl_solve(
                    ld_r, piv_r, b_single, hermitian=herm_flag
                ),
                rtol=rtol,
                atol=atol,
            )
            fn_ldlso, _ = compile_native(
                lambda f, p, y, o, h=herm_flag: torch.linalg.ldl_solve(
                    f, p, y, hermitian=h, out=o
                )
            )
            out_bc = torch.empty((2, 4, 2), dtype=dtype)
            fn_ldlso(ld_g, piv_g, b_single, out_bc)
            torch.testing.assert_close(out_bc, sol_bc, rtol=rtol, atol=atol)

    sing_sym = torch.zeros((3, 3), dtype=torch.float64)
    fn_ldlex_f, _ = compile_native(
        lambda x: torch.linalg.ldl_factor_ex(x, check_errors=False)
    )
    _, _, ldl_info = fn_ldlex_f(sing_sym)
    assert int(ldl_info.item()) > 0
    fn_ldlex_t, _ = compile_native(
        lambda x: torch.linalg.ldl_factor_ex(x, check_errors=True)
    )
    assert_runtime_error(fn_ldlex_t, sing_sym)
    fn_ldlf_err, _ = compile_native(lambda x: torch.linalg.ldl_factor(x))
    assert_runtime_error(fn_ldlf_err, sing_sym)

    # Nonsymmetric linalg_eig & linalg_eigvals (including complex pairs).
    for dtype in dtypes:
        rtol, atol = tols[dtype]
        cdtype = (
            torch.complex64
            if dtype in (torch.float32, torch.complex64)
            else torch.complex128
        )
        torch.manual_seed(61)
        if dtype.is_complex:
            mat = torch.randn((2, 4, 4), dtype=dtype)
        else:
            # Include rotation blocks to force complex-conjugate eigenpairs!
            rot = torch.tensor(
                [
                    [0.5, -2.0, 0.3, 0.1],
                    [2.0, 0.5, -0.2, 0.4],
                    [0.0, 0.1, -1.5, 0.7],
                    [0.2, 0.0, 0.0, 3.0],
                ],
                dtype=dtype,
            )
            mat = torch.stack([rot, rot.T + 0.25 * torch.eye(4, dtype=dtype)])

        fn_ev, _ = compile_native(lambda x: torch.linalg.eigvals(x))
        ev_g = fn_ev(mat)
        ev_r = torch.linalg.eigvals(mat)
        torch.testing.assert_close(
            _sort_complex_vec(ev_g),
            _sort_complex_vec(ev_r),
            rtol=rtol,
            atol=atol,
        )

        fn_eig, _ = compile_native(lambda x: torch.linalg.eig(x))
        w_g, v_g = fn_eig(mat)
        w_r, _ = torch.linalg.eig(mat)
        torch.testing.assert_close(
            _sort_complex_vec(w_g),
            _sort_complex_vec(w_r),
            rtol=rtol,
            atol=atol,
        )
        mat_c = mat.to(cdtype)
        torch.testing.assert_close(
            mat_c @ v_g,
            v_g * w_g.unsqueeze(-2),
            rtol=rtol,
            atol=atol,
        )
        col_norms = torch.linalg.vector_norm(v_g, dim=-2)
        torch.testing.assert_close(
            col_norms,
            torch.ones_like(col_norms),
            rtol=rtol,
            atol=atol,
        )

        # .out overloads for eig and eigvals
        fn_eig_out, _ = compile_native(
            lambda x, wo, vo: torch.linalg.eig(x, out=(wo, vo))
        )
        wo_b = torch.empty_like(w_g)
        vo_b = torch.empty_like(v_g)
        fn_eig_out(mat, wo_b, vo_b)
        torch.testing.assert_close(
            mat_c @ vo_b, vo_b * wo_b.unsqueeze(-2), rtol=rtol, atol=atol
        )

    # Matrix exponential linalg_matrix_exp (.default and .out) across norms.
    for dtype in dtypes:
        rtol, atol = tols[dtype]
        torch.manual_seed(71)
        fn_me, _ = compile_native(lambda x: torch.linalg.matrix_exp(x))
        fn_meo, _ = compile_native(
            lambda x, o: _ATEN.linalg_matrix_exp.out(x, out=o)
        )
        for scale in (0.05, 1.2, 6.5):
            mat = scale * torch.randn((2, 4, 4), dtype=dtype)
            torch.testing.assert_close(
                fn_me(mat),
                torch.linalg.matrix_exp(mat),
                rtol=rtol,
                atol=atol,
            )
            me_buf = torch.empty_like(mat)
            fn_meo(mat, me_buf)
            torch.testing.assert_close(
                me_buf,
                torch.linalg.matrix_exp(mat),
                rtol=rtol,
                atol=atol,
            )

        empty_m = torch.empty((0, 3, 3), dtype=dtype)
        fn_me_e, _ = compile_native(lambda x: torch.linalg.matrix_exp(x))
        assert fn_me_e(empty_m).shape == (0, 3, 3)

    print("PASS ldl_eig_matrix_exp")


if __name__ == "__main__":
    run_ldl_eig_matrix_exp()
    print("PASS: test_lapack_and_matrix_exp")
