# ===- linalg_decompositions.py -----------------------------------------------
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
# ===----------------------------------------------------------------------===
#
# Functional ATen decompositions for linear algebra and dynamic-offset narrow
# operators.
#
# ===----------------------------------------------------------------------===

import torch

_ATEN = torch.ops.aten

# Higham (2005) / Al-Mohy & Higham (2009) [13/13] Pade coefficients for exp(A).
_PADE13_B = (
    64764752532480000.0,
    32382376266240000.0,
    7771770303897600.0,
    1187353796428800.0,
    129060195264000.0,
    10559470521600.0,
    670442572800.0,
    33522128640.0,
    1323241920.0,
    40840800.0,
    960960.0,
    16380.0,
    182.0,
    1.0,
)
_THETA_13_F64 = 5.371920351148152
_THETA_13_F32 = 1.495585217958292e-00  # conservative scaling threshold for f32


def _copy_out(dst: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    dst.copy_(src)
    return dst


def _linalg_check_errors(
    info: torch.Tensor, api_name: str, *, is_matrix: bool = True
) -> None:
    if info.numel() == 0:
        return None
    _ATEN._assert_async.msg(
        torch.all(info == 0),
        f"{api_name}: The factorization could not be completed because the input is not invertible.",
    )
    return None


def _linalg_solve_ex(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    left: bool = True,
    check_errors: bool = False,
):
    a_batch = A.shape[:-2]
    n = A.shape[-1]
    vector_rhs = left and B.ndim == A.ndim - 1
    b_work = B.unsqueeze(-1) if vector_rhs else B
    b_batch = b_work.shape[:-2]
    batch = torch.broadcast_shapes(a_batch, b_batch)

    a_exp = A.expand(*batch, n, n).contiguous()
    b_exp = b_work.expand(
        *batch, b_work.shape[-2], b_work.shape[-1]
    ).contiguous()

    lu, pivots, info = _ATEN.linalg_lu_factor_ex.default(
        a_exp, pivot=True, check_errors=False
    )
    if check_errors:
        _linalg_check_errors(info, "linalg.solve_ex")
    result = _ATEN.linalg_lu_solve.default(lu, pivots, b_exp, left=left)
    if vector_rhs:
        result = result.squeeze(-1)
    return result, lu, pivots, info


def _linalg_solve_ex_result(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    left: bool = True,
    check_errors: bool = False,
    result: torch.Tensor,
    LU: torch.Tensor,
    pivots: torch.Tensor,
    info: torch.Tensor,
):
    res_v, lu_v, piv_v, info_v = _linalg_solve_ex(
        A, B, left=left, check_errors=check_errors
    )
    return (
        _copy_out(result, res_v),
        _copy_out(LU, lu_v),
        _copy_out(pivots, piv_v),
        _copy_out(info, info_v),
    )


def _linalg_solve(
    A: torch.Tensor, B: torch.Tensor, *, left: bool = True
) -> torch.Tensor:
    res, _, _, info = _linalg_solve_ex(A, B, left=left, check_errors=False)
    _linalg_check_errors(info, "linalg.solve")
    return res


def _linalg_solve_out(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    left: bool = True,
    out: torch.Tensor,
) -> torch.Tensor:
    return _copy_out(out, _linalg_solve(A, B, left=left))


def _linalg_tensorsolve(
    self: torch.Tensor,
    other: torch.Tensor,
    dims=None,
) -> torch.Tensor:
    a = self
    if dims is not None:
        all_dims = list(range(a.ndim))
        moved = [d if d >= 0 else d + a.ndim for d in dims]
        kept = [d for d in all_dims if d not in moved]
        a = a.permute(*(kept + moved))
    k = other.ndim
    prod_b = other.numel()
    rhs_shape = a.shape[k:]
    a_mat = a.reshape(prod_b, -1)
    b_vec = other.reshape(prod_b)
    sol = _linalg_solve(a_mat, b_vec)
    return sol.reshape(rhs_shape)


def _linalg_tensorsolve_out(
    self: torch.Tensor,
    other: torch.Tensor,
    dims=None,
    *,
    out: torch.Tensor,
) -> torch.Tensor:
    return _copy_out(out, _linalg_tensorsolve(self, other, dims))


def _lu_pivot_sign(pivots: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    n = pivots.shape[-1]
    if n == 0:
        return torch.ones(pivots.shape[:-1], dtype=dtype, device=pivots.device)
    one_based = torch.arange(1, n + 1, dtype=pivots.dtype, device=pivots.device)
    swaps = (pivots != one_based).sum(dim=-1)
    odd = (swaps & 1) != 0
    pos = torch.ones(pivots.shape[:-1], dtype=dtype, device=pivots.device)
    return torch.where(odd, -pos, pos)


def _linalg_det_ex(A: torch.Tensor):
    n = A.shape[-1]
    if n == 0 or A.numel() == 0:
        lu = A.clone()
        piv = torch.empty(
            (*A.shape[:-2], n), dtype=torch.int32, device=A.device
        )
        det = torch.ones(A.shape[:-2], dtype=A.dtype, device=A.device)
        return det, lu, piv
    lu, pivots, info = _ATEN.linalg_lu_factor_ex.default(
        A, pivot=True, check_errors=False
    )
    diag = torch.diagonal(lu, dim1=-2, dim2=-1)
    sign = _lu_pivot_sign(pivots, A.dtype)
    det = sign * torch.prod(diag, dim=-1)
    zero = torch.zeros_like(det)
    det = torch.where(info != 0, zero, det)
    return det, lu, pivots


def _linalg_det_ex_result(
    A: torch.Tensor,
    *,
    result: torch.Tensor,
    LU: torch.Tensor,
    pivots: torch.Tensor,
):
    det_v, lu_v, piv_v = _linalg_det_ex(A)
    return (
        _copy_out(result, det_v),
        _copy_out(LU, lu_v),
        _copy_out(pivots, piv_v),
    )


def _linalg_det(A: torch.Tensor) -> torch.Tensor:
    return _linalg_det_ex(A)[0]


def _linalg_det_out(A: torch.Tensor, *, out: torch.Tensor) -> torch.Tensor:
    return _copy_out(out, _linalg_det(A))


def _linalg_slogdet_ex(A: torch.Tensor):
    n = A.shape[-1]
    real_dtype = torch.empty(0, dtype=A.dtype).real.dtype
    if n == 0 or A.numel() == 0:
        lu = A.clone()
        piv = torch.empty(
            (*A.shape[:-2], n), dtype=torch.int32, device=A.device
        )
        sign = torch.ones(A.shape[:-2], dtype=A.dtype, device=A.device)
        logabs = torch.zeros(A.shape[:-2], dtype=real_dtype, device=A.device)
        return sign, logabs, lu, piv
    lu, pivots, info = _ATEN.linalg_lu_factor_ex.default(
        A, pivot=True, check_errors=False
    )
    diag = torch.diagonal(lu, dim1=-2, dim2=-1)
    abs_diag = torch.abs(diag)
    safe_abs = torch.where(abs_diag == 0, torch.ones_like(abs_diag), abs_diag)
    unit_diag = diag / safe_abs
    piv_sign = _lu_pivot_sign(pivots, A.dtype)
    sign = piv_sign * torch.prod(unit_diag, dim=-1)
    logabs = torch.sum(torch.log(abs_diag), dim=-1)
    singular = (info != 0) | torch.any(abs_diag == 0, dim=-1)
    sign = torch.where(singular, torch.zeros_like(sign), sign)
    neg_inf = torch.full_like(logabs, float("-inf"))
    logabs = torch.where(singular, neg_inf, logabs)
    return sign, logabs, lu, pivots


def _linalg_slogdet_ex_sign(
    A: torch.Tensor,
    *,
    sign: torch.Tensor,
    logabsdet: torch.Tensor,
    LU: torch.Tensor,
    pivots: torch.Tensor,
):
    s_v, l_v, lu_v, piv_v = _linalg_slogdet_ex(A)
    return (
        _copy_out(sign, s_v),
        _copy_out(logabsdet, l_v),
        _copy_out(LU, lu_v),
        _copy_out(pivots, piv_v),
    )


def _linalg_slogdet(A: torch.Tensor):
    sign, logabs, _, _ = _linalg_slogdet_ex(A)
    return sign, logabs


def _linalg_slogdet_out(
    A: torch.Tensor, *, sign: torch.Tensor, logabsdet: torch.Tensor
):
    s_v, l_v = _linalg_slogdet(A)
    return _copy_out(sign, s_v), _copy_out(logabsdet, l_v)


def _linalg_matrix_exp(self: torch.Tensor) -> torch.Tensor:
    n = self.shape[-1]
    orig_dtype = self.dtype
    if n == 0 or self.numel() == 0:
        return self.clone()

    if orig_dtype in (torch.float16, torch.bfloat16):
        work_dtype = torch.float32
    else:
        work_dtype = orig_dtype
    A = self.to(work_dtype)
    real_dtype = torch.empty(0, dtype=work_dtype).real.dtype
    theta = _THETA_13_F64 if real_dtype == torch.float64 else _THETA_13_F32

    # Matrix 1-norm: max column sum of absolute values.
    norm1 = torch.amax(torch.sum(torch.abs(A), dim=-2), dim=-1)
    raw_s = torch.ceil(torch.log2(torch.clamp(norm1 / theta, min=1.0)))
    s = torch.where(torch.isfinite(norm1), raw_s, torch.zeros_like(raw_s))
    s_clamped = torch.clamp(s, min=0.0, max=14.0)
    scale = torch.exp2(-s_clamped).unsqueeze(-1).unsqueeze(-1)
    As = A * scale

    eye = torch.eye(n, dtype=work_dtype, device=self.device).expand_as(As)
    A2 = torch.matmul(As, As)
    A4 = torch.matmul(A2, A2)
    A6 = torch.matmul(A4, A2)

    b = _PADE13_B
    w1 = b[13] * A6 + b[11] * A4 + b[9] * A2
    w2 = b[7] * A6 + b[5] * A4 + b[3] * A2 + b[1] * eye
    U = torch.matmul(As, torch.matmul(A6, w1) + w2)

    z1 = b[12] * A6 + b[10] * A4 + b[8] * A2
    V = torch.matmul(A6, z1) + b[6] * A6 + b[4] * A4 + b[2] * A2 + b[0] * eye

    P = V + U
    Q = V - U
    X = _linalg_solve(Q, P)

    s_int = s_clamped.to(torch.int64)
    for step in range(14):
        cond = (step < s_int).unsqueeze(-1).unsqueeze(-1)
        X = torch.where(cond, torch.matmul(X, X), X)

    return X.to(orig_dtype)


def _linalg_matrix_exp_out(
    self: torch.Tensor, *, out: torch.Tensor
) -> torch.Tensor:
    return _copy_out(out, _linalg_matrix_exp(self))


def _cholesky_solve_helper(
    self: torch.Tensor, A: torch.Tensor, upper: bool
) -> torch.Tensor:
    return _ATEN.cholesky_solve.default(self, A, upper)


def _cholesky_solve_helper_out(
    self: torch.Tensor,
    A: torch.Tensor,
    upper: bool,
    *,
    out: torch.Tensor,
) -> torch.Tensor:
    return _copy_out(out, _ATEN.cholesky_solve.default(self, A, upper))


def _cholesky_solve_out(
    self: torch.Tensor,
    input2: torch.Tensor,
    upper: bool = False,
    *,
    out: torch.Tensor,
) -> torch.Tensor:
    return _copy_out(out, _ATEN.cholesky_solve.default(self, input2, upper))


def _cholesky_inverse_out(
    self: torch.Tensor, upper: bool = False, *, out: torch.Tensor
) -> torch.Tensor:
    return _copy_out(out, _ATEN.cholesky_inverse.default(self, upper))


def _linalg_cholesky_ex_L(
    self: torch.Tensor,
    *,
    upper: bool = False,
    check_errors: bool = False,
    L: torch.Tensor,
    info: torch.Tensor,
):
    l_v, info_v = _ATEN.linalg_cholesky_ex.default(
        self, upper=upper, check_errors=check_errors
    )
    if check_errors:
        _linalg_check_errors(info_v, "linalg.cholesky")
    return _copy_out(L, l_v), _copy_out(info, info_v)


def _linalg_ldl_factor(self: torch.Tensor, *, hermitian: bool = False):
    ld, pivots, info = _ATEN.linalg_ldl_factor_ex.default(
        self, hermitian=hermitian, check_errors=False
    )
    _linalg_check_errors(info, "linalg.ldl_factor")
    return ld, pivots


def _linalg_ldl_factor_out(
    self: torch.Tensor,
    *,
    hermitian: bool = False,
    LD: torch.Tensor,
    pivots: torch.Tensor,
):
    ld_v, piv_v = _linalg_ldl_factor(self, hermitian=hermitian)
    return _copy_out(LD, ld_v), _copy_out(pivots, piv_v)


def _linalg_ldl_factor_ex_out(
    self: torch.Tensor,
    *,
    hermitian: bool = False,
    check_errors: bool = False,
    LD: torch.Tensor,
    pivots: torch.Tensor,
    info: torch.Tensor,
):
    ld_v, piv_v, info_v = _ATEN.linalg_ldl_factor_ex.default(
        self, hermitian=hermitian, check_errors=False
    )
    if check_errors:
        _linalg_check_errors(info_v, "linalg.ldl_factor_ex")
    return (
        _copy_out(LD, ld_v),
        _copy_out(pivots, piv_v),
        _copy_out(info, info_v),
    )


def _linalg_ldl_solve_out(
    LD: torch.Tensor,
    pivots: torch.Tensor,
    B: torch.Tensor,
    *,
    hermitian: bool = False,
    out: torch.Tensor,
) -> torch.Tensor:
    res = _ATEN.linalg_ldl_solve.default(LD, pivots, B, hermitian=hermitian)
    return _copy_out(out, res)


def _geqrf_a(self: torch.Tensor, *, a: torch.Tensor, tau: torch.Tensor):
    a_v, tau_v = _ATEN.geqrf.default(self)
    return _copy_out(a, a_v), _copy_out(tau, tau_v)


def _orgqr(self: torch.Tensor, input2: torch.Tensor) -> torch.Tensor:
    return _ATEN.linalg_householder_product.default(self, input2)


def _orgqr_out(
    self: torch.Tensor, input2: torch.Tensor, *, out: torch.Tensor
) -> torch.Tensor:
    return _copy_out(
        out, _ATEN.linalg_householder_product.default(self, input2)
    )


def _linalg_householder_product_out(
    input: torch.Tensor, tau: torch.Tensor, *, out: torch.Tensor
) -> torch.Tensor:
    return _copy_out(out, _ATEN.linalg_householder_product.default(input, tau))


def _ormqr_out(
    self: torch.Tensor,
    input2: torch.Tensor,
    input3: torch.Tensor,
    left: bool = True,
    transpose: bool = False,
    *,
    out: torch.Tensor,
) -> torch.Tensor:
    return _copy_out(
        out, _ATEN.ormqr.default(self, input2, input3, left, transpose)
    )


def _linalg_qr_out(
    A: torch.Tensor,
    mode: str = "reduced",
    *,
    Q: torch.Tensor,
    R: torch.Tensor,
):
    q_v, r_v = _ATEN.linalg_qr.default(A, mode)
    return _copy_out(Q, q_v), _copy_out(R, r_v)


def _linalg_eig_out(
    self: torch.Tensor,
    *,
    eigenvalues: torch.Tensor,
    eigenvectors: torch.Tensor,
):
    vals, vecs = _ATEN.linalg_eig.default(self)
    return _copy_out(eigenvalues, vals), _copy_out(eigenvectors, vecs)


def _linalg_eigvals_out(
    self: torch.Tensor, *, out: torch.Tensor
) -> torch.Tensor:
    return _copy_out(out, _ATEN.linalg_eigvals.default(self))


def _narrow_default(
    self: torch.Tensor, dim: int, start: int, length: int
) -> torch.Tensor:
    ndim = self.ndim
    if ndim == 0:
        raise RuntimeError("narrow() cannot be applied to a 0-dim tensor.")
    d = dim + ndim if dim < 0 else dim
    size = self.shape[d]
    s = start + size if start < 0 else start
    return _ATEN.slice.Tensor(self, d, s, s + length, 1)


def _narrow_tensor(
    self: torch.Tensor, dim: int, start: torch.Tensor, length: int
) -> torch.Tensor:
    ndim = self.ndim
    if ndim == 0:
        raise RuntimeError("narrow() cannot be applied to a 0-dim tensor.")
    if start.ndim != 0:
        raise RuntimeError("start must be an 0-dim tensor")
    if (
        start.is_floating_point()
        or start.is_complex()
        or start.dtype == torch.bool
    ):
        raise RuntimeError("start must be an integer tensor")
    d = dim + ndim if dim < 0 else dim
    size = self.shape[d]
    length = int(length)
    if length < 0 or length > size:
        raise RuntimeError("narrow(): length must be non-negative and <= size.")
    s = start.to(torch.int64)
    s_norm = torch.where(s < 0, s + size, s)
    _ATEN._assert_async.msg(
        (s >= -size) & (s_norm >= 0) & (s_norm <= size - length),
        "start out of range",
    )
    if length == 0 or self.numel() == 0:
        return _ATEN.slice.Tensor(self, d, 0, 0, 1)
    idx = torch.arange(length, dtype=torch.int64, device=self.device) + s_norm
    return torch.index_select(self, d, idx)


def register_linalg_decompositions(table: dict) -> dict:
    entries = (
        ("_linalg_check_errors", "default", _linalg_check_errors),
        ("_linalg_solve_ex", "default", _linalg_solve_ex),
        ("_linalg_solve_ex", "result", _linalg_solve_ex_result),
        ("linalg_solve", "default", _linalg_solve),
        ("linalg_solve", "out", _linalg_solve_out),
        ("linalg_tensorsolve", "default", _linalg_tensorsolve),
        ("linalg_tensorsolve", "out", _linalg_tensorsolve_out),
        ("_linalg_det", "default", _linalg_det_ex),
        ("_linalg_det", "result", _linalg_det_ex_result),
        ("linalg_det", "default", _linalg_det),
        ("linalg_det", "out", _linalg_det_out),
        ("_linalg_slogdet", "default", _linalg_slogdet_ex),
        ("_linalg_slogdet", "sign", _linalg_slogdet_ex_sign),
        ("linalg_slogdet", "default", _linalg_slogdet),
        ("linalg_slogdet", "out", _linalg_slogdet_out),
        ("linalg_matrix_exp", "default", _linalg_matrix_exp),
        ("linalg_matrix_exp", "out", _linalg_matrix_exp_out),
        ("_cholesky_solve_helper", "default", _cholesky_solve_helper),
        ("_cholesky_solve_helper", "out", _cholesky_solve_helper_out),
        ("cholesky_solve", "out", _cholesky_solve_out),
        ("cholesky_inverse", "out", _cholesky_inverse_out),
        ("linalg_cholesky_ex", "L", _linalg_cholesky_ex_L),
        ("linalg_ldl_factor", "default", _linalg_ldl_factor),
        ("linalg_ldl_factor", "out", _linalg_ldl_factor_out),
        ("linalg_ldl_factor_ex", "out", _linalg_ldl_factor_ex_out),
        ("linalg_ldl_solve", "out", _linalg_ldl_solve_out),
        ("geqrf", "a", _geqrf_a),
        ("orgqr", "default", _orgqr),
        ("orgqr", "out", _orgqr_out),
        (
            "linalg_householder_product",
            "out",
            _linalg_householder_product_out,
        ),
        ("ormqr", "out", _ormqr_out),
        ("linalg_qr", "out", _linalg_qr_out),
        ("linalg_eig", "out", _linalg_eig_out),
        ("linalg_eigvals", "out", _linalg_eigvals_out),
        ("narrow", "default", _narrow_default),
        ("narrow", "Tensor", _narrow_tensor),
    )
    for packet_name, overload_name, fn in entries:
        packet = getattr(_ATEN, packet_name, None)
        overload = getattr(packet, overload_name, None)
        if overload is not None:
            table[overload] = fn
    return table
