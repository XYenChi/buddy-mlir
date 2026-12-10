//===- Ldl.cpp ------------------------------------------------------------===//
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//
//
// CPU Bunch-Kaufman LDL factorization and solve wrappers for LP64 LAPACK.
//
//===----------------------------------------------------------------------===//

#include "LapackStatus.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

using C64 = std::complex<float>;
using C128 = std::complex<double>;

extern "C" {
void ssytrf_(const char *, const int *, float *, const int *, int *, float *,
             const int *, int *);
void dsytrf_(const char *, const int *, double *, const int *, int *, double *,
             const int *, int *);
void csytrf_(const char *, const int *, C64 *, const int *, int *, C64 *,
             const int *, int *);
void zsytrf_(const char *, const int *, C128 *, const int *, int *, C128 *,
             const int *, int *);
void chetrf_(const char *, const int *, C64 *, const int *, int *, C64 *,
             const int *, int *);
void zhetrf_(const char *, const int *, C128 *, const int *, int *, C128 *,
             const int *, int *);

void ssytrs_(const char *, const int *, const int *, const float *, const int *,
             const int *, float *, const int *, int *);
void dsytrs_(const char *, const int *, const int *, const double *,
             const int *, const int *, double *, const int *, int *);
void csytrs_(const char *, const int *, const int *, const C64 *, const int *,
             const int *, C64 *, const int *, int *);
void zsytrs_(const char *, const int *, const int *, const C128 *, const int *,
             const int *, C128 *, const int *, int *);
void chetrs_(const char *, const int *, const int *, const C64 *, const int *,
             const int *, C64 *, const int *, int *);
void zhetrs_(const char *, const int *, const int *, const C128 *, const int *,
             const int *, C128 *, const int *, int *);
}

template <typename T, typename FactorFn>
static void ldlFactorBatch(const T *input, T *ldOut, int32_t *pivotsOut,
                           int32_t *infoOut, int64_t batch, int64_t dim,
                           bool hermitian, FactorFn factor) {
  if (!batch)
    return;
  if (!dim) {
    std::fill_n(infoOut, batch, int32_t(0));
    return;
  }
  if (dim > std::numeric_limits<int>::max()) {
    reportLapackInfo(workspaceOverflow);
    return;
  }
  const int n = static_cast<int>(dim);
  const int lda = std::max(n, 1);
  const int64_t matSize = dim * dim;
  const char uplo = 'L';
  std::vector<T> mat(matSize, T(0));
  std::vector<int> ipiv(n, 0);

  int query = -1, info = 0;
  T wquery = 0;
  factor(&uplo, &n, mat.data(), &lda, ipiv.data(), &wquery, &query, &info);
  if (info < 0) {
    reportLapackInfo(info);
    return;
  }
  const int lwork = workspaceSize(std::real(wquery));
  if (!lwork) {
    reportLapackInfo(workspaceOverflow);
    return;
  }
  std::vector<T> work(lwork);

  for (int64_t b = 0; b < batch;
       ++b, input += matSize, ldOut += matSize, pivotsOut += dim) {
    std::fill(mat.begin(), mat.end(), T(0));
    for (int j = 0; j < n; ++j) {
      mat[j + j * dim] =
          hermitian ? T(std::real(input[j * dim + j])) : input[j * dim + j];
      for (int i = j + 1; i < n; ++i)
        mat[i + j * dim] = input[i * dim + j];
    }
    info = 0;
    factor(&uplo, &n, mat.data(), &lda, ipiv.data(), work.data(), &lwork,
           &info);
    if (info < 0) {
      reportLapackInfo(info);
      return;
    }
    infoOut[b] = static_cast<int32_t>(info);
    for (int i = 0; i < n; ++i) {
      pivotsOut[i] = static_cast<int32_t>(ipiv[i]);
      for (int j = 0; j < n; ++j)
        ldOut[i * dim + j] = (i >= j) ? mat[i + j * dim] : T(0);
    }
  }
}

template <typename T, typename SolveFn>
static void ldlSolveBatch(const T *ldIn, const int32_t *pivotsIn, const T *bIn,
                          T *out, int64_t batch, int64_t dim, int64_t nrhs64,
                          SolveFn solve) {
  if (!batch || !dim || !nrhs64)
    return;
  if (dim > std::numeric_limits<int>::max() ||
      nrhs64 > std::numeric_limits<int>::max()) {
    reportLapackInfo(workspaceOverflow);
    return;
  }
  const int n = static_cast<int>(dim);
  const int nrhs = static_cast<int>(nrhs64);
  const int lda = std::max(n, 1);
  const int ldb = std::max(n, 1);
  const int64_t matSize = dim * dim;
  const int64_t rhsSize = dim * nrhs64;
  const char uplo = 'L';

  std::vector<T> ldCol(matSize, T(0));
  std::vector<T> rhsCol(rhsSize, T(0));
  std::vector<int> ipiv(n, 0);

  for (int64_t b = 0; b < batch;
       ++b, ldIn += matSize, pivotsIn += dim, bIn += rhsSize, out += rhsSize) {
    for (int i = 0; i < n; ++i) {
      ipiv[i] = static_cast<int>(pivotsIn[i]);
      for (int j = 0; j < n; ++j)
        ldCol[i + j * dim] = ldIn[i * dim + j];
      for (int k = 0; k < nrhs; ++k)
        rhsCol[i + k * dim] = bIn[i * nrhs64 + k];
    }
    int info = 0;
    solve(&uplo, &n, &nrhs, ldCol.data(), &lda, ipiv.data(), rhsCol.data(),
          &ldb, &info);
    if (info != 0) {
      reportLapackInfo(info);
      return;
    }
    for (int i = 0; i < n; ++i)
      for (int k = 0; k < nrhs; ++k)
        out[i * nrhs64 + k] = rhsCol[i + k * dim];
  }
}

extern "C" void _mlir_ciface_buddy_ldl_factor_f32(const float *a, float *ld,
                                                  int32_t *pivots,
                                                  int32_t *info, int64_t batch,
                                                  int64_t n, int64_t) {
  runLapack(
      [&] { ldlFactorBatch(a, ld, pivots, info, batch, n, false, ssytrf_); });
}

extern "C" void _mlir_ciface_buddy_ldl_factor_f64(const double *a, double *ld,
                                                  int32_t *pivots,
                                                  int32_t *info, int64_t batch,
                                                  int64_t n, int64_t) {
  runLapack(
      [&] { ldlFactorBatch(a, ld, pivots, info, batch, n, false, dsytrf_); });
}

extern "C" void _mlir_ciface_buddy_ldl_factor_c64(const C64 *a, C64 *ld,
                                                  int32_t *pivots,
                                                  int32_t *info, int64_t batch,
                                                  int64_t n,
                                                  int64_t hermitian) {
  runLapack([&] {
    if (hermitian)
      ldlFactorBatch(a, ld, pivots, info, batch, n, true, chetrf_);
    else
      ldlFactorBatch(a, ld, pivots, info, batch, n, false, csytrf_);
  });
}

extern "C" void _mlir_ciface_buddy_ldl_factor_c128(const C128 *a, C128 *ld,
                                                   int32_t *pivots,
                                                   int32_t *info, int64_t batch,
                                                   int64_t n,
                                                   int64_t hermitian) {
  runLapack([&] {
    if (hermitian)
      ldlFactorBatch(a, ld, pivots, info, batch, n, true, zhetrf_);
    else
      ldlFactorBatch(a, ld, pivots, info, batch, n, false, zsytrf_);
  });
}

extern "C" void _mlir_ciface_buddy_ldl_solve_f32(const float *ld,
                                                 const int32_t *pivots,
                                                 const float *b, float *out,
                                                 int64_t batch, int64_t n,
                                                 int64_t nrhs, int64_t) {
  runLapack(
      [&] { ldlSolveBatch(ld, pivots, b, out, batch, n, nrhs, ssytrs_); });
}

extern "C" void _mlir_ciface_buddy_ldl_solve_f64(const double *ld,
                                                 const int32_t *pivots,
                                                 const double *b, double *out,
                                                 int64_t batch, int64_t n,
                                                 int64_t nrhs, int64_t) {
  runLapack(
      [&] { ldlSolveBatch(ld, pivots, b, out, batch, n, nrhs, dsytrs_); });
}

extern "C" void
_mlir_ciface_buddy_ldl_solve_c64(const C64 *ld, const int32_t *pivots,
                                 const C64 *b, C64 *out, int64_t batch,
                                 int64_t n, int64_t nrhs, int64_t hermitian) {
  runLapack([&] {
    if (hermitian)
      ldlSolveBatch(ld, pivots, b, out, batch, n, nrhs, chetrs_);
    else
      ldlSolveBatch(ld, pivots, b, out, batch, n, nrhs, csytrs_);
  });
}

extern "C" void
_mlir_ciface_buddy_ldl_solve_c128(const C128 *ld, const int32_t *pivots,
                                  const C128 *b, C128 *out, int64_t batch,
                                  int64_t n, int64_t nrhs, int64_t hermitian) {
  runLapack([&] {
    if (hermitian)
      ldlSolveBatch(ld, pivots, b, out, batch, n, nrhs, zhetrs_);
    else
      ldlSolveBatch(ld, pivots, b, out, batch, n, nrhs, zsytrs_);
  });
}
