//===- Eig.cpp ------------------------------------------------------------===//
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
// CPU general nonsymmetric eigendecomposition wrappers for LP64 LAPACK.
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
void sgeev_(const char *, const char *, const int *, float *, const int *,
            float *, float *, float *, const int *, float *, const int *,
            float *, const int *, int *);
void dgeev_(const char *, const char *, const int *, double *, const int *,
            double *, double *, double *, const int *, double *, const int *,
            double *, const int *, int *);
void cgeev_(const char *, const char *, const int *, C64 *, const int *, C64 *,
            C64 *, const int *, C64 *, const int *, C64 *, const int *, float *,
            int *);
void zgeev_(const char *, const char *, const int *, C128 *, const int *,
            C128 *, C128 *, const int *, C128 *, const int *, C128 *,
            const int *, double *, int *);
}

template <typename R, typename GeevFn>
static void realEigBatch(const R *input, std::complex<R> *valsOut,
                         std::complex<R> *vecsOut, int64_t batch, int64_t dim,
                         bool computeVecs, GeevFn geev) {
  if (!batch || !dim)
    return;
  if (dim > std::numeric_limits<int>::max()) {
    reportLapackInfo(workspaceOverflow);
    return;
  }
  const int n = static_cast<int>(dim);
  const int lda = std::max(n, 1);
  const int ldvl = 1;
  const int ldvr = computeVecs ? std::max(n, 1) : 1;
  const int64_t matSize = dim * dim;
  const char jobvl = 'N';
  const char jobvr = computeVecs ? 'V' : 'N';

  std::vector<R> mat(matSize);
  std::vector<R> wr(n), wi(n);
  std::vector<R> vl(1);
  std::vector<R> vr(computeVecs ? matSize : 1);

  int query = -1, info = 0;
  R wquery = 0;
  geev(&jobvl, &jobvr, &n, mat.data(), &lda, wr.data(), wi.data(), vl.data(),
       &ldvl, vr.data(), &ldvr, &wquery, &query, &info);
  if (info != 0) {
    reportLapackInfo(info);
    return;
  }
  const int lwork = workspaceSize(static_cast<double>(wquery));
  if (!lwork) {
    reportLapackInfo(workspaceOverflow);
    return;
  }
  std::vector<R> work(lwork);

  for (int64_t b = 0; b < batch; ++b, input += matSize, valsOut += dim,
               vecsOut += (computeVecs ? matSize : 0)) {
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
        mat[i + j * dim] = input[i * dim + j];
    info = 0;
    geev(&jobvl, &jobvr, &n, mat.data(), &lda, wr.data(), wi.data(), vl.data(),
         &ldvl, vr.data(), &ldvr, work.data(), &lwork, &info);
    if (info != 0) {
      reportLapackInfo(info);
      return;
    }
    for (int j = 0; j < n; ++j)
      valsOut[j] = std::complex<R>(wr[j], wi[j]);
    if (computeVecs) {
      int j = 0;
      while (j < n) {
        if (wi[j] == R(0) || j + 1 >= n) {
          for (int i = 0; i < n; ++i)
            vecsOut[i * dim + j] = std::complex<R>(vr[i + j * dim], R(0));
          ++j;
        } else {
          for (int i = 0; i < n; ++i) {
            const R re = vr[i + j * dim];
            const R im = vr[i + (j + 1) * dim];
            vecsOut[i * dim + j] = std::complex<R>(re, im);
            vecsOut[i * dim + (j + 1)] = std::complex<R>(re, -im);
          }
          j += 2;
        }
      }
    }
  }
}

template <typename C, typename GeevFn>
static void complexEigBatch(const C *input, C *valsOut, C *vecsOut,
                            int64_t batch, int64_t dim, bool computeVecs,
                            GeevFn geev) {
  if (!batch || !dim)
    return;
  if (dim > std::numeric_limits<int>::max() ||
      2 * dim > std::numeric_limits<int>::max()) {
    reportLapackInfo(workspaceOverflow);
    return;
  }
  using R = decltype(std::real(C{}));
  const int n = static_cast<int>(dim);
  const int lda = std::max(n, 1);
  const int ldvl = 1;
  const int ldvr = computeVecs ? std::max(n, 1) : 1;
  const int64_t matSize = dim * dim;
  const char jobvl = 'N';
  const char jobvr = computeVecs ? 'V' : 'N';

  std::vector<C> mat(matSize);
  std::vector<C> w(n);
  std::vector<C> vl(1);
  std::vector<C> vr(computeVecs ? matSize : 1);
  std::vector<R> rwork(2 * dim);

  int query = -1, info = 0;
  C wquery = 0;
  geev(&jobvl, &jobvr, &n, mat.data(), &lda, w.data(), vl.data(), &ldvl,
       vr.data(), &ldvr, &wquery, &query, rwork.data(), &info);
  if (info != 0) {
    reportLapackInfo(info);
    return;
  }
  const int lwork = workspaceSize(std::real(wquery));
  if (!lwork) {
    reportLapackInfo(workspaceOverflow);
    return;
  }
  std::vector<C> work(lwork);

  for (int64_t b = 0; b < batch; ++b, input += matSize, valsOut += dim,
               vecsOut += (computeVecs ? matSize : 0)) {
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
        mat[i + j * dim] = input[i * dim + j];
    info = 0;
    geev(&jobvl, &jobvr, &n, mat.data(), &lda, w.data(), vl.data(), &ldvl,
         vr.data(), &ldvr, work.data(), &lwork, rwork.data(), &info);
    if (info != 0) {
      reportLapackInfo(info);
      return;
    }
    for (int j = 0; j < n; ++j)
      valsOut[j] = w[j];
    if (computeVecs) {
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
          vecsOut[i * dim + j] = vr[i + j * dim];
    }
  }
}

extern "C" void _mlir_ciface_buddy_eig_f32(const float *a, C64 *vals, C64 *vecs,
                                           int64_t batch, int64_t n,
                                           int64_t computeVecs) {
  runLapack(
      [&] { realEigBatch(a, vals, vecs, batch, n, computeVecs != 0, sgeev_); });
}

extern "C" void _mlir_ciface_buddy_eig_f64(const double *a, C128 *vals,
                                           C128 *vecs, int64_t batch, int64_t n,
                                           int64_t computeVecs) {
  runLapack(
      [&] { realEigBatch(a, vals, vecs, batch, n, computeVecs != 0, dgeev_); });
}

extern "C" void _mlir_ciface_buddy_eig_c64(const C64 *a, C64 *vals, C64 *vecs,
                                           int64_t batch, int64_t n,
                                           int64_t computeVecs) {
  runLapack([&] {
    complexEigBatch(a, vals, vecs, batch, n, computeVecs != 0, cgeev_);
  });
}

extern "C" void _mlir_ciface_buddy_eig_c128(const C128 *a, C128 *vals,
                                            C128 *vecs, int64_t batch,
                                            int64_t n, int64_t computeVecs) {
  runLapack([&] {
    complexEigBatch(a, vals, vecs, batch, n, computeVecs != 0, zgeev_);
  });
}
