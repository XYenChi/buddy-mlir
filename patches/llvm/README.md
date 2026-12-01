# LLVM patches

`scripts/apply_llvm_patches.sh` applies these patches after checkout of the pinned
LLVM submodule. Keep each patch narrow, applicable with `git apply`, and remove it
once the equivalent fix is present in the submodule revision.

## `0001-math-sincos-fold-printing.patch`

The pinned LLVM revision `163d6a753b583aa6b216cd54da198e2769d249c6` folds
`math.sincos` through host `sinf`/`cosf`. On macOS ARM64 the observed folded f32
`sin(1)` prints as `8.414710e-01`, while the test only accepts decimal notation.
Host libm results may differ by one ULP; MLIR chooses short scientific
notation only when it round-trips to the same bits, otherwise it prints more
digits. This makes the old textual expectation platform-dependent.

The patch accepts only decimal values starting with `0.84147` or scientific
values starting with `8.4147` and exponent `-01` in the two affected f32 checks.
It retains the scalar/vector types, zero lanes, cosine checks, SSA captures and
return checks. It neither skips a test nor changes folding or runtime numerics.
The pinned test and upstream `main` still match at preparation time.

Upstream implementation: `mlir/lib/Dialect/Math/IR/MathOps.cpp`,
`mlir/lib/IR/AsmPrinter.cpp`. Original folding change:
https://github.com/llvm/llvm-project/pull/194130

The `MLIR sincos regression` workflow runs on relevant changes and can be
dispatched manually. It runs three cases from the pinned test with native
Homebrew LLVM tools and records the tool version. The checks cover both
printed forms and reject wrong values, exponents and swapped return values.
