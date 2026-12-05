# macOS ARM64 CI

## Runner routing and bounded queues

macOS ARM64 jobs are isolated from the Linux (`x64`, `riscv64`) matrices so an
offline or busy Mac cannot stall or cancel Linux checks.

- **Lightweight native check (`verify-macos-arm64.yml`)**:
  - **External fork pull requests** run directly on GitHub-hosted `macos-26` with
    read-only permissions and never enter the self-hosted pool.
  - **Pushes to `main`, same-repository pull requests, and manual runs** call
    `macos-attempts.yml` (`try_hosted: true`):
    1. An Ubuntu job dispatches the hosted worker through `test-example.yml` and
       enforces a 25-minute queue deadline from child creation (requiring an
       assigned `runner_id` or started step to end queue timing). Once started,
       the hosted Mac job has a 25-minute execution timeout.
    2. If the worker is still queued at the deadline, the monitor cancels only
       that child run and waits up to five minutes for confirmation. If the
       child finishes while cancellation is in flight, its actual result is used.
    3. A passing hosted worker ends the sequence. A failed, timed-out,
       cancelled, skipped, or missing worker in a completed child triggers one
       self-hosted retry. Controller interruptions or API errors fail without
       authorizing another dispatch.
    4. The retry dispatches the same SHA to `[self-hosted, arm64]` with a
       10-minute queue deadline and a 45-minute execution timeout.
- **Full LLVM + Buddy build and examples (`TestBuild.yml`, `test-example.yml`)**:
  - Standard GitHub-hosted macOS VMs (3 vCPU, 7 GB RAM, 14 GB free SSD) cannot
    accommodate a cold LLVM/MLIR/Clang/OpenMP build plus Buddy tests or model
    weights.
  - Trusted runs (`push` to `main`, same-repository pull requests, and manual
    dispatches) call `macos-attempts.yml` (`try_hosted: false`) to dispatch
    directly to `[self-hosted, arm64]` with a 10-minute queue deadline and a
    six-hour execution timeout. External fork pull requests rely on
    `verify-macos-arm64.yml` for macOS ARM64 coverage.
  - `TestBuild.yml` keeps the macOS ARM64 build experimental via controller
    `continue-on-error`. `test-example.yml` reports queue timeouts and checkout
    or setup failures while preserving step-level tolerance on `arm64` build and
    example execution.

## Concurrency, checkout SHA, and permissions

Controllers in `macos-attempts.yml` and Mac workers share task-scoped
concurrency groups keyed by pull request number or git ref with
`cancel-in-progress: true`. Pushing a newer commit cancels both the superseded
controller and any active child worker so stale commits do not accumulate on
the self-hosted Mac pool. Manually cancelling only a queued hosted child in the
UI while leaving its parent running still exercises the self-hosted retry.

The dispatch ref selects the workflow definition (`refs/heads/<head>` on pull
requests or `github.ref` on branch/tag runs), while every worker checks out the
**parent's `github.sha`** (including the tested merge commit on a pull request).
Workflow dispatch requires `test-example.yml` on the default branch (`main`) to
define the router inputs (`fallback_task`, `fallback_sha`, `pool`, `source_key`),
so full dispatch routing takes effect once those inputs land on `main`.

Controllers require `actions: write` to dispatch and cancel child runs. Nested
reusable-workflow callers in `test-example.yml` (`build-worker`, `native-worker`)
declare the same static permission ceiling to satisfy GitHub's workflow-graph
validator, while every Mac job (`hosted` and `macos-worker`) explicitly drops
its own `permissions` to `contents: read`.

## Native smoke and LLVM patch cache keys

- **Lightweight native check (`.github/scripts/smoke_macos.sh`)**: creates a
  disposable Python 3.12 `uv` environment under `$RUNNER_TEMP`, installs CPU
  wheels from `requirements.txt`, verifies native `Darwin arm64` on macOS 14+,
  runs `float64` matmul, `torch.compile(..., backend="aot_eager", fullgraph=True)`,
  and `autograd` checks, records logs plus `torch.json`, and removes the
  temporary virtual environment on exit.
- **LLVM patch cache fingerprint (`.github/actions/ci-common/action.yml`,
  `scripts/apply_llvm_patches.sh`)**: `LLVM_BUILD_DIR` hashes the contents of
  `scripts/apply_llvm_patches.sh` together with the ordered top-level
  `patches/llvm/*.patch` files (supporting custom relative or absolute
  `LLVM_PATCH_DIR` and empty patch directories under macOS Bash 3.2 `set -u`).
  Adding, removing, or editing an LLVM patch invalidates the LLVM build cache
  even when the submodule commit is unchanged.

## Self-hosted Mac requirements

Register native Apple Silicon runners with both `self-hosted` and `arm64` labels
in **Settings -> Actions -> Runners**. Reserve this label pair for native macOS
ARM64 hosts; if Linux ARM64 runners are added later, introduce an OS-specific
label first and update all worker selectors together.

Provision macOS 14 or newer, Xcode Command Line Tools, Python 3.12, and native
Homebrew (`/opt/homebrew`) with `cmake`, `ninja`, `ccache`, `libomp`, `libpng`,
and `flatbuffers`. Verify the host before starting the runner service:

```sh
uname -sm
sw_vers -productVersion
xcrun --find clang
```

## Verifying changes

From the repository root, run:

```sh
python3 -m unittest discover -s .github/scripts/tests -p 'test_wait_macos_fallback.py'
printf 'self-hosted-runner:\n  labels: [riscv64, macos-26]\n' > "${TMPDIR:-/tmp}/buddy-actionlint.yaml"
actionlint -config-file "${TMPDIR:-/tmp}/buddy-actionlint.yaml" \
  .github/workflows/{TestBuild,test-example,verify-macos-arm64,macos-attempts}.yml
yamllint -d '{extends: relaxed, rules: {line-length: disable, truthy: disable, brackets: disable}}' \
  .github/workflows/{TestBuild,test-example,verify-macos-arm64,macos-attempts}.yml \
  .github/actions/macos-fallback/action.yml
```
