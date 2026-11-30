# macOS ARM64 CI runner

The ARM64 jobs in `TestBuild.yml` and `test-example.yml` use a self-hosted
runner with the `arm64` label. It must run **macOS 14 or newer** with a native
ARM64 Python 3.12 environment. The current PyTorch 2.15.0 and 2.14.1 wheels
for this environment have the `macosx_14_0_arm64` deployment tag.

The previously observed runner used macOS 12 (Darwin 21.6). Its operating
system must be upgraded, or the job moved to a supported ARM64 Mac. Changing
the package index cannot make those wheels run on macOS 12. Do not override
`MACOSX_DEPLOYMENT_TARGET` or force incompatible wheel tags on that machine.
The composite build action checks the real `sw_vers` result before installing
dependencies, so an old runner now fails with an explicit upgrade message.

## After upgrading the runner

1. Confirm `sw_vers -productVersion` reports at least 14 and `uname -m`
   reports `arm64`. Update Xcode Command Line Tools for the upgraded OS and
   verify `xcrun --find clang` succeeds.
2. Verify native Homebrew tools are available, including CMake, Ninja,
   ccache, libomp, libpng and FlatBuffers. The existing action expects
   ccache under `/opt/homebrew/opt/ccache/libexec`.
3. Restart the self-hosted runner service and retain its `arm64` label.
   `setup-uv` provisions the workflow's Python 3.12 virtual environment.
4. Dispatch both build and example workflows on the revision containing this
   fix. A new LLVM cache key includes the local patch set and application
   script, so the first run rebuilds LLVM and runs `check-clang`, `check-mlir`
   and `check-openmp` before marking that cache ready.
5. Require the LLVM checks, Buddy build, all configured PyTorch-version tests
   and model example tests to complete successfully. ARM64 failures are no
   longer ignored at either step or job level.

For a quick dependency check in a fresh native Python 3.12 virtual environment:

```bash
uv pip install --torch-backend cpu -r requirements.txt
uv pip install --force-reinstall --torch-backend cpu 'torch==2.15.0'
python -c 'import platform, torch; print(platform.mac_ver(), platform.machine(), torch.__version__)'
```

The original CPU-index installation command resolves on macOS 14; its index
configuration is retained. Resolution dry-runs performed on another OS do not
replace installation, imports or full tests on the upgraded Mac.

## LLVM test compatibility patch

`patches/llvm/0001-math-sincos-fold-printing.patch` fixes two textual f32
`math.sincos` expectations. Host libm can produce adjacent f32 values for
`sin(1)`, causing MLIR to print decimal or scientific notation. Both tightly
bounded forms are accepted; the compiler and runtime calculations are
unchanged. See `patches/llvm/README.md` for the patch's scope and removal rule.
