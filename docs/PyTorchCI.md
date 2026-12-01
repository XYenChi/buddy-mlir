# PyTorch release series in CI

`.github/pytorch-versions.json` lists the three release series covered by CI,
newest first. Each entry is a major and minor version. For example, `2.15`
requests `torch==2.15.*`. The installer selects a stable patch compatible with
the Python version, platform, package index and other dependencies. CI checks
the imported version before running tests and logs the exact version it used.

The compatibility workflow runs the same checks on Ubuntu CPU and native
GitHub-hosted macOS. Each platform installs the full project requirements with
the first selected series, then tests all selected series in isolated CPU
environments. Every series result records the actual imported version and
numerical checks. Each platform uploads its own results and removes its temporary environments.

The portable entry is `bash .github/scripts/smoke_pytorch.sh <empty-evidence-dir>`.
It accepts the optional `PYTORCH_VERSIONS_OVERRIDE` JSON array and stores its
disposable virtualenvs separately under `RUNNER_TEMP`. The compatibility workflow calls this script on both platforms.

The full Buddy build runs `check-buddy` for the first series and the Python frontend
and BuddyJIT targets for the remaining series. RISC-V builds use the Ruyi
package index.

For a manual run, set `pytorch_versions` to a JSON array such as
`["2.15","2.13"]` to test one to three series. Leaving the input empty uses all
three configured series. Update the list when changing the coverage window.
Print the current selection locally with
`python .github/scripts/pytorch_versions.py --format lines`.
