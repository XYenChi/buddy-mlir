# ATen coverage catalog

`aten_coverage_catalog.json` lists the native ATen overloads in a pinned
PyTorch source revision. It also keeps legacy overloads named by the curated
lit batches. Each row records its origin in `schema_origin`.
The revision and hashes of the PyTorch schema inputs are recorded in
`aten_coverage_catalog_source.json`.

Refresh the catalog and the unique-operator index together using a local
PyTorch checkout and a Python environment with PyYAML. Use the full commit
SHA of the checkout. Building or installing PyTorch is unnecessary for
generation. The generator checks the Git revision and verifies that the
schema inputs and torchgen are clean.

```sh
PYTORCH=/path/to/pytorch
python tests/Python/AtenOpsCoverage/generate_aten_coverage_catalog.py \
  --pytorch-source "$PYTORCH" \
  --pytorch-revision "$(git -C "$PYTORCH" rev-parse HEAD)"
```

The generator uses the checkout's torchgen parser in a fresh Python process.
It records full generated schemas and preserves existing test metadata for
curated overloads.

`run_aten_coverage.py --scope all` selects the entire catalog and uses curated
input templates where available. Each coverage scope uses workers that record
a native crash against the active overload and continue with the remaining
entries. Workers start each overload with a fresh Dynamo compiler. Manifests
record the curated template hashes and dtype setting used by the run.

The runner builds inputs from the installed PyTorch schema. An overload unavailable in
that installation produces a skip
and stays in the selected denominator. With `--scope unique`, the runner
selects one overload per operator name. The checked-in
`aten_coverage_by_*.json` files are historical run results.

## Resume an isolated numeric run

`run_unique_numeric_isolated.py` resumes from the JSONL path selected by
`--out`. The adjacent manifest records the selected overloads, coverage
code, and SHA-256 hashes of the selected Buddy Python frontend and native
libraries in the Buddy, LLVM/MLIR, and PyTorch build or package locations.
It also records resolved symlink targets and loader overrides. One launcher
can write to a result path at a time.
A rebuild can invalidate the manifest even when the paths and installed
PyTorch version are unchanged.

Use `--fresh` or a new `--out` path after a manifest mismatch, including a
manifest written before native fingerprints were recorded. If an input
changes during execution, the JSONL is retained for inspection and its
manifest is removed to prevent accidental resume.

## Check new PyTorch releases in CI

The PyTorch release ATen coverage workflow polls the latest stable PyTorch
release daily. It resolves the release tag to a commit and reuses the Buddy
Linux x64 build job with a CPU wheel constrained to that release version.

The audit writes the release catalog to its report directory and tests every
entry in graph and strict numeric modes. The checked-in catalog supplies the
baseline and curated metadata. The Actions artifact contains the manifest,
individual results, logs, and a summary of native schema changes against that
baseline. A complete report can include failed or skipped overloads.
An invalid result status makes the audit incomplete. The diagnostics list the
affected overloads and display the coverage rate as N/A. Infrastructure
errors and incomplete results are retried on a later scheduled run.

Scheduled runs skip an already published release while the checked-in catalog
still matches its release summary. Otherwise they reuse the newest complete
artifact for the same release, report format, branch, and baseline catalog.
When no matching artifact is available, the release is audited again.
Use **Run workflow** in Actions to refresh coverage for the latest release,
including a release that was already published.

GitHub runs schedules from the default branch. The audit job needs a Linux x64
self-hosted runner with the same environment as Buddy's build CI. Forks can
enable Actions on their default branch and provide a matching runner.

### Open a pull request with the results

To enable publishing, set the repository Actions variable
`ATEN_CATALOG_PUBLISH` to `true` after the workflow lands on the default branch.
On that branch, the workflow uses `automation/pytorch-aten-release` to open or
update a pull request against the default branch. The publish job verifies the
audit inputs and the baseline catalog before preparing changes. If the default
branch advances during the run, publication waits for a run on its new head.
An unpublished release can reuse its existing complete report on a later
scheduled run when the catalog baseline still matches.

The PR contains the generated catalog, unique operator index, source metadata,
and `aten_release_summary.json`. The summary records the audited revisions,
native schema changes, graph and numeric pass/fail/skip counts, and strict JIT
value coverage. The PR links to the Actions run for individual results and logs.

The publish job uses the repository's `PAT_TOKEN` if available, following
SyncBots. With the fallback `GITHUB_TOKEN`, the repository must allow GitHub
Actions to create pull requests, and a maintainer may need to approve the PR's
workflow runs. A run in a fork targets that fork's default branch.
