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

## Check new PyTorch releases in CI

The PyTorch release ATen coverage workflow polls the latest stable PyTorch
release daily. It resolves the release tag to a commit and reuses the Buddy
Linux x64 build job with a CPU wheel constrained to that release version.

The audit regenerates the catalog from that commit and tests every entry in
graph and strict numeric modes. Its Actions artifact contains the manifest,
individual results, logs, and a summary of native schema changes against the
checked-in catalog. A complete report can include failed or skipped overloads.
Infrastructure errors and incomplete results leave diagnostics and are retried
on a later scheduled run.

Scheduled runs skip a release when its complete report is still available on
the same branch. Deleting or expiring that artifact makes the release eligible
for another check. Use **Run workflow** in Actions to repeat the latest release
audit regardless of existing reports.

GitHub runs schedules from the default branch. The audit job needs a Linux x64
self-hosted runner with the same environment as Buddy's build CI. Forks can
enable Actions on their default branch and provide a matching runner.
