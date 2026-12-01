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
