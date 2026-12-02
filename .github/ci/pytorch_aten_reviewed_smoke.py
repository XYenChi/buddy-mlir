"""Generate the official catalog and synthetic records for a PR plumbing test."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch

from coverage_reporting import RESULT_SCHEMA_VERSION
from run_pytorch_release_audit import (
    CATALOG,
    CATALOG_FILES,
    REPORT_VERSION,
    SUITE,
    catalog_file_hashes,
    catalog_names,
    read_json,
    schema_changes,
    verify_coverage,
)

tag = os.environ["PYTORCH_TAG"]
revision = os.environ["PYTORCH_REVISION"]
version = str(torch.__version__)
assert version == f"{tag[1:]}+cpu" and torch.version.cuda is None

artifact = Path(sys.argv[1])
artifact.mkdir()
baseline_hashes = catalog_file_hashes(SUITE)
before = read_json(CATALOG)
source_name = CATALOG_FILES[2]
baseline = read_json(SUITE / source_name)["pytorch_revision"]
subprocess.run(
    [
        sys.executable,
        str(SUITE / "generate_aten_coverage_catalog.py"),
        "--pytorch-source",
        "pytorch-release",
        "--pytorch-revision",
        revision,
    ],
    check=True,
)
after = read_json(CATALOG)
expected = catalog_names(after)
metadata = read_json(SUITE / source_name)
assert metadata["pytorch_revision"] == revision
for file in CATALOG_FILES:
    shutil.copyfile(SUITE / file, artifact / file)

catalog_hashes = catalog_file_hashes(artifact)
digest = catalog_hashes[CATALOG.name]
coverage = {}
for mode in ("graph", "numeric"):
    identity = {"comparison": "strict", "schema_version": RESULT_SCHEMA_VERSION}
    manifest = {
        **identity,
        "mode": mode,
        "catalog_sha256": digest,
        "torch_distribution": version,
        "selected": sorted(expected),
    }
    records = [
        {
            **identity,
            "name": name,
            "status": "skip",
            "evidence_kind": "publication_smoke_not_evaluated",
        }
        for name in sorted(expected)
    ]
    (artifact / f"{mode}-manifest.json").write_text(json.dumps(manifest))
    (artifact / f"{mode}.json").write_text(json.dumps(records))
    coverage[mode] = verify_coverage(
        records, manifest, expected, mode, digest, 0, version
    )

delta = schema_changes(before, after)
assert baseline == "5c4886908584029761b579af026dcfb627c84070", baseline
if tag == "v2.15.0":
    assert delta == {
        "added": [
            "_cudnn_attention_forward_no_dropout_inplace.default",
            "_philox_randint.default",
            "_philox_randint.out",
            "_philox_randint_.default",
            "_scaled_addmm.default",
            "_scaled_addmm.out",
            "_scaled_addmm_.default",
        ],
        "removed": [],
        "changed": [],
    }, delta
print(json.dumps(delta, sort_keys=True))

summary = {
    "report_version": REPORT_VERSION,
    "baseline_catalog_files_sha256": baseline_hashes,
    "catalog_files_sha256": catalog_hashes,
    "audit_status": "complete",
    "pytorch_tag": tag,
    "pytorch_source_revision": revision,
    "pytorch_runtime_version": version,
    "pytorch_runtime_revision": torch.version.git_version,
    "buddy_revision": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip(),
    "llvm_revision": subprocess.check_output(
        ["git", "rev-parse", "HEAD:llvm"], text=True
    ).strip(),
    "baseline_pytorch_revision": baseline,
    "native_schema_changes": delta,
    "catalog": {
        "overloads": len(expected),
        "native": metadata["pytorch_native_overloads"],
        "legacy": metadata["legacy_fixture_overloads"],
    },
    "coverage": coverage,
    "publication_smoke": "All coverage records are synthetic skips",
}
(artifact / "summary.json").write_text(json.dumps(summary))
(artifact / "README.txt").write_text(
    "Publication smoke only. The catalog is real. Coverage records are synthetic.\n"
)
print(f"{tag} ({revision}), {len(expected)} catalog entries")
