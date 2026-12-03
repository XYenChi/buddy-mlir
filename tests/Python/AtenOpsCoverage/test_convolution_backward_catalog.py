# RUN: %PYTHON %s
"""Exercise the two original curated convolution-backward catalog routes."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

suite = Path(__file__).resolve().parent
names = {"convolution_backward.default", "convolution_backward.out"}
entries = json.loads((suite / "aten_coverage_catalog.json").read_text())
selected = [row for row in entries if f"{row['op']}.{row['overload']}" in names]
assert len(selected) == 2


def check(directory):
    root = Path(directory)
    catalog = root / "catalog.json"
    catalog.write_text(json.dumps(selected))
    for mode in ("graph", "numeric"):
        records = root / f"{mode}.json"
        command = [
            sys.executable,
            str(suite / "run_aten_coverage.py"),
            "--scope",
            "all",
            "--catalog",
            str(catalog),
            "--mode",
            mode,
            "--comparison",
            "strict",
            "--out-by-overload",
            str(records),
            "--out-manifest",
            str(root / f"{mode}-manifest.json"),
        ]
        if mode == "numeric":
            command.extend(("--min-jit-coverage", "100"))
        subprocess.run(command, check=True)
        rows = json.loads(records.read_text())
        assert len(rows) == 2 and {row["name"] for row in rows} == names
        assert all(
            row["status"] == "pass" and row["comparison"] == "strict"
            for row in rows
        )
        expected_kind = (
            "jit_reference_value_comparison"
            if mode == "numeric"
            else "graph_import_and_lowering_only"
        )
        assert all(row["evidence_kind"] == expected_kind for row in rows)
        print(f"CONV_BACKWARD_CATALOG_PASS mode={mode} cases=2", flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        check(directory)
