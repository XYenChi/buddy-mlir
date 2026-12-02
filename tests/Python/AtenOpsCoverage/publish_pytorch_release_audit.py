#!/usr/bin/env python3
"""Prepare the generated catalog and summary from a complete release audit."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from run_pytorch_release_audit import (
    CATALOG_FILES,
    SUITE,
    catalog_names,
    read_json,
    verify_coverage,
)

RELEASE_SUMMARY = "aten_release_summary.json"


def prepare_publication(
    artifact: Path, target: Path, tag: str, revision: str
) -> None:
    report = read_json(artifact / "summary.json")
    version = report["pytorch_runtime_version"]
    if (
        report["pytorch_tag"] != tag
        or report["pytorch_source_revision"] != revision
        or version.split("+", 1)[0] != tag.removeprefix("v")
    ):
        raise RuntimeError("Audit does not match the selected PyTorch release")

    catalog_path, unique_path, source_path = (
        artifact / name for name in CATALOG_FILES
    )
    catalog = read_json(catalog_path)
    expected = catalog_names(catalog)
    source = read_json(source_path)
    origins = Counter(row["schema_origin"] for row in catalog)
    counts = {
        "overloads": len(expected),
        "native": origins["pytorch_native"],
        "legacy": origins["legacy_fixture"],
    }
    if (
        source["pytorch_revision"] != revision
        or source["pytorch_native_overloads"] != counts["native"]
        or source["legacy_fixture_overloads"] != counts["legacy"]
        or counts["native"] + counts["legacy"] != counts["overloads"]
        or report["catalog"] != counts
    ):
        raise RuntimeError(
            "Catalog provenance does not match the release audit"
        )

    ops = Counter(row["op"] for row in catalog)
    if read_json(unique_path) != [
        {"op": op, "overload_count": count} for op, count in sorted(ops.items())
    ]:
        raise RuntimeError("Unique operator index does not match the catalog")

    catalog_sha256 = hashlib.sha256(catalog_path.read_bytes()).hexdigest()
    coverage = {}
    for mode in ("graph", "numeric"):
        mode_report = report["coverage"][mode]
        checked = verify_coverage(
            read_json(artifact / f"{mode}.json"),
            read_json(artifact / f"{mode}-manifest.json"),
            expected,
            mode,
            catalog_sha256,
            mode_report["runner_exit_code"],
            version,
        )
        if checked != mode_report:
            raise RuntimeError(
                f"{mode} coverage does not match the release summary"
            )
        coverage[mode] = {key: checked[key] for key in ("pass", "fail", "skip")}
        if mode == "numeric":
            coverage[mode]["strict_jit_value_pass"] = checked[
                "strict_jit_value_pass"
            ]
            coverage[mode]["strict_jit_value_percent"] = checked[
                "strict_jit_value_percent"
            ]

    status = (
        "complete_with_findings"
        if any(checked["fail"] for checked in coverage.values())
        else "complete"
    )
    if report["audit_status"] != status:
        raise RuntimeError("Audit status does not match the coverage results")

    summary = {
        key: report[key]
        for key in (
            "audit_status",
            "pytorch_tag",
            "pytorch_source_revision",
            "pytorch_runtime_version",
            "pytorch_runtime_revision",
            "buddy_revision",
            "llvm_revision",
            "baseline_pytorch_revision",
            "native_schema_changes",
        )
    }
    summary["catalog"] = counts
    summary["coverage"] = coverage

    files = {name: (artifact / name).read_bytes() for name in CATALOG_FILES}
    summary_path = target / RELEASE_SUMMARY
    if summary_path.is_file() and all(
        (target / name).is_file() and (target / name).read_bytes() == data
        for name, data in files.items()
    ):
        # A manual rerun on a newer Buddy commit can have a different baseline.
        previous = read_json(summary_path)
        if (
            previous["pytorch_tag"] == tag
            and previous["pytorch_source_revision"] == revision
        ):
            return

    for name, data in files.items():
        (target / name).write_bytes(data)
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pytorch-tag", required=True)
    parser.add_argument("--pytorch-revision", required=True)
    parser.add_argument("artifact", type=Path)
    args = parser.parse_args()
    prepare_publication(
        args.artifact, SUITE, args.pytorch_tag, args.pytorch_revision
    )


if __name__ == "__main__":
    main()
