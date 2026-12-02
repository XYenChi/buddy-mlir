#!/usr/bin/env python3
"""Audit Buddy's ATen coverage against one published PyTorch release."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from coverage_reporting import (
    RESULT_SCHEMA_VERSION,
    evaluate_records,
    validate_catalog_entries,
)

SUITE = Path(__file__).resolve().parent
REPO = SUITE.parents[2]
CATALOG = SUITE / "aten_coverage_catalog.json"
REPORT_VERSION = 2
RELEASE_SUMMARY = "aten_release_summary.json"
CATALOG_FILES = (
    CATALOG.name,
    "aten_coverage_unique_ops.json",
    "aten_coverage_catalog_source.json",
)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def catalog_file_hashes(directory: Path) -> dict[str, str]:
    return {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in CATALOG_FILES
    }


def catalog_names(rows: list[dict]) -> set[str]:
    validate_catalog_entries(rows)
    return {f"{row['op']}.{row['overload']}" for row in rows}


def schema_changes(previous: list[dict], current: list[dict]) -> dict:
    def native_schemas(rows: list[dict]) -> dict[str, str]:
        return {
            f"{row['op']}.{row['overload']}": row["schema"]
            for row in rows
            if row["schema_origin"] == "pytorch_native"
        }

    old, new = (native_schemas(rows) for rows in (previous, current))
    return {
        "added": sorted(new.keys() - old.keys()),
        "removed": sorted(old.keys() - new.keys()),
        "changed": sorted(
            name for name in old.keys() & new.keys() if old[name] != new[name]
        ),
    }


class InvalidCoverageStatuses(RuntimeError):
    """Indicates that the audit contains invalid operator result statuses."""


def verify_coverage(
    records, manifest, expected, mode, catalog_sha256, returncode, torch_version
) -> dict:
    if (
        manifest["mode"] != mode
        or manifest["comparison"] != "strict"
        or manifest["schema_version"] != RESULT_SCHEMA_VERSION
        or manifest["catalog_sha256"] != catalog_sha256
        or manifest["torch_distribution"] != torch_version
        or manifest["selected"] != sorted(expected)
    ):
        raise RuntimeError(f"{mode} coverage manifest did not match this audit")

    summary, expected_exit = evaluate_records(records, expected)
    if count := summary.get("invalid_status_count"):
        raise InvalidCoverageStatuses(
            f"{mode.capitalize()} coverage contains {count} invalid result statuses. "
            f"Strict JIT value coverage is N/A. See {mode}.log for details."
        )
    if (
        summary["strict_jit_value_percent"] is None
        or sum(summary[key] for key in ("pass", "fail", "skip"))
        != len(expected)
        or any(
            row.get("comparison") != "strict"
            or row.get("schema_version") != RESULT_SCHEMA_VERSION
            for row in records
        )
        or returncode != expected_exit
    ):
        raise RuntimeError(f"{mode} coverage did not produce a complete report")

    summary["runner_exit_code"] = returncode
    return summary


def verify_matching_manifests(output: Path) -> None:
    graph = read_json(output / "graph-manifest.json")
    numeric = read_json(output / "numeric-manifest.json")
    del graph["mode"], numeric["mode"]
    if graph != numeric:
        raise RuntimeError("Coverage manifests describe different audit inputs")


def run_logged(argv: list[str], log: Path) -> int:
    env = os.environ.copy()
    for name in ("BUDDY_MLIR_BUILD_DIR", "LLVM_MLIR_BUILD_DIR"):
        if env.get(name):
            # The runner switches directories before importing the built packages.
            env[name] = str(Path(env[name]).resolve())
    with log.open("w", encoding="utf-8") as output:
        result = subprocess.run(
            argv,
            cwd=REPO,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if result.returncode not in (0, 1):
        raise RuntimeError(f"Process exited {result.returncode}. See {log}")
    return result.returncode


def _append_step_summary(markdown: str) -> None:
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(summary).open("a", encoding="utf-8") as output:
            output.write(markdown)


def write_step_summary(report: dict) -> None:
    graph = report["coverage"]["graph"]
    numeric = report["coverage"]["numeric"]
    native = report["native_schema_changes"]
    _append_step_summary(
        f"## PyTorch {report['pytorch_tag']} ATen coverage\n\n"
        "| Check | Pass | Fail | Skip | Selected |\n"
        "| --- | ---: | ---: | ---: | ---: |\n"
        f"| Graph | {graph['pass']} | {graph['fail']} | "
        f"{graph['skip']} | {graph['expected']} |\n"
        f"| Strict numeric run | {numeric['pass']} | {numeric['fail']} | "
        f"{numeric['skip']} | {numeric['expected']} |\n\n"
        f"Strict JIT value coverage is **{numeric['strict_jit_value_pass']}/"
        f"{numeric['expected']} ({numeric['strict_jit_value_percent']:.2f}%)**. "
        "Skips stay in the denominator.\n\n"
        f"Compared with the checked-in native schemas, this release adds "
        f"{len(native['added'])}, removes {len(native['removed'])}, and "
        f"changes {len(native['changed'])} overloads.\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pytorch-tag", required=True)
    parser.add_argument("--pytorch-revision", required=True)
    parser.add_argument("--pytorch-source", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", args.pytorch_tag):
        parser.error("expected a stable PyTorch tag like v2.15.0")
    if not re.fullmatch(r"[0-9a-f]{40}", args.pytorch_revision):
        parser.error("expected a full PyTorch commit SHA")

    out = args.out_dir.resolve()
    out.mkdir(parents=True)
    baseline_hashes = catalog_file_hashes(SUITE)
    previous = read_json(CATALOG)
    previous_source = read_json(SUITE / "aten_coverage_catalog_source.json")

    import torch
    from buddy.compiler import frontend

    version = str(torch.__version__)
    if version.split("+", 1)[0] != args.pytorch_tag.removeprefix("v"):
        raise RuntimeError(
            f"Installed PyTorch {version} differs from {args.pytorch_tag}"
        )
    build_dir = Path(os.environ.get("BUDDY_MLIR_BUILD_DIR", REPO / "build"))
    frontend_path = Path(frontend.__file__).resolve()
    if not frontend_path.is_relative_to(
        (build_dir / "python_packages").resolve()
    ):
        raise RuntimeError(
            f"Buddy frontend was loaded outside the build: {frontend_path}"
        )

    log = out / "catalog.log"
    if run_logged(
        [
            sys.executable,
            str(SUITE / "generate_aten_coverage_catalog.py"),
            "--pytorch-source",
            str(args.pytorch_source.resolve()),
            "--pytorch-revision",
            args.pytorch_revision,
            "--out-dir",
            str(out),
        ],
        log,
    ):
        raise RuntimeError(f"Catalog generation failed. See {log}")

    catalog_path = out / CATALOG.name
    catalog = read_json(catalog_path)
    expected = catalog_names(catalog)
    source = read_json(out / "aten_coverage_catalog_source.json")
    if source["pytorch_revision"] != args.pytorch_revision:
        raise RuntimeError("Generated catalog did not use the release revision")
    native = source["pytorch_native_overloads"]
    legacy = source["legacy_fixture_overloads"]
    if native + legacy != len(expected):
        raise RuntimeError(
            "Catalog provenance did not account for every overload"
        )
    catalog_hashes = catalog_file_hashes(out)
    catalog_sha256 = catalog_hashes[CATALOG.name]

    modes = {}
    for mode in ("graph", "numeric"):
        rows_path = out / f"{mode}.json"
        manifest_path = out / f"{mode}-manifest.json"
        exit_code = run_logged(
            [
                sys.executable,
                str(SUITE / "run_aten_coverage.py"),
                "--catalog",
                str(catalog_path),
                "--scope",
                "all",
                "--mode",
                mode,
                "--comparison",
                "strict",
                "--out-by-overload",
                str(rows_path),
                "--out-manifest",
                str(manifest_path),
            ],
            out / f"{mode}.log",
        )
        try:
            modes[mode] = verify_coverage(
                read_json(rows_path),
                read_json(manifest_path),
                expected,
                mode,
                catalog_sha256,
                exit_code,
                version,
            )
        except InvalidCoverageStatuses as error:
            _append_step_summary(f"## Incomplete ATen audit\n\n{error}\n")
            raise

    verify_matching_manifests(out)
    report = {
        "report_version": REPORT_VERSION,
        "audit_status": (
            "complete_with_findings"
            if any(result["fail"] for result in modes.values())
            else "complete"
        ),
        "pytorch_tag": args.pytorch_tag,
        "pytorch_source_revision": args.pytorch_revision,
        "pytorch_runtime_version": version,
        "pytorch_runtime_revision": torch.version.git_version,
        "pytorch_runtime_path": str(Path(torch.__file__).resolve()),
        "catalog": {
            "overloads": len(expected),
            "native": native,
            "legacy": legacy,
        },
        "buddy_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
        ).strip(),
        "llvm_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD:llvm"], cwd=REPO, text=True
        ).strip(),
        "buddy_frontend": str(frontend_path),
        "baseline_pytorch_revision": previous_source["pytorch_revision"],
        "baseline_catalog_files_sha256": baseline_hashes,
        "catalog_files_sha256": catalog_hashes,
        "native_schema_changes": schema_changes(previous, catalog),
        "coverage": modes,
    }
    (out / "summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_step_summary(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
