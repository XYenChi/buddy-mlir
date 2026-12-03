"""Dependency-free result evidence, selected-scope gates and resume identity.

The historical name/status/reason fields remain unchanged. Version 2 adds
evidence_kind/comparison/schema_version; pass alone is not numeric coverage.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

from coverage_native import LOADER_DIRS, PRELOADS, native_build_fingerprint

RESULT_SCHEMA_VERSION = 2
LEGACY_COMPARISON_ENV = "BUDDY_ATEN_COVERAGE_LEGACY_COMPARE"


def load_curated_op_names(path: Path) -> list[str]:
    """Read a lit batch's operator list without importing Torch or Buddy."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    (ops,) = (
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "OPS"
            for target in node.targets
        )
    )
    return ast.literal_eval(ops)


def comparison_policy() -> str:
    return (
        "legacy" if os.environ.get(LEGACY_COMPARISON_ENV) == "1" else "strict"
    )


def apply_comparison_policy(policy: str) -> None:
    if policy not in ("strict", "legacy"):
        raise ValueError(f"Unknown comparison policy: {policy}")
    os.environ[LEGACY_COMPARISON_ENV] = "1" if policy == "legacy" else "0"


def result_record(record: dict) -> dict:
    # Used for worker crashes as well as Result dataclass serialization. Never
    # infer a numeric pass from a missing evidence field in an older record.
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "evidence_kind": "unclassified",
        "comparison": comparison_policy(),
        **record,
    }


def validate_catalog_entries(entries) -> None:
    names = [f"{row['op']}.{row['overload']}" for row in entries]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate catalog overload identities")


def evaluate_records(records, expected_names, minimum=None):
    """Gate individual selected overloads, with skips in the denominator.

    This is explicitly a fixed catalog selection, not all current torch schemas.
    Metadata/eager-only and legacy passes cannot receive strict numeric credit.
    """
    if minimum is not None and not 0 <= minimum <= 100:
        raise ValueError("Numeric coverage threshold must be in [0, 100]")
    records = list(records)
    expected = set(expected_names)
    counts = Counter()
    invalid_statuses = []
    for row in records:
        status = row.get("status")
        if status in ("pass", "fail", "skip"):
            counts[status] += 1
        else:
            invalid_statuses.append({"name": row.get("name"), "status": status})
    names = Counter(row.get("name") for row in records)
    duplicates = sorted(str(name) for name, count in names.items() if count > 1)
    missing = sorted(expected - set(names))
    extra = sorted(str(name) for name in set(names) - expected)
    numeric = sum(
        row.get("name") in expected
        and row.get("status") == "pass"
        and row.get("schema_version") == RESULT_SCHEMA_VERSION
        and row.get("comparison") == "strict"
        and row.get("evidence_kind") == "jit_reference_value_comparison"
        for row in records
    )
    complete = bool(expected) and not (
        duplicates or missing or extra or invalid_statuses
    )
    # Report a rate only for a complete matrix of valid statuses.
    rate = 100 * numeric / len(expected) if complete else None
    summary = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "scope": "selected_fixed_catalog_overloads",
        "expected": len(expected),
        "observed": len(records),
        "pass": counts["pass"],
        "fail": counts["fail"],
        "skip": counts["skip"],
        "evidence_counts": dict(
            Counter(row.get("evidence_kind", "unclassified") for row in records)
        ),
        "strict_jit_value_pass": numeric,
        "strict_jit_value_percent": rate,
        "duplicates": duplicates,
        "missing": missing,
        "extra": extra,
        "minimum": minimum,
    }
    if invalid_statuses:
        summary["invalid_status_count"] = len(invalid_statuses)
        summary["invalid_statuses"] = invalid_statuses
    failed = not complete or bool(counts["fail"])
    if minimum is not None and (rate is None or rate < minimum):
        failed = True
    return summary, int(bool(failed))


def print_coverage_summary(summary: dict) -> None:
    print("OVERLOAD_EVIDENCE_SUMMARY " + json.dumps(summary, sort_keys=True))
    if count := summary.get("invalid_status_count"):
        print(
            f"Strict JIT value coverage is N/A ({count} invalid result statuses)."
        )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_manifest(
    suite: Path, selected, mode: str, *, catalog_path=None, template_paths=()
):
    catalog = catalog_path or suite / "aten_coverage_catalog.json"
    validate_catalog_entries(json.loads(catalog.read_text(encoding="utf-8")))
    code_files = (
        "aten_coverage_runner.py",
        "aten_coverage_worker.py",
        "antialias_reference_fixtures.py",
        "aten_reference_fixtures.py",
        "aten_special_reference_fixtures.py",
        "verified_filled_reference_fixtures.py",
        "backward_coverage_profiles.py",
        "distance_reference_fixtures.py",
        "activation_backward_profiles.py",
        "coverage_native.py",
        "coverage_reporting.py",
        "run_aten_coverage.py",
        "run_unique_numeric_isolated.py",
    )
    try:
        torch_distribution = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        torch_distribution = None
    manifest = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "selection_scope": "fixed_catalog_overloads",
        "catalog_sha256": _sha256(catalog),
        "code_sha256": {name: _sha256(suite / name) for name in code_files},
        "selected": sorted(set(selected)),
        "mode": mode,
        "comparison": comparison_policy(),
        "python": sys.version,
        "python_executable": sys.executable,
        "torch_distribution": torch_distribution,
        "native_build": native_build_fingerprint(suite),
        "environment": {
            key: os.environ.get(key)
            for key in (
                "PYTHONPATH",
                *LOADER_DIRS,
                *PRELOADS,
                "BUDDY_MLIR_BUILD_DIR",
                "LLVM_MLIR_BUILD_DIR",
                "LLVM_LIBS_DIR",
                "BUDDY_RNG_SEED",
                "BUDDY_OC_VALIDATE_NUMERIC",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
            )
        },
    }
    if template_paths:
        manifest["template_sha256"] = {
            path.name: _sha256(path) for path in template_paths
        }
        manifest["environment"]["BUDDY_OC_DTYPE_VARIANT"] = os.environ.get(
            "BUDDY_OC_DTYPE_VARIANT"
        )
    return manifest


def write_manifest(path: Path, manifest: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / path.name
        temporary.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)


def result_manifest_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".manifest.json")


def prepare_result_file(path: Path, manifest: dict, *, fresh=False) -> None:
    identity_path = result_manifest_path(path)
    if path.exists() and not fresh:
        if not identity_path.exists():
            raise RuntimeError(
                "Existing results have no v2 manifest; use --fresh or a new --out path"
            )
        previous = json.loads(identity_path.read_text(encoding="utf-8"))
        if previous != manifest:
            raise RuntimeError(
                "Result manifest mismatch; use --fresh or a new --out path"
            )
        return
    elif fresh and path.exists():
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    write_manifest(identity_path, manifest)
