#!/usr/bin/env python3
"""Refresh the ATen coverage catalog from a pinned PyTorch source checkout."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from coverage_reporting import load_curated_op_names, validate_catalog_entries

SUITE = Path(__file__).resolve().parent
CATALOG = "aten_coverage_catalog.json"
UNIQUE_OPS = "aten_coverage_unique_ops.json"
PROVENANCE = "aten_coverage_catalog_source.json"
NATIVE_DIR = Path("aten/src/ATen/native")
NATIVE_FUNCTIONS = NATIVE_DIR / "native_functions.yaml"
TAGS = NATIVE_DIR / "tags.yaml"


def _curated_names(suite: Path) -> set[str]:
    names = [
        name
        for batch in sorted(suite.glob("test_aten_coverage_batch_*.py"))
        for name in load_curated_op_names(batch)
    ]
    if not names or len(set(names)) != len(names):
        raise ValueError(
            "Expected a nonempty set of distinct curated overloads"
        )
    return set(names)


def _read_native_schemas(source: Path) -> dict[str, str]:
    # torchgen caches by filename without recording the code-generation option.
    if "torchgen.gen" in sys.modules:
        raise ValueError("Run the catalog generator in a fresh Python process")
    sys.path.insert(0, str(source))
    try:
        from torchgen import gen

        if (
            Path(gen.__file__).resolve()
            != (source / "torchgen" / "gen.py").resolve()
        ):
            raise ValueError(
                "torchgen did not load from the supplied PyTorch source"
            )
        parsed = gen.parse_native_yaml(
            str(source / NATIVE_FUNCTIONS),
            str(source / TAGS),
            skip_native_fns_gen=False,
        )
    finally:
        sys.path.pop(0)

    schemas = {}
    for native in parsed.native_functions:
        if native.namespace != "aten":
            continue
        name = native.func.name
        key = f"{name.name}.{name.overload_name or 'default'}"
        if key in schemas:
            raise ValueError(f"Duplicate PyTorch native overload: {key}")
        schemas[key] = f"aten::{native.func}"
    if not schemas:
        raise ValueError("PyTorch source contained no native ATen schemas")
    return schemas


def _refresh_rows(
    old_rows: list[dict], schemas: dict[str, str], curated_names: set[str]
) -> list[dict]:
    validate_catalog_entries(old_rows)
    previous = {f"{row['op']}.{row['overload']}": row for row in old_rows}
    rows = []
    for key in sorted(schemas.keys() | curated_names):
        if key not in schemas:
            if key not in previous:
                raise ValueError(
                    f"Missing metadata for curated overload: {key}"
                )
            rows.append({**previous[key], "schema_origin": "legacy_fixture"})
            continue

        op, overload = key.split(".", 1)
        schema = schemas[key]
        row = previous.get(key)
        if row is None:
            row = {
                "op": op,
                "overload": overload,
                "has_decomp": None,
                "devices": "unspecified",
                "dtypes": "unknown",
                "notes": "",
            }
        rows.append(
            {**row, "schema": schema, "schema_origin": "pytorch_native"}
        )
    return rows


def _write_json(path: Path, data: object) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as output:
        json.dump(data, output, indent=2, ensure_ascii=False)
        output.write("\n")


def refresh(
    source: Path,
    revision: str,
    suite: Path = SUITE,
    *,
    out_dir: Path | None = None,
) -> None:
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Expected the full 40-character PyTorch commit SHA")
    if not (source / "torchgen" / "gen.py").is_file():
        raise ValueError(
            "Expected torchgen from the matching PyTorch source tree"
        )
    if not (source / ".git").exists():
        raise ValueError(
            "Expected a PyTorch Git checkout to verify the revision"
        )
    git = ["git", "-C", str(source)]
    checked_out = subprocess.check_output(
        [*git, "rev-parse", "HEAD"], text=True
    ).strip()
    if checked_out != revision:
        raise ValueError(
            f"PyTorch checkout is at {checked_out}, expected {revision}"
        )
    dirty = subprocess.check_output(
        [
            *git,
            "status",
            "--porcelain",
            "--",
            "torchgen",
            NATIVE_FUNCTIONS,
            TAGS,
        ],
        text=True,
    )
    if dirty:
        raise ValueError(
            "PyTorch torchgen or native schema inputs have local changes"
        )

    catalog_path = suite / CATALOG
    old_rows = json.loads(catalog_path.read_text(encoding="utf-8"))
    schemas = _read_native_schemas(source)
    rows = _refresh_rows(old_rows, schemas, _curated_names(suite))
    counts = Counter(row["op"] for row in rows)
    provenance = {
        "pytorch_revision": revision,
        "input_sha256": {
            path.as_posix(): hashlib.sha256(
                (source / path).read_bytes()
            ).hexdigest()
            for path in (NATIVE_FUNCTIONS, TAGS)
        },
        "pytorch_native_overloads": len(schemas),
        "legacy_fixture_overloads": len(rows) - len(schemas),
    }
    outputs = {
        CATALOG: rows,
        UNIQUE_OPS: [
            {"op": op, "overload_count": counts[op]} for op in sorted(counts)
        ],
        PROVENANCE: provenance,
    }
    destination = suite if out_dir is None else out_dir
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as stage:
        for name, payload in outputs.items():
            _write_json(Path(stage) / name, payload)
        for name in outputs:
            (Path(stage) / name).replace(destination / name)
    print(
        f"ATen catalog: {len(rows)} overloads, {len(counts)} operator names, "
        f"{len(schemas)} PyTorch native, {len(rows) - len(schemas)} legacy fixtures"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pytorch-source", type=Path, required=True)
    parser.add_argument("--pytorch-revision", required=True)
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="Write generated catalog files here; defaults to refreshing this suite in place.",
    )
    args = parser.parse_args()
    refresh(
        args.pytorch_source.resolve(),
        args.pytorch_revision,
        out_dir=args.out_dir.resolve() if args.out_dir is not None else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
