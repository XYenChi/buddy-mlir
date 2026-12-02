#!/usr/bin/env python3
# RUN: %PYTHON %s --help
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from coverage_reporting import (
    apply_comparison_policy,
    evaluate_records,
    load_curated_op_names,
    make_manifest,
    print_coverage_summary,
    result_record,
    validate_catalog_entries,
    write_manifest,
)

THIS_DIR = Path(__file__).resolve().parent

DEFAULT_CATALOG = THIS_DIR / "aten_coverage_catalog.json"
DEFAULT_OUT_BY_OP = THIS_DIR / "aten_coverage_by_op.json"
DEFAULT_OUT_BY_OVERLOAD = THIS_DIR / "aten_coverage_by_overload.json"


NUMERIC_UNIQUE_OVERLOAD_OVERRIDES = {
    "add": "Tensor",
    "copysign": "Tensor",
    "div": "Tensor",
    "eq": "Tensor",
    "fmod": "Tensor",
    "frexp": "Tensor",
    "ge": "Tensor",
    "gt": "Tensor",
    "le": "Tensor",
    "lt": "Tensor",
    "mul": "Tensor",
    "ne": "Tensor",
    "normal": "Tensor_Tensor",
    "norm": "ScalarOpt_dim",
    "rand": "default",
    "randn": "default",
    "remainder": "Tensor",
    "repeat_interleave": "Tensor",
    "select": "int",
    "sub": "Tensor",
    "where": "self",
}


def _load_unique_op_names(path: Path) -> list[str]:
    items = json.loads(path.read_text("utf-8"))
    return [it["op"] for it in items]


def _pick_ops_for_unique(
    catalog_entries: list[dict[str, Any]],
    unique_ops: list[str],
    mode: str,
) -> list[str]:
    by_op: dict[str, list[str]] = defaultdict(list)
    for entry in catalog_entries:
        by_op[entry["op"]].append(entry["overload"])

    selected: list[str] = []
    for op in unique_ops:
        overloads = by_op.get(op, [])
        if not overloads:
            raise RuntimeError(f"unique_base_missing_from_catalog:{op}")
        if mode == "numeric":
            forced = NUMERIC_UNIQUE_OVERLOAD_OVERRIDES.get(op)
            if forced and forced in overloads:
                selected.append(f"{op}.{forced}")
                continue
        overload = _pick_best_overload(overloads)
        selected.append(f"{op}.{overload}")
    return selected


def _pick_best_overload(overloads: Iterable[str]) -> str:
    priority = (
        "default",
        "Tensor",
        "self",
        "Tensor_out",
        "out",
    )
    overloads = list(overloads)
    for want in priority:
        if want in overloads:
            return want
    return overloads[0] if overloads else ""


@dataclass(frozen=True)
class OverloadResult:
    name: str  # op.overload
    op: str
    overload: str
    status: object  # Raw worker status, including invalid values.
    reason: str = ""
    evidence_kind: str = "unclassified"
    comparison: str = "legacy"
    schema_version: int = 1


@dataclass(frozen=True)
class OpAggregate:
    op: str
    status: str  # pass | skip | fail | invalid
    pass_overload_count: int
    fail_overload_count: int
    skip_overload_count: int
    sample_pass_overload: str = ""
    sample_fail_overload: str = ""
    sample_fail_reason: str = ""


def _run_isolated_batch(
    ops: list[str],
    catalog: Path,
    mode: str,
    batch: Path | None = None,
) -> list[OverloadResult]:
    command = [
        sys.executable,
        str(THIS_DIR / "aten_coverage_worker.py"),
        "--batch",
        mode,
        str(catalog.resolve()),
    ]
    if batch is not None:
        command.append(str(batch.resolve()))
    records = []
    while len(records) < len(ops):
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "frames.jsonl"
            output.touch()
            worker = subprocess.run(
                [*command, str(output)],
                input=json.dumps(ops[len(records) :]),
                capture_output=True,
                text=True,
                errors="replace",
                check=False,
            )
            frames = output.read_bytes().splitlines(keepends=True)
        active = None
        for line in frames:
            if worker.returncode != 0 and not line.endswith(b"\n"):
                break
            payload = json.loads(line)
            if isinstance(payload, str):
                if (
                    active is not None
                    or len(records) >= len(ops)
                    or payload != ops[len(records)]
                ):
                    raise RuntimeError(
                        f"Unexpected coverage worker start frame: {payload}"
                    )
                active = payload
            else:
                if active is None or payload["name"] != active:
                    raise RuntimeError(
                        f"Unexpected coverage worker result frame: {payload}"
                    )
                payload.setdefault("status", None)
                records.append(payload)
                active = None

        if worker.returncode == 0:
            if active is not None or len(records) != len(ops):
                raise RuntimeError(
                    "Coverage worker exited without all its results"
                )
        elif active is None:
            detail = "\n".join(worker.stderr.splitlines()[-5:])
            raise RuntimeError(
                f"Coverage worker exited outside an overload ({worker.returncode})\n{detail}"
            )
        else:
            records.append(
                result_record(
                    {
                        "name": active,
                        "status": "fail",
                        "reason": f"coverage_worker_exit:{worker.returncode}",
                    }
                )
            )

    return [
        OverloadResult(
            **record,
            op=record["name"].split(".", 1)[0],
            overload=record["name"].split(".", 1)[1],
        )
        for record in records
    ]


def _plan_all_batches(
    batch_files: list[Path], catalog_names: set[str]
) -> list[tuple[Path | None, list[str]]]:
    plan = []
    scheduled: set[str] = set()
    for batch in batch_files:
        selected = [
            name
            for name in load_curated_op_names(batch)
            if name in catalog_names
        ]
        if selected:
            plan.append((batch, selected))
            scheduled.update(selected)
    remaining = sorted(catalog_names - scheduled)
    if remaining:
        plan.append((None, remaining))
    return plan


def _print_selected_summary(
    results: list[OverloadResult], scope: str, catalog_count: int
) -> None:
    passed = sum(row.status == "pass" for row in results)
    failed = sum(row.status == "fail" for row in results)
    skipped = sum(row.status == "skip" for row in results)
    print(
        f"SUMMARY pass={passed} fail={failed} skip={skipped} "
        f"batch_label={scope}_scope count={len(results)} total={catalog_count}"
    )
    for row in results:
        if row.status == "skip":
            print(f"SKIP {row.name} {row.reason}")


def _aggregate_by_op(
    overload_results: list[OverloadResult],
) -> list[OpAggregate]:
    by_op: dict[str, list[OverloadResult]] = defaultdict(list)
    for r in overload_results:
        by_op[r.op].append(r)

    out: list[OpAggregate] = []
    for op, rows in sorted(by_op.items(), key=lambda kv: kv[0]):
        passed = [r for r in rows if r.status == "pass"]
        failed = [r for r in rows if r.status == "fail"]
        skipped = [r for r in rows if r.status == "skip"]

        if len(passed) + len(failed) + len(skipped) != len(rows):
            status = "invalid"
        elif passed:
            status = "pass"
        elif failed:
            status = "fail"
        else:
            status = "skip"

        sample_pass = (
            _pick_best_overload([r.overload for r in passed]) if passed else ""
        )
        sample_fail_overload = failed[0].overload if failed else ""
        sample_fail_reason = failed[0].reason if failed else ""
        out.append(
            OpAggregate(
                op=op,
                status=status,
                pass_overload_count=len(passed),
                fail_overload_count=len(failed),
                skip_overload_count=len(skipped),
                sample_pass_overload=sample_pass,
                sample_fail_overload=sample_fail_overload,
                sample_fail_reason=sample_fail_reason,
            )
        )

    return out


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run AtenOpsCoverage in graph/numeric mode and aggregate results."
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=DEFAULT_CATALOG,
        help="Path to aten_coverage_catalog.json",
    )
    parser.add_argument(
        "--unique-ops",
        type=Path,
        help="Optional base-operator list. Defaults to the selected catalog.",
    )
    parser.add_argument(
        "--mode",
        choices=("numeric", "graph"),
        default="numeric",
        help="Validation mode",
    )
    parser.add_argument(
        "--scope",
        choices=("all", "unique", "ops"),
        default="unique",
        help="All catalog overloads, one per operator, or an explicit list",
    )
    parser.add_argument(
        "--ops",
        type=str,
        default="",
        help="Comma-separated op.overload names for --scope ops",
    )
    parser.add_argument(
        "--emit-json",
        action="store_true",
        help="Write aggregated JSON outputs to default paths",
    )
    parser.add_argument(
        "--out-by-op",
        type=Path,
        default=None,
        help="Optional output JSON path aggregated by unique op",
    )
    parser.add_argument(
        "--out-by-overload",
        type=Path,
        default=None,
        help="Optional output JSON path with per-overload results",
    )
    parser.add_argument(
        "--comparison",
        choices=("strict", "legacy"),
        default="strict",
        help="Strict output contract by default; legacy passes never count toward the numeric gate.",
    )
    parser.add_argument(
        "--min-jit-coverage",
        type=float,
        default=None,
        help="Require this percent of the selected overloads to pass strict JIT value comparison.",
    )
    parser.add_argument(
        "--out-manifest",
        type=Path,
        default=None,
        help="Write catalog/code hashes and selected overload identities.",
    )
    args = parser.parse_args()
    if args.min_jit_coverage is not None and (
        args.mode != "numeric" or not 0 <= args.min_jit_coverage <= 100
    ):
        parser.error(
            "--min-jit-coverage requires numeric mode and a value in [0, 100]"
        )
    return args


def main() -> int:
    args = parse_args()
    apply_comparison_policy(args.comparison)
    os.environ.setdefault("BUDDY_OC_VALIDATE_NUMERIC", "1")
    os.environ.setdefault("BUDDY_RNG_SEED", "0")

    catalog_entries = json.loads(args.catalog.read_text("utf-8"))
    validate_catalog_entries(catalog_entries)
    if args.scope == "all":
        expected = {
            f"{entry['op']}.{entry['overload']}" for entry in catalog_entries
        }
        batches = sorted(THIS_DIR.glob("test_aten_coverage_batch_*.py"))
        plan = _plan_all_batches(batches, expected)
    else:
        if args.scope == "ops":
            op_names = [
                name.strip() for name in args.ops.split(",") if name.strip()
            ]
            if not op_names:
                raise RuntimeError("scope_ops_requires_non_empty_--ops")
        else:
            unique_ops = (
                _load_unique_op_names(args.unique_ops)
                if args.unique_ops
                else sorted({entry["op"] for entry in catalog_entries})
            )
            op_names = _pick_ops_for_unique(
                catalog_entries, unique_ops, args.mode
            )
        expected = set(op_names)
        plan = [(None, op_names)]

    manifest_options = {
        "catalog_path": args.catalog,
        "template_paths": tuple(
            batch for batch, _ in plan if batch is not None
        ),
    }
    manifest = (
        make_manifest(THIS_DIR, expected, args.mode, **manifest_options)
        if args.out_manifest
        else None
    )
    overload_results = []
    for batch, names in plan:
        overload_results.extend(
            _run_isolated_batch(names, args.catalog, args.mode, batch)
        )
    if manifest is not None and manifest != make_manifest(
        THIS_DIR, expected, args.mode, **manifest_options
    ):
        raise RuntimeError("Coverage inputs changed during execution")
    if args.scope != "all":
        _print_selected_summary(
            overload_results, args.scope, len(catalog_entries)
        )

    seen = {r.name for r in overload_results}
    if len(seen) != len(overload_results):
        raise RuntimeError("duplicate_results_detected")

    agg = _aggregate_by_op(overload_results)

    missing = expected - seen
    extra = seen - expected
    if missing or extra:
        raise RuntimeError(
            f"result_name_mismatch missing={len(missing)} extra={len(extra)}"
        )

    out_by_op = args.out_by_op
    out_by_overload = args.out_by_overload
    if args.emit_json:
        if out_by_op is None:
            out_by_op = DEFAULT_OUT_BY_OP
        if out_by_overload is None:
            out_by_overload = DEFAULT_OUT_BY_OVERLOAD

    if out_by_overload is not None:
        _write_json(
            out_by_overload,
            [
                {
                    "name": r.name,
                    "op": r.op,
                    "overload": r.overload,
                    "status": r.status,
                    "reason": r.reason,
                    "evidence_kind": r.evidence_kind,
                    "comparison": r.comparison,
                    "schema_version": r.schema_version,
                }
                for r in sorted(overload_results, key=lambda r: r.name)
            ],
        )
    if out_by_op is not None:
        _write_json(
            out_by_op,
            [
                {
                    "op": a.op,
                    "status": a.status,
                    "pass_overload_count": a.pass_overload_count,
                    "fail_overload_count": a.fail_overload_count,
                    "skip_overload_count": a.skip_overload_count,
                    "sample_pass_overload": a.sample_pass_overload,
                    "sample_fail_overload": a.sample_fail_overload,
                    "sample_fail_reason": a.sample_fail_reason,
                }
                for a in agg
            ],
        )

    records = [asdict(result) for result in overload_results]
    summary, exit_code = evaluate_records(
        records, expected, args.min_jit_coverage
    )
    passed = sum(1 for a in agg if a.status == "pass")
    failed = sum(1 for a in agg if a.status == "fail")
    skipped = sum(1 for a in agg if a.status == "skip")
    total = len(agg)
    rate = (
        "N/A"
        if summary.get("invalid_status_count")
        else f"{(passed / total if total else 0):.4f}"
    )
    print(
        f"UNIQUE_OP_SUMMARY pass={passed} fail={failed} skip={skipped} total={total} pass_rate={rate}"
    )
    print_coverage_summary(summary)
    if args.out_manifest:
        write_manifest(args.out_manifest, manifest)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
