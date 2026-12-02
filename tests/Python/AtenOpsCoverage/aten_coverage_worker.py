#!/usr/bin/env python3
"""Worker for isolated operator coverage.

The single-op numeric interface emits one JSON line. Batch mode streams
progress frames so the coordinator can resume after a native crash.
"""

from __future__ import annotations

import json
import os
import runpy
import sys
import traceback
from dataclasses import asdict
from pathlib import Path

from coverage_reporting import result_record

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]


def _bootstrap_pythonpath() -> None:
    os.environ.setdefault("BUDDY_OC_VALIDATE_NUMERIC", "1")
    os.environ.setdefault("BUDDY_RNG_SEED", "0")
    buddy_build = Path(
        os.environ.get("BUDDY_MLIR_BUILD_DIR") or REPO_ROOT / "build"
    )
    llvm_build = Path(
        os.environ.get("LLVM_MLIR_BUILD_DIR") or REPO_ROOT / "llvm" / "build"
    )
    sys.path.insert(0, str(buddy_build / "python_packages"))
    sys.path.insert(
        0,
        str(llvm_build / "tools" / "mlir" / "python_packages" / "mlir_core"),
    )
    sys.path.insert(0, str(THIS_DIR))


def _run_batch(
    mode: str, catalog: Path, batch: Path | None, output: Path
) -> int:
    names = json.load(sys.stdin)
    _bootstrap_pythonpath()
    import aten_coverage_runner as runner

    coverage = runner.load_coverage_map(catalog)
    templates = (
        runpy.run_path(str(batch), run_name="__batch__").get(
            "CUSTOM_TEMPLATES", {}
        )
        if batch is not None
        else {}
    )
    run = (
        runner.run_aten_op
        if mode == "graph"
        else runner.run_aten_coverage_numeric
    )
    with output.open("w", encoding="utf-8") as frames:
        for name, entry in runner._resolve_entries(names, coverage):
            # Both import paths accumulate graphs on the compiler instance.
            compiler = runner._reset_dynamo_and_compiler()
            print(json.dumps(name), file=frames, flush=True)
            result = run(name, entry, compiler, templates)
            print(json.dumps(asdict(result)), file=frames, flush=True)
    return 0


def main() -> int:
    if len(sys.argv) in (5, 6) and sys.argv[1] == "--batch":
        mode = sys.argv[2]
        if mode not in ("graph", "numeric"):
            raise ValueError(f"Unsupported worker mode: {mode}")
        batch = Path(sys.argv[4]) if len(sys.argv) == 6 else None
        return _run_batch(mode, Path(sys.argv[3]), batch, Path(sys.argv[-1]))
    if len(sys.argv) != 2:
        print("usage: aten_coverage_worker.py <op.overload>", file=sys.stderr)
        return 2
    name = sys.argv[1]
    _bootstrap_pythonpath()

    import aten_coverage_runner as R

    cov_map = R.load_coverage_map(THIS_DIR / "aten_coverage_catalog.json")
    entry = cov_map.get(name) or {
        "op": name.split(".", 1)[0],
        "overload": name.split(".", 1)[1],
        "notes": "missing_in_coverage",
    }
    compiler = R._make_compiler()
    try:
        res = R.run_aten_coverage_numeric(name, entry, compiler, {})
        rec = asdict(res)
    except SystemExit:
        raise
    except BaseException as e:
        traceback.print_exc(file=sys.stderr)
        rec = {
            "name": name,
            "status": "fail",
            "reason": f"worker_exc:{type(e).__name__}:{e}",
        }
    rec = result_record(rec)
    print(json.dumps(rec), flush=True)
    return int(rec["status"] == "fail")


if __name__ == "__main__":
    raise SystemExit(main())
