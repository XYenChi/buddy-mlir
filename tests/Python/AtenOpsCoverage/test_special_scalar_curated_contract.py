# RUN: %PYTHON %s | FileCheck %s
# CHECK: SPECIAL_SCALAR_ORIGINAL_CATALOG_PASS strict=8

"""Exercise the exact scalar Xlog1py and Zeta overloads with the curated runner."""

import runpy
from pathlib import Path

from aten_coverage_runner import (
    _reset_dynamo_and_compiler,
    load_coverage_map,
    run_aten_coverage_numeric,
)
from coverage_reporting import apply_comparison_policy

suite = Path(__file__).resolve().parent
templates = runpy.run_path(
    str(suite / "test_aten_coverage_batch_008.py"), run_name="__batch__"
)["CUSTOM_TEMPLATES"]
entries = load_coverage_map(suite / "aten_coverage_catalog.json")
apply_comparison_policy("strict")
for op in ("special_xlog1py", "special_zeta"):
    for overload in (
        "self_scalar",
        "other_scalar",
        "self_scalar_out",
        "other_scalar_out",
    ):
        name = f"{op}.{overload}"
        result = run_aten_coverage_numeric(
            name, entries[name], _reset_dynamo_and_compiler(), templates
        )
        assert result.status == "pass", (name, result.reason)
        assert result.evidence_kind == "jit_reference_value_comparison", result
        print("SPECIAL_SCALAR_CATALOG_CASE_PASS", name, flush=True)
print("SPECIAL_SCALAR_ORIGINAL_CATALOG_PASS strict=8", flush=True)
