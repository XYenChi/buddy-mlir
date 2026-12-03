# RUN: %PYTHON %s
"""Verify exact distance fixtures and genuine graph/strict numeric CLI results."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from distance_reference_fixtures import (
    BACKWARD_NAMES,
    SCHEMAS,
    distance_backward_templates,
    distance_fixture,
)

HERE = Path(__file__).resolve().parent


def operator(name):
    base, overload = name.rsplit(".", 1)
    return getattr(getattr(torch.ops.aten, base), overload)


class DistanceFixtureContracts(unittest.TestCase):
    def test_original_schema_and_cpu_execution(self):
        previous = torch.get_default_dtype()
        try:
            for dtype in (torch.float32, torch.float64):
                torch.set_default_dtype(dtype)
                for name, expected_schema in SCHEMAS.items():
                    op = operator(name)
                    self.assertEqual(
                        str(op._schema),
                        str(torch._C.parse_schema(expected_schema)),
                    )
                    result = distance_fixture(name, op._schema)
                    self.assertIsNotNone(result)
                    args, kwargs = result
                    actual = op(*args, **kwargs)
                    self.assertEqual(actual.dtype, dtype)
                    self.assertTrue(bool(torch.isfinite(actual).all()))
                    if name.endswith(".out"):
                        self.assertEqual(
                            actual.data_ptr(), kwargs["out"].data_ptr()
                        )
                    if name in (
                        "pdist.default",
                        "_pdist_forward.default",
                        "_pdist_forward.out",
                    ):
                        torch.testing.assert_close(
                            actual,
                            torch.tensor([5.0, 0.0, 5.0], dtype=dtype),
                            rtol=0,
                            atol=0,
                        )
                    if name.startswith("_cdist_backward"):
                        self.assertEqual(actual.shape, (2, 3, 2))
        finally:
            torch.set_default_dtype(previous)

    def test_foreign_schema_is_not_reclassified(self):
        self.assertIsNone(
            distance_fixture("pdist.default", torch.ops.aten.add.Tensor._schema)
        )
        self.assertIsNone(
            distance_fixture(
                "not_distance.default", operator("pdist.default")._schema
            )
        )

    def test_schema_name_must_match_overload(self):
        self.assertIsNone(
            distance_fixture(
                "_pdist_forward.default", operator("pdist.default")._schema
            )
        )
        self.assertIsNone(
            distance_fixture(
                "_pdist_backward.out",
                operator("_pdist_backward.default")._schema,
            )
        )

    def test_explicit_caller_template_keeps_priority(self):
        import aten_coverage_runner as runner

        value = torch.tensor([17.0])
        args, kwargs = runner._get_inputs_for_op(
            "pdist.default",
            operator("pdist.default")._schema,
            {"pdist.default": lambda: ((value,), {})},
        )
        self.assertIs(args[0], value)
        self.assertEqual(kwargs, {})

    def test_backward_registration_is_exact_and_fresh(self):
        templates = distance_backward_templates()
        self.assertEqual(set(templates), set(BACKWARD_NAMES))
        self.assertEqual(len(templates), 4)
        for name, factory in templates.items():
            first, first_kw = factory()
            second, second_kw = factory()
            self.assertNotEqual(first[0].data_ptr(), second[0].data_ptr())
            if name.endswith(".out"):
                self.assertNotEqual(
                    first_kw["out"].data_ptr(), second_kw["out"].data_ptr()
                )


def check_cli(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    catalog = json.loads((HERE / "aten_coverage_catalog.json").read_text())
    entries = [
        item
        for item in catalog
        if item["op"] + "." + (item.get("overload") or "default") in SCHEMAS
    ]
    assert len(entries) == 8
    selected = output / "selected-original-catalog.json"
    selected.write_text(json.dumps(entries, indent=2) + "\n")
    for mode in ("graph", "numeric"):
        records = output / f"{mode}-by-overload.json"
        manifest = output / f"{mode}-manifest.json"
        command = [
            sys.executable,
            str(HERE / "run_aten_coverage.py"),
            "--catalog",
            str(selected),
            "--scope",
            "all",
            "--mode",
            mode,
            "--comparison",
            "strict",
            "--out-by-overload",
            str(records),
            "--out-manifest",
            str(manifest),
        ]
        if mode == "numeric":
            command += ["--min-jit-coverage", "100"]
        result = subprocess.run(
            command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        (output / f"{mode}.log").write_text(result.stdout)
        assert result.returncode == 0, result.stdout
        rows = json.loads(records.read_text())
        assert len(rows) == 8 and {row["name"] for row in rows} == set(SCHEMAS)
        assert all(row["status"] == "pass" for row in rows), rows
        if mode == "numeric":
            assert all(
                row.get("evidence_kind") == "jit_reference_value_comparison"
                and row.get("comparison") == "strict"
                for row in rows
            ), rows
        identity = json.loads(manifest.read_text())
        assert (
            identity["code_sha256"]["distance_reference_fixtures.py"]
            == hashlib.sha256(
                (HERE / "distance_reference_fixtures.py").read_bytes()
            ).hexdigest()
        )
        print(f"DISTANCE_CATALOG_PASS mode={mode} cases=8", flush=True)


def check_units():
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(
            DistanceFixtureContracts
        )
    )
    assert result.wasSuccessful()
    assert result.testsRun == 5
    print("DISTANCE_FIXTURE_TESTS_PASS cases=5", flush=True)


if __name__ == "__main__":
    check_units()
    with tempfile.TemporaryDirectory(
        prefix="buddy-distance-catalog-"
    ) as output:
        check_cli(output)
