# RUN: %PYTHON %s
"""Only replace malformed generic parameters for the exact three AA vec APIs."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import aten_coverage_runner as runner
import coverage_reporting as reporting
import torch
from antialias_reference_fixtures import (
    VERIFIED_ANTIALIAS_VEC_OVERLOADS,
    antialias_vec_fixture,
)

SUITE = Path(__file__).resolve().parent


class AntialiasVecFixtureTests(unittest.TestCase):
    def test_exact_original_schemas_are_valid(self):
        self.assertEqual(len(VERIFIED_ANTIALIAS_VEC_OVERLOADS), 3)
        for name in VERIFIED_ANTIALIAS_VEC_OVERLOADS:
            packet, overload = name.rsplit(".", 1)
            target = getattr(getattr(torch.ops.aten, packet), overload)
            args, kwargs = antialias_vec_fixture(name, target._schema)
            self.assertEqual(tuple(args[0].shape), (1, 2, 5, 7))
            self.assertEqual(args[1:], [[3, 4], False, None])
            self.assertEqual(tuple(target(*args, **kwargs).shape), (1, 2, 3, 4))

    def test_unrelated_or_mismatched_schema_is_rejected(self):
        name = "_upsample_bilinear2d_aa.vec"
        self.assertIsNone(
            antialias_vec_fixture(
                name,
                SimpleNamespace(
                    name="aten::upsample_nearest2d", overload_name="vec"
                ),
            )
        )
        self.assertIsNone(
            antialias_vec_fixture(
                name,
                SimpleNamespace(
                    name="aten::_upsample_bilinear2d_aa",
                    overload_name="default",
                ),
            )
        )
        self.assertIsNone(
            antialias_vec_fixture(
                "upsample_nearest2d.vec",
                torch.ops.aten.upsample_nearest2d.vec._schema,
            )
        )

    def test_caller_templates_and_errors_take_precedence(self):
        name = "_upsample_bilinear2d_aa.vec"
        schema = torch.ops.aten._upsample_bilinear2d_aa.vec._schema
        provided = ([torch.ones(1, 1, 2, 2), [4, 3], True, None], {})
        with patch.object(
            runner,
            "antialias_vec_fixture",
            side_effect=AssertionError("caller template was replaced"),
        ):
            actual = runner._get_inputs_for_op(
                name, schema, {name: lambda: provided}
            )
            self.assertIs(actual[0], provided[0])
            self.assertIs(actual[1], provided[1])

            def fail():
                raise ValueError("explicit_caller_error")

            actual = runner._get_inputs_for_op(name, schema, {name: fail})
            self.assertEqual(actual.status, "skip")
            self.assertEqual(actual.reason, "template:explicit_caller_error")

    def test_fixture_source_changes_manifest_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            copy = Path(directory)
            for original in SUITE.glob("*.py"):
                (copy / original.name).write_bytes(original.read_bytes())
            (copy / "aten_coverage_catalog.json").write_bytes(
                (SUITE / "aten_coverage_catalog.json").read_bytes()
            )
            with patch.object(
                reporting, "native_build_fingerprint", return_value={}
            ):
                before = reporting.make_manifest(
                    copy, ["_upsample_bilinear2d_aa.vec"], "numeric"
                )
                fixture = copy / "antialias_reference_fixtures.py"
                fixture.write_text(
                    fixture.read_text()
                    + "\n# A changed fixture must invalidate the prior identity.\n"
                )
                after = reporting.make_manifest(
                    copy, ["_upsample_bilinear2d_aa.vec"], "numeric"
                )
            changed = {
                name
                for name, digest in before["code_sha256"].items()
                if digest != after["code_sha256"][name]
            }
            self.assertEqual(changed, {"antialias_reference_fixtures.py"})


def check_factories():
    result = unittest.TextTestRunner().run(
        unittest.defaultTestLoader.loadTestsFromTestCase(
            AntialiasVecFixtureTests
        )
    )
    assert result.wasSuccessful()
    print("ANTIALIAS_VEC_FIXTURE_TESTS_PASS cases=4", flush=True)


def check_cli(directory):
    root = Path(directory)
    entries = json.loads((SUITE / "aten_coverage_catalog.json").read_text())
    selected = [
        row
        for row in entries
        if f"{row['op']}.{row['overload']}" in VERIFIED_ANTIALIAS_VEC_OVERLOADS
    ]
    assert len(selected) == 3
    catalog = root / "catalog.json"
    catalog.write_text(json.dumps(selected))
    for mode in ("graph", "numeric"):
        records = root / f"{mode}.json"
        command = [
            sys.executable,
            str(SUITE / "run_aten_coverage.py"),
            "--catalog",
            str(catalog),
            "--scope",
            "all",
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
            command += ["--min-jit-coverage", "100"]
        subprocess.run(command, check=True)
        rows = json.loads(records.read_text())
        assert (
            len(rows) == 3
            and {row["name"] for row in rows}
            == VERIFIED_ANTIALIAS_VEC_OVERLOADS
        )
        assert all(row["status"] == "pass" for row in rows)
        expected_kind = (
            "jit_reference_value_comparison"
            if mode == "numeric"
            else "graph_import_and_lowering_only"
        )
        assert all(
            row["evidence_kind"] == expected_kind
            and row["comparison"] == "strict"
            for row in rows
        )
        print(f"ANTIALIAS_VEC_CATALOG_PASS mode={mode} cases=3", flush=True)


if __name__ == "__main__":
    check_factories()
    with tempfile.TemporaryDirectory() as directory:
        check_cli(directory)
