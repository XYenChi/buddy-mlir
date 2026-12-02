# RUN: %PYTHON %s

"""Regression tests for the release audit's completion criteria."""

import unittest

from coverage_reporting import RESULT_SCHEMA_VERSION
from run_pytorch_release_audit import schema_changes, verify_coverage


class ReleaseAuditTests(unittest.TestCase):
    def setUp(self):
        self.names = {"add.Tensor", "mul.Tensor", "relu.default"}
        self.records = [
            self.record("add.Tensor", "pass", "jit_reference_value_comparison"),
            self.record(
                "mul.Tensor", "pass", "jit_metadata_and_limited_semantics_only"
            ),
            self.record("relu.default", "fail", "unclassified"),
        ]
        self.manifest = {
            "mode": "numeric",
            "comparison": "strict",
            "schema_version": RESULT_SCHEMA_VERSION,
            "catalog_sha256": "this-run",
            "torch_distribution": "2.15.0+cpu",
            "selected": sorted(self.names),
        }

    def record(self, name, status, evidence_kind):
        return {
            "name": name,
            "status": status,
            "schema_version": RESULT_SCHEMA_VERSION,
            "comparison": "strict",
            "evidence_kind": evidence_kind,
        }

    def verify(self, records, exit_code):
        return verify_coverage(
            records,
            self.manifest,
            self.names,
            "numeric",
            "this-run",
            exit_code,
            "2.15.0",
        )

    def test_complete_report_with_failures_is_accepted(self):
        summary = self.verify(self.records, 1)
        self.assertEqual(summary["pass"], 2)
        self.assertEqual(summary["fail"], 1)
        self.assertEqual(summary["strict_jit_value_pass"], 1)
        self.assertAlmostEqual(summary["strict_jit_value_percent"], 100 / 3)

    def test_missing_duplicate_or_inconsistent_exit_fails(self):
        cases = [
            (self.records[:-1], 1),
            ([*self.records[:-1], self.records[0]], 1),
            (self.records, 0),
            (self.records, -11),
        ]
        for rows, exit_code in cases:
            with (
                self.subTest(rows=rows, exit_code=exit_code),
                self.assertRaisesRegex(RuntimeError, "complete report"),
            ):
                self.verify(rows, exit_code)

    def test_wrong_manifest_cannot_checkpoint_a_release(self):
        for field, value in (
            ("catalog_sha256", "older-run"),
            ("torch_distribution", "2.14.0+cpu"),
            ("mode", "graph"),
        ):
            with self.subTest(field=field):
                original = self.manifest[field]
                self.manifest[field] = value
                with self.assertRaisesRegex(RuntimeError, "manifest"):
                    self.verify(self.records, 1)
                self.manifest[field] = original

    def test_schema_diff_excludes_legacy_fixtures(self):
        def row(op, schema, origin="pytorch_native"):
            return {
                "op": op,
                "overload": "default",
                "schema": schema,
                "schema_origin": origin,
            }

        previous = [row("abs", "same"), row("add", "old"), row("removed", "x")]
        current = [
            row("abs", "same"),
            row("add", "new"),
            row("added", "x"),
            row("removed", "x", "legacy_fixture"),
        ]
        self.assertEqual(
            schema_changes(previous, current),
            {
                "added": ["added.default"],
                "removed": ["removed.default"],
                "changed": ["add.default"],
            },
        )


if __name__ == "__main__":
    unittest.main()
