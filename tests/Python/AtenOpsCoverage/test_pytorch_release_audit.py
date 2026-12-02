# RUN: %PYTHON %s

"""Regression tests for release audit and publication."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from coverage_reporting import RESULT_SCHEMA_VERSION
from publish_pytorch_release_audit import RELEASE_SUMMARY, prepare_publication
from run_pytorch_release_audit import (
    CATALOG_FILES,
    read_json,
    schema_changes,
    verify_coverage,
)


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


class ReleasePublicationTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.artifact = Path(temporary.name) / "artifact"
        self.artifact.mkdir()
        self.target = Path(temporary.name) / "checkout"
        self.target.mkdir()
        self.tag = "v2.15.0"
        self.revision = "a" * 40
        version = "2.15.0+cpu"
        self.write(
            CATALOG_FILES[0],
            [
                {
                    "op": "add",
                    "overload": "Tensor",
                    "schema_origin": "pytorch_native",
                }
            ],
        )
        self.write(CATALOG_FILES[1], [{"op": "add", "overload_count": 1}])
        self.write(
            CATALOG_FILES[2],
            {
                "pytorch_revision": self.revision,
                "pytorch_native_overloads": 1,
                "legacy_fixture_overloads": 0,
            },
        )
        digest = hashlib.sha256(
            (self.artifact / CATALOG_FILES[0]).read_bytes()
        ).hexdigest()
        evidence = {
            "comparison": "strict",
            "schema_version": RESULT_SCHEMA_VERSION,
        }
        name = "add.Tensor"
        coverage = {}
        for mode, status, evidence_kind in (
            ("graph", "pass", "graph_lowering_only"),
            ("numeric", "fail", "unclassified"),
        ):
            manifest = {
                **evidence,
                "mode": mode,
                "catalog_sha256": digest,
                "torch_distribution": version,
                "selected": [name],
            }
            records = [
                {
                    **evidence,
                    "name": name,
                    "status": status,
                    "evidence_kind": evidence_kind,
                }
            ]
            self.write(f"{mode}-manifest.json", manifest)
            self.write(f"{mode}.json", records)
            coverage[mode] = verify_coverage(
                records,
                manifest,
                {name},
                mode,
                digest,
                int(status == "fail"),
                version,
            )
        self.report = {
            "audit_status": "complete_with_findings",
            "pytorch_tag": self.tag,
            "pytorch_source_revision": self.revision,
            "pytorch_runtime_version": version,
            "pytorch_runtime_revision": "b" * 40,
            "pytorch_runtime_path": "/ci/torch",
            "buddy_frontend": "/ci/buddy",
            "buddy_revision": "c" * 40,
            "llvm_revision": "d" * 40,
            "baseline_pytorch_revision": "e" * 40,
            "catalog": {"overloads": 1, "native": 1, "legacy": 0},
            "native_schema_changes": {
                "added": [name],
                "removed": [],
                "changed": [],
            },
            "coverage": coverage,
        }
        self.write("summary.json", self.report)

    def write(self, name, data):
        (self.artifact / name).write_text(
            json.dumps(data) + "\n", encoding="utf-8"
        )

    def publish(self):
        prepare_publication(self.artifact, self.target, self.tag, self.revision)

    def test_publishes_catalog_and_stable_summary_with_findings(self):
        self.publish()
        self.assertEqual(
            {path.name for path in self.target.iterdir()},
            {*CATALOG_FILES, RELEASE_SUMMARY},
        )
        for name in CATALOG_FILES:
            self.assertEqual(
                (self.target / name).read_bytes(),
                (self.artifact / name).read_bytes(),
            )
        summary_path = self.target / RELEASE_SUMMARY
        summary = read_json(summary_path)
        self.assertEqual(summary["coverage"]["numeric"]["fail"], 1)
        self.assertEqual(
            summary["coverage"]["numeric"]["strict_jit_value_pass"], 0
        )
        self.assertEqual(
            summary["native_schema_changes"]["added"], ["add.Tensor"]
        )
        self.assertNotIn("pytorch_runtime_path", summary)
        self.assertNotIn("buddy_frontend", summary)

        self.report["buddy_revision"] = "f" * 40
        self.report["native_schema_changes"]["added"] = []
        self.write("summary.json", self.report)
        self.publish()
        self.assertEqual(read_json(summary_path), summary)

    def test_incomplete_manifest_or_wrong_catalog_cannot_be_published(self):
        for name, replacement, error in (
            ("numeric.json", [], "complete report"),
            (CATALOG_FILES[1], [], "Unique operator index"),
            (
                "summary.json",
                {**self.report, "pytorch_tag": "v2.14.0"},
                "release",
            ),
        ):
            with self.subTest(name=name):
                original = read_json(self.artifact / name)
                self.write(name, replacement)
                with self.assertRaisesRegex(RuntimeError, error):
                    self.publish()
                self.assertEqual(list(self.target.iterdir()), [])
                self.write(name, original)

        path = self.artifact / CATALOG_FILES[0]
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaisesRegex(RuntimeError, "coverage manifest"):
            self.publish()
        self.assertEqual(list(self.target.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
