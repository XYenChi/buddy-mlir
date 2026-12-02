# RUN: %PYTHON %s

"""Regression tests for release audit and publication."""

import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import detect_pytorch_release as detect
from coverage_reporting import RESULT_SCHEMA_VERSION
from publish_pytorch_release_audit import prepare_publication
from run_pytorch_release_audit import (
    CATALOG_FILES,
    RELEASE_SUMMARY,
    REPORT_VERSION,
    catalog_file_hashes,
    catalog_names,
    read_json,
    run_logged,
    schema_changes,
    verify_coverage,
)


class ReleaseDetectionTests(unittest.TestCase):
    def test_resolves_annotated_release_and_rejects_prereleases(self):
        release = {"tag_name": "v2.15.0", "draft": False, "prerelease": False}
        tag = "a" * 40
        revision = "b" * 40
        refs = f"{tag}\trefs/tags/v2.15.0\n{revision}\trefs/tags/v2.15.0^{{}}\n"
        with (
            patch.object(detect, "gh_api", return_value=release),
            patch.object(detect.subprocess, "check_output", return_value=refs),
        ):
            self.assertEqual(detect.resolve_release(), ("v2.15.0", revision))
            release["prerelease"] = True
            with self.assertRaisesRegex(RuntimeError, "Unexpected"):
                detect.resolve_release()

    def test_durable_checkpoint_requires_all_catalog_hashes(self):
        with TemporaryDirectory() as tmp:
            report = Path(tmp) / RELEASE_SUMMARY
            hashes = {"catalog": "a", "index": "b", "source": "c"}
            report.write_text(
                json.dumps(
                    {
                        "report_version": REPORT_VERSION,
                        "audit_status": "complete_with_findings",
                        "pytorch_tag": "v2.15.0",
                        "pytorch_source_revision": "commit",
                        "catalog_files_sha256": hashes,
                    }
                )
            )
            self.assertTrue(
                detect.release_published(report, "v2.15.0", "commit", hashes)
            )
            changed = {**hashes, "index": "new"}
            self.assertFalse(
                detect.release_published(report, "v2.15.0", "commit", changed)
            )
            self.assertNotEqual(
                detect.artifact_name("v2.15.0", "commit", hashes),
                detect.artifact_name("v2.15.0", "commit", changed),
            )
            report.write_text("{")
            self.assertFalse(
                detect.release_published(report, "v2.15.0", "commit", hashes)
            )

    def test_reuses_newest_trusted_artifact_even_if_publication_failed(self):
        repo = "owner/buddy-mlir"
        workflow = ".github/workflows/pytorch-aten-release.yml"
        head = "a" * 40
        name = "production-report"

        def artifact(identifier, producer_id=1, branch="main", expired=False):
            return {
                "id": identifier,
                "created_at": f"2026-12-0{identifier}T00:00:00Z",
                "name": name,
                "expired": expired,
                "workflow_run": {
                    "id": identifier + 10,
                    "repository_id": 1,
                    "head_repository_id": producer_id,
                    "head_branch": branch,
                    "head_sha": head,
                },
            }

        pages = [
            {"artifacts": [artifact(1), artifact(5, producer_id=2)]},
            {
                "artifacts": [
                    artifact(4, expired=True),
                    artifact(3),
                    artifact(2),
                ]
            },
        ]
        run = {
            "path": workflow + "@main",
            "head_sha": head,
            "head_branch": "main",
            "status": "completed",
            "event": "workflow_dispatch",
            "conclusion": "failure",
        }
        with patch.object(
            detect, "gh_api", side_effect=[pages, {**run, "event": "push"}, run]
        ) as call:
            self.assertEqual(
                detect.find_cached_report(repo, 1, workflow, "main", name),
                (12, 2, head),
            )
            self.assertEqual(call.call_count, 3)
            self.assertIn("--slurp", call.call_args_list[0].args)
            self.assertTrue(call.call_args_list[1].args[0].endswith("/13"))

    def test_manual_audit_bypasses_checkpoints(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "output"
            with (
                patch.dict(
                    os.environ,
                    {
                        "GITHUB_EVENT_NAME": "workflow_dispatch",
                        "GITHUB_OUTPUT": str(output),
                    },
                ),
                patch.object(
                    detect, "resolve_release", return_value=("v2.15.0", "sha")
                ),
                patch.object(
                    detect, "catalog_file_hashes", return_value={"file": "hash"}
                ),
                patch.object(detect, "release_published") as checkpoint,
                patch.object(detect, "find_cached_report") as cached,
            ):
                detect.main()
            checkpoint.assert_not_called()
            cached.assert_not_called()
            self.assertIn("run_audit=true\n", output.read_text())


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
            "2.15.0+cpu",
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
            ("torch_distribution", "2.15.0+cu124"),
            ("mode", "graph"),
        ):
            with self.subTest(field=field):
                original = self.manifest[field]
                self.manifest[field] = value
                with self.assertRaisesRegex(RuntimeError, "manifest"):
                    self.verify(self.records, 1)
                self.manifest[field] = original

    def test_child_uses_absolute_build_paths_from_the_calling_directory(self):
        builds = {
            "BUDDY_MLIR_BUILD_DIR": "buddy/build",
            "LLVM_MLIR_BUILD_DIR": "llvm/build",
        }
        command = [
            sys.executable,
            "-c",
            "import os, sys; print(*(os.environ[key] for key in sys.argv[1:]), sep='\\n')",
            *builds,
        ]
        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ, builds),
            patch("run_pytorch_release_audit.REPO", tmp),
        ):
            log = Path(tmp) / "child.log"
            self.assertEqual(run_logged(command, log), 0)
            self.assertEqual(
                log.read_text().splitlines(),
                [str(Path(value).resolve()) for value in builds.values()],
            )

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
        self.buddy_revision = "c" * 40
        self.baseline_revision = "e" * 40
        self.write(CATALOG_FILES[0], [], directory=self.target)
        self.write(CATALOG_FILES[1], [], directory=self.target)
        self.write(
            CATALOG_FILES[2],
            {"pytorch_revision": self.baseline_revision},
            directory=self.target,
        )
        version = "2.15.0+cpu"
        self.write(
            CATALOG_FILES[0],
            [
                {
                    "op": "add",
                    "overload": "Tensor",
                    "schema_origin": "pytorch_native",
                    "schema": "add.Tensor(Tensor self, Tensor other) -> Tensor",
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
        hashes = catalog_file_hashes(self.artifact)
        digest = hashes[CATALOG_FILES[0]]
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
                "code_sha256": {"aten_coverage_worker.py": "this-worker"},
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
            "report_version": REPORT_VERSION,
            "audit_status": "complete_with_findings",
            "pytorch_tag": self.tag,
            "pytorch_source_revision": self.revision,
            "pytorch_runtime_version": version,
            "pytorch_runtime_revision": "b" * 40,
            "pytorch_runtime_path": "/ci/torch",
            "buddy_frontend": "/ci/buddy",
            "buddy_revision": self.buddy_revision,
            "llvm_revision": "d" * 40,
            "baseline_pytorch_revision": self.baseline_revision,
            "baseline_catalog_files_sha256": catalog_file_hashes(self.target),
            "catalog_files_sha256": hashes,
            "catalog": {"overloads": 1, "native": 1, "legacy": 0},
            "native_schema_changes": {
                "added": [name],
                "removed": [],
                "changed": [],
            },
            "coverage": coverage,
        }
        self.write("summary.json", self.report)

    def write(self, name, data, directory=None):
        ((directory or self.artifact) / name).write_text(
            json.dumps(data) + "\n", encoding="utf-8"
        )

    def publish(self):
        prepare_publication(
            self.artifact,
            self.target,
            self.tag,
            self.revision,
            self.buddy_revision,
        )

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

        self.publish()
        self.assertEqual(read_json(summary_path), summary)

    def test_same_release_can_update_coverage_on_a_new_buddy_revision(self):
        self.publish()
        self.buddy_revision = "f" * 40
        numeric = read_json(self.artifact / "numeric.json")
        numeric[0].update(
            status="pass", evidence_kind="jit_reference_value_comparison"
        )
        manifest = read_json(self.artifact / "numeric-manifest.json")
        self.write("numeric.json", numeric)
        catalog = read_json(self.artifact / CATALOG_FILES[0])
        self.report.update(
            buddy_revision=self.buddy_revision,
            baseline_pytorch_revision=self.revision,
            baseline_catalog_files_sha256=catalog_file_hashes(self.target),
            native_schema_changes={"added": [], "removed": [], "changed": []},
            audit_status="complete",
        )
        self.report["coverage"]["numeric"] = verify_coverage(
            numeric,
            manifest,
            catalog_names(catalog),
            "numeric",
            manifest["catalog_sha256"],
            0,
            self.report["pytorch_runtime_version"],
        )
        self.write("summary.json", self.report)
        self.publish()
        summary = read_json(self.target / RELEASE_SUMMARY)
        self.assertEqual(summary["buddy_revision"], self.buddy_revision)
        self.assertEqual(
            summary["coverage"]["numeric"]["strict_jit_value_pass"], 1
        )

    def test_refuses_to_overwrite_a_changed_baseline(self):
        stale = self.target / CATALOG_FILES[2]
        stale.write_text(json.dumps({"pytorch_revision": "new-baseline"}))
        hashes = catalog_file_hashes(self.target)
        with self.assertRaisesRegex(
            RuntimeError, "Catalog files changed after the audit"
        ):
            self.publish()
        self.assertEqual(catalog_file_hashes(self.target), hashes)
        self.assertFalse((self.target / RELEASE_SUMMARY).exists())

    def test_rejects_mixed_mode_inputs(self):
        manifest = read_json(self.artifact / "numeric-manifest.json")
        manifest["code_sha256"]["aten_coverage_worker.py"] = "other-worker"
        self.write("numeric-manifest.json", manifest)
        with self.assertRaisesRegex(RuntimeError, "different audit inputs"):
            self.publish()

    def test_rejects_an_unrelated_producer(self):
        self.buddy_revision = "0" * 40
        with self.assertRaisesRegex(RuntimeError, "selected Buddy revision"):
            self.publish()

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
                self.assertFalse((self.target / RELEASE_SUMMARY).exists())
                self.write(name, original)

        path = self.artifact / CATALOG_FILES[0]
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaisesRegex(RuntimeError, "recorded hashes"):
            self.publish()
        self.assertFalse((self.target / RELEASE_SUMMARY).exists())


if __name__ == "__main__":
    unittest.main()
