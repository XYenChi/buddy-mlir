# RUN: %PYTHON %s

"""Regression tests for release audit and publication."""

import hashlib
import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import detect_pytorch_release as detect
import generate_aten_coverage_catalog as generator
import run_pytorch_release_audit as audit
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


class ReleaseAuditOutputTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.suite = self.root / "suite"
        self.suite.mkdir()
        self.source = self.root / "pytorch"
        for name in (
            "torchgen/gen.py",
            generator.NATIVE_FUNCTIONS,
            generator.TAGS,
        ):
            path = self.source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# source fixture\n", encoding="utf-8")
        (self.source / ".git").mkdir()
        self.revision = "a" * 40
        self.baseline = [
            {
                "op": "existing",
                "overload": "Tensor",
                "schema": "aten::existing.Tensor(Tensor self) -> Tensor",
                "schema_origin": "pytorch_native",
                "notes": "view_like",
                "has_decomp": True,
                "devices": "cpu",
                "dtypes": ["float32"],
            },
            {
                "op": "old",
                "overload": "default",
                "schema": "legacy fixture",
                "schema_origin": "legacy_fixture",
                "notes": "fixture metadata",
            },
        ]
        for name, data in zip(
            CATALOG_FILES,
            (
                self.baseline,
                [
                    {"op": "existing", "overload_count": 1},
                    {"op": "old", "overload_count": 1},
                ],
                {"pytorch_revision": "b" * 40},
            ),
        ):
            (self.suite / name).write_text(json.dumps(data) + "\n")
        (self.suite / "test_aten_coverage_batch_000.py").write_text(
            'OPS = ["existing.Tensor", "old.default"]\n'
        )
        self.before = {
            path.name: path.read_bytes() for path in self.suite.iterdir()
        }
        self.schemas = {
            "existing.Tensor": "aten::existing.Tensor(Tensor self, Tensor other) -> Tensor",
            "new.default": "aten::new(Tensor self) -> Tensor",
        }
        self.commands = []

    def check_output(self, argv, **kwargs):
        if "-C" in argv:
            return "" if "status" in argv else self.revision + "\n"
        return "c" * 40 + "\n"

    def assert_checkout_unchanged(self):
        self.assertEqual(
            {path.name: path.read_bytes() for path in self.suite.iterdir()},
            self.before,
        )

    def generate(self, out=None):
        with (
            patch.object(
                generator.subprocess, "check_output", self.check_output
            ),
            patch.object(
                generator, "_read_native_schemas", return_value=self.schemas
            ),
        ):
            generator.refresh(
                self.source, self.revision, self.suite, out_dir=out
            )

    def test_generator_redirects_outputs_and_preserves_metadata(self):
        output = self.root / "generated"
        self.generate(output)
        self.assert_checkout_unchanged()
        self.assertEqual(
            {path.name for path in output.iterdir()}, set(CATALOG_FILES)
        )
        rows = read_json(output / CATALOG_FILES[0])
        by_name = {f"{row['op']}.{row['overload']}": row for row in rows}
        self.assertEqual(set(by_name), {*self.schemas, "old.default"})
        for key, value in self.baseline[0].items():
            if key != "schema":
                self.assertEqual(by_name["existing.Tensor"][key], value)
        self.assertEqual(
            by_name["existing.Tensor"]["schema"],
            self.schemas["existing.Tensor"],
        )
        self.assertEqual(by_name["old.default"], self.baseline[1])
        self.assertEqual(
            read_json(output / CATALOG_FILES[2])["pytorch_revision"],
            self.revision,
        )

    def test_generator_default_still_refreshes_the_suite_in_place(self):
        self.generate()
        self.assertNotEqual(
            (self.suite / CATALOG_FILES[0]).read_bytes(),
            self.before[CATALOG_FILES[0]],
        )
        self.assertIn(
            "new.default",
            catalog_names(read_json(self.suite / CATALOG_FILES[0])),
        )

    def test_failed_generation_does_not_modify_checkout_or_publish_partial_files(
        self,
    ):
        output = self.root / "failed"
        write_json = generator._write_json

        def fail_second_file(path, data):
            if path.name == CATALOG_FILES[1]:
                raise OSError("fixture write failure")
            write_json(path, data)

        with (
            patch.object(
                generator, "_write_json", side_effect=fail_second_file
            ),
            self.assertRaisesRegex(OSError, "fixture write failure"),
        ):
            self.generate(output)
        self.assert_checkout_unchanged()
        self.assertEqual(list(output.iterdir()), [])

    def test_generator_cli_accepts_an_independent_output_directory(self):
        output = self.root / "generated"
        with (
            patch.object(
                sys,
                "argv",
                [
                    "generate",
                    "--pytorch-source",
                    str(self.source),
                    "--pytorch-revision",
                    self.revision,
                    "--out-dir",
                    str(output),
                ],
            ),
            patch.object(generator, "refresh") as refresh_catalog,
        ):
            self.assertEqual(generator.main(), 0)
        refresh_catalog.assert_called_once_with(
            self.source, self.revision, out_dir=output
        )

    def run_audit(self, output, failure=None):
        version = "2.15.0+cpu"

        def logged(argv, log):
            self.commands.append(argv)
            log.write_text("fixture command\n")
            if Path(argv[1]).name == "generate_aten_coverage_catalog.py":
                self.assertEqual(
                    Path(argv[argv.index("--out-dir") + 1]), output
                )
                if failure == "generation":
                    return 1
                self.generate(output)
                return 0
            mode = argv[argv.index("--mode") + 1]
            if failure == mode:
                raise RuntimeError("fixture coverage process failed")
            catalog = Path(argv[argv.index("--catalog") + 1])
            self.assertEqual(catalog, output / CATALOG_FILES[0])
            expected = catalog_names(read_json(catalog))
            manifest = {
                "mode": mode,
                "comparison": "strict",
                "schema_version": RESULT_SCHEMA_VERSION,
                "catalog_sha256": hashlib.sha256(
                    catalog.read_bytes()
                ).hexdigest(),
                "torch_distribution": version,
                "selected": sorted(expected),
            }
            rows = [
                {
                    "name": name,
                    "status": "pass",
                    "comparison": "strict",
                    "schema_version": RESULT_SCHEMA_VERSION,
                    "evidence_kind": "graph_lowering_only"
                    if mode == "graph"
                    else "jit_reference_value_comparison",
                }
                for name in sorted(expected)
            ]
            if failure == f"invalid_{mode}":
                rows[0]["status"] = "PASS"
            Path(argv[argv.index("--out-by-overload") + 1]).write_text(
                json.dumps(rows)
            )
            Path(argv[argv.index("--out-manifest") + 1]).write_text(
                json.dumps(manifest)
            )
            return 0

        build = self.root / "build"
        frontend = SimpleNamespace(
            __file__=str(build / "python_packages/buddy/compiler/frontend.py")
        )
        torch = SimpleNamespace(
            __version__=version,
            __file__=str(self.root / "torch/__init__.py"),
            version=SimpleNamespace(git_version=self.revision),
        )
        with (
            patch.object(
                sys,
                "argv",
                [
                    "audit",
                    "--pytorch-tag",
                    "v2.15.0",
                    "--pytorch-revision",
                    self.revision,
                    "--pytorch-source",
                    str(self.source),
                    "--out-dir",
                    str(output),
                ],
            ),
            patch.dict(
                sys.modules,
                {
                    "torch": torch,
                    "buddy": SimpleNamespace(),
                    "buddy.compiler": SimpleNamespace(frontend=frontend),
                },
            ),
            patch.dict(os.environ, {"BUDDY_MLIR_BUILD_DIR": str(build)}),
            patch.object(audit, "SUITE", self.suite),
            patch.object(audit, "CATALOG", self.suite / CATALOG_FILES[0]),
            patch.object(audit, "run_logged", side_effect=logged),
            patch.object(audit.subprocess, "check_output", self.check_output),
            patch.object(audit, "write_step_summary"),
        ):
            return audit.main()

    def test_audit_reads_generated_catalog_and_keeps_the_same_baseline_on_retry(
        self,
    ):
        reports = []
        for attempt in ("first", "retry"):
            output = self.root / attempt
            self.assertEqual(self.run_audit(output), 0)
            self.assert_checkout_unchanged()
            reports.append(read_json(output / "summary.json"))
        for report in reports:
            self.assertEqual(
                report["baseline_catalog_files_sha256"],
                catalog_file_hashes(self.suite),
            )
            self.assertEqual(
                report["native_schema_changes"],
                {
                    "added": ["new.default"],
                    "removed": [],
                    "changed": ["existing.Tensor"],
                },
            )
            self.assertEqual(
                report["catalog"], {"overloads": 3, "native": 2, "legacy": 1}
            )
        self.assertEqual(len(self.commands), 6)

    def test_invalid_status_reports_na_without_completing_the_audit(self):
        for mode in ("graph", "numeric"):
            with self.subTest(mode=mode):
                output = self.root / f"invalid-{mode}"
                step_summary = self.root / f"invalid-{mode}-step.md"
                with (
                    patch.dict(
                        os.environ, {"GITHUB_STEP_SUMMARY": str(step_summary)}
                    ),
                    self.assertRaisesRegex(
                        audit.InvalidCoverageStatuses, "N/A"
                    ),
                ):
                    self.run_audit(output, f"invalid_{mode}")
                message = step_summary.read_text()
                self.assertIn("## Incomplete ATen audit", message)
                self.assertIn("N/A", message)
                self.assertIn(f"{mode.capitalize()} coverage", message)
                self.assertFalse((output / "summary.json").exists())
                self.assert_checkout_unchanged()

    def test_audit_failure_leaves_the_checked_in_catalog_unchanged(self):
        for failure, message in (
            ("generation", "Catalog generation failed"),
            ("graph", "fixture coverage process failed"),
        ):
            with self.subTest(failure=failure):
                output = self.root / failure
                with self.assertRaisesRegex(RuntimeError, message):
                    self.run_audit(output, failure)
                self.assert_checkout_unchanged()
                self.assertFalse((output / "summary.json").exists())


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
