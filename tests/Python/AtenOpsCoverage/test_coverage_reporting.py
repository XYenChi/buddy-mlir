# RUN: %PYTHON %s
"""Dependency-free regressions for invalid coverage status reporting."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import coverage_reporting as reporting
import run_aten_coverage as runner
import run_unique_numeric_isolated as unique_runner
from run_pytorch_release_audit import verify_coverage

MISSING = object()


def record(name, status="pass"):
    row = {
        "name": name,
        "schema_version": reporting.RESULT_SCHEMA_VERSION,
        "comparison": "strict",
        "evidence_kind": "jit_reference_value_comparison",
    }
    if status is not MISSING:
        row["status"] = status
    return row


class CoverageReportingTests(unittest.TestCase):
    def test_invalid_json_statuses_fail_without_a_numeric_percentage(self):
        statuses = (
            "unknown",
            "pass ",
            MISSING,
            None,
            [],
            ["pass"],
            {},
            True,
            1,
        )
        for status in statuses:
            with self.subTest(status=status):
                rows = [
                    record("good.default"),
                    record("bad.default", status),
                    record("skipped.default", "skip"),
                ]
                summary, code = reporting.evaluate_records(
                    rows, [row["name"] for row in rows], minimum=0
                )
                self.assertEqual(code, 1)
                self.assertIsNone(summary["strict_jit_value_percent"])
                self.assertEqual(summary["strict_jit_value_pass"], 1)
                self.assertEqual(
                    [summary[key] for key in ("pass", "fail", "skip")],
                    [1, 0, 1],
                )
                self.assertEqual(summary["invalid_status_count"], 1)
                self.assertEqual(
                    summary["invalid_statuses"],
                    [
                        {
                            "name": "bad.default",
                            "status": None if status is MISSING else status,
                        }
                    ],
                )

    def test_invalid_status_details_preserve_the_json_values(self):
        rows = [
            record("one.default", {"unexpected": ["pass"]}),
            record("two.default", ["fail", "skip"]),
            record("three.default", MISSING),
        ]
        summary, code = reporting.evaluate_records(
            rows, [row["name"] for row in rows]
        )
        self.assertEqual(code, 1)
        self.assertIsNone(summary["strict_jit_value_percent"])
        self.assertEqual(summary["invalid_status_count"], 3)
        self.assertEqual(
            summary["invalid_statuses"],
            [
                {"name": row["name"], "status": row.get("status")}
                for row in rows
            ],
        )
        self.assertEqual(
            [summary[key] for key in ("pass", "fail", "skip")], [0, 0, 0]
        )
        self.assertEqual(json.loads(json.dumps(summary)), summary)

    def test_invalid_statuses_do_not_inflate_valid_status_counts(self):
        rows = [
            record("passed.default"),
            record("failed.default", "fail"),
            record("skipped.default", "skip"),
            record("invalid.default", "invalid"),
        ]
        summary, code = reporting.evaluate_records(
            rows, [row["name"] for row in rows]
        )
        self.assertEqual(code, 1)
        self.assertEqual(summary["observed"], 4)
        self.assertEqual(summary["expected"], 4)
        self.assertEqual(
            [summary[key] for key in ("pass", "fail", "skip")], [1, 1, 1]
        )
        self.assertEqual(summary["invalid_status_count"], 1)
        self.assertIsNone(summary["strict_jit_value_percent"])

    def test_valid_report_shape_is_unchanged(self):
        rows = [
            record("passed.default"),
            record("failed.default", "fail"),
            record("skipped.default", "skip"),
        ]
        summary, code = reporting.evaluate_records(
            rows, [row["name"] for row in rows]
        )
        self.assertEqual(code, 1)
        self.assertEqual(
            summary,
            {
                "schema_version": reporting.RESULT_SCHEMA_VERSION,
                "scope": "selected_fixed_catalog_overloads",
                "expected": 3,
                "observed": 3,
                "pass": 1,
                "fail": 1,
                "skip": 1,
                "evidence_counts": {"jit_reference_value_comparison": 3},
                "strict_jit_value_pass": 1,
                "strict_jit_value_percent": 100 / 3,
                "duplicates": [],
                "missing": [],
                "extra": [],
                "minimum": None,
            },
        )

    def test_skips_remain_in_the_valid_coverage_denominator(self):
        summary, code = reporting.evaluate_records(
            [record("passed.default"), record("skipped.default", "skip")],
            ["passed.default", "skipped.default"],
            minimum=50,
        )
        self.assertEqual(code, 0)
        self.assertEqual(summary["strict_jit_value_percent"], 50)
        self.assertNotIn("invalid_status_count", summary)
        self.assertNotIn("invalid_statuses", summary)

    def check_printed_summary(self, summary):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            reporting.print_coverage_summary(summary)
        text = output.getvalue()
        prefix = "OVERLOAD_EVIDENCE_SUMMARY "
        json_lines = [
            line for line in text.splitlines() if line.startswith(prefix)
        ]
        self.assertEqual(len(json_lines), 1)
        self.assertEqual(json.loads(json_lines[0][len(prefix) :]), summary)
        return text

    def test_invalid_summary_prints_na_and_preserves_machine_json(self):
        summary, _ = reporting.evaluate_records(
            [record("bad.default", {})], ["bad.default"]
        )
        text = self.check_printed_summary(summary)
        self.assertIn("Strict JIT value coverage is N/A", text)

    def test_valid_summary_preserves_machine_json_without_na(self):
        summary, _ = reporting.evaluate_records(
            [record("good.default")], ["good.default"]
        )
        text = self.check_printed_summary(summary)
        self.assertNotIn("Strict JIT value coverage is N/A", text)
        self.assertNotIn("invalid_status_count", text)
        self.assertNotIn("invalid_statuses", text)

    def test_coverage_cli_preserves_invalid_overload_and_base_op_statuses(self):
        rows = [
            record("add.Tensor"),
            record("add.Scalar", "bogus"),
            record("add.out", MISSING),
        ]

        def run_batch_worker(command, **kwargs):
            frames = [frame for row in rows for frame in (row["name"], row)]
            Path(command[-1]).write_text(
                "".join(json.dumps(frame) + "\n" for frame in frames),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        output = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            catalog = Path(directory) / "catalog.json"
            by_op = Path(directory) / "by-op.json"
            by_overload = Path(directory) / "by-overload.json"
            catalog.write_text(
                json.dumps(
                    [
                        {"op": "add", "overload": overload}
                        for overload in ("Tensor", "Scalar", "out")
                    ]
                ),
                encoding="utf-8",
            )
            argv = [
                "run_aten_coverage.py",
                "--catalog",
                str(catalog),
                "--scope",
                "ops",
                "--ops",
                "add.Tensor,add.Scalar,add.out",
                "--out-by-op",
                str(by_op),
                "--out-by-overload",
                str(by_overload),
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.dict(os.environ),
                patch.object(
                    runner.subprocess, "run", side_effect=run_batch_worker
                ),
                contextlib.redirect_stdout(output),
            ):
                self.assertEqual(runner.main(), 1)
            (aggregate,) = json.loads(by_op.read_text(encoding="utf-8"))
            self.assertEqual(aggregate["status"], "invalid")
            self.assertEqual(aggregate["pass_overload_count"], 1)
            statuses = {
                row["name"]: row["status"]
                for row in json.loads(by_overload.read_text(encoding="utf-8"))
            }
            self.assertEqual(
                statuses,
                {"add.Tensor": "pass", "add.Scalar": "bogus", "add.out": None},
            )
        lines = output.getvalue().splitlines()
        (unique,) = (
            line for line in lines if line.startswith("UNIQUE_OP_SUMMARY ")
        )
        self.assertIn("pass_rate=N/A", unique)
        prefix = "OVERLOAD_EVIDENCE_SUMMARY "
        (evidence,) = (line for line in lines if line.startswith(prefix))
        self.assertIsNone(
            json.loads(evidence[len(prefix) :])["strict_jit_value_percent"]
        )

    def test_isolated_numeric_cli_keeps_invalid_worker_status(self):
        row = record("add.Tensor", ["pass"])
        worker = subprocess.CompletedProcess(
            [], 0, stdout=json.dumps(row).encode("utf-8"), stderr=b""
        )
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory) / "results.jsonl"
            argv = [
                "run_unique_numeric_isolated.py",
                "--out",
                str(journal),
                "--jobs",
                "1",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.dict(os.environ),
                patch.object(
                    unique_runner, "_build_op_list", return_value=[row["name"]]
                ),
                patch.object(unique_runner, "make_manifest", return_value={}),
                patch.object(
                    unique_runner.subprocess, "run", return_value=worker
                ),
                contextlib.redirect_stdout(output),
            ):
                self.assertEqual(unique_runner.main(), 1)
            self.assertEqual(
                json.loads(journal.read_text(encoding="utf-8")), row
            )
        self.assertIn("Strict JIT value coverage is N/A", output.getvalue())

    def test_release_verification_rejects_invalid_status_with_na(self):
        expected = {"bad.default"}
        manifest = {
            "mode": "numeric",
            "comparison": "strict",
            "schema_version": reporting.RESULT_SCHEMA_VERSION,
            "catalog_sha256": "fixture-catalog-digest",
            "torch_distribution": "2.15.0",
            "selected": sorted(expected),
        }
        for status in ("invalid", MISSING, [], {}):
            with self.subTest(status=status):
                with self.assertRaisesRegex(RuntimeError, "N/A") as raised:
                    verify_coverage(
                        [record("bad.default", status)],
                        manifest,
                        expected,
                        "numeric",
                        "fixture-catalog-digest",
                        1,
                        "2.15.0",
                    )
                self.assertEqual(
                    type(raised.exception).__name__, "InvalidCoverageStatuses"
                )


if __name__ == "__main__":
    unittest.main()
