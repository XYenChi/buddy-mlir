#!/usr/bin/env python3
"""Contract tests for PyTorch series selection and actual build validation."""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "pytorch_versions.py"
SPEC = importlib.util.spec_from_file_location("pytorch_versions", SCRIPT)
VERSIONS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VERSIONS)


class SeriesSelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.config = Path(self.temp.name) / "versions.json"
        self.write_config({"series": ["3.0", "2.99", "2.98"]})

    def write_config(self, value):
        self.config.write_text(json.dumps(value), encoding="utf-8")

    def select(self, override=None):
        return VERSIONS.selected_versions(override, self.config)

    def test_defaults_use_all_three_distinct_series_in_order(self):
        self.assertEqual(self.select(), ["3.0", "2.99", "2.98"])

    def test_override_allows_one_two_or_three_series(self):
        for values in (["2.98"], ["2.98", "3.0"], ["2.98", "3.0", "2.99"]):
            with self.subTest(values=values):
                self.assertEqual(self.select(json.dumps(values)), values)

    def test_retry_preserves_original_input_and_allows_explicit_override(self):
        original = json.dumps({"pytorch_versions": '["2.98"]'})
        with patch.dict(os.environ, {"BUDDY_CI_SOURCE_INPUTS": original}):
            self.assertEqual(self.select(""), ["2.98"])
            self.assertEqual(self.select('["3.0"]'), ["3.0"])

    def test_retry_without_a_version_override_uses_the_defaults(self):
        with patch.dict(os.environ, {"BUDDY_CI_SOURCE_INPUTS": "{}"}):
            self.assertEqual(self.select(""), ["3.0", "2.99", "2.98"])

    def test_override_is_ordered_deduplicated_and_never_truncated(self):
        self.assertEqual(
            self.select('["2.98", "3.0", "2.98", "2.99"]'),
            ["2.98", "3.0", "2.99"],
        )

    def test_four_distinct_series_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "at most three"):
            self.select('["3.0", "2.99", "2.98", "2.97"]')

    def test_empty_dispatch_input_uses_all_defaults(self):
        for value in (None, "", "  \n"):
            with self.subTest(value=value):
                self.assertEqual(self.select(value), ["3.0", "2.99", "2.98"])

    def test_rejects_empty_wrong_type_patch_and_unsafe_series(self):
        invalid = [
            "not-json",
            "[]",
            "{}",
            '"2.15"',
            "[true]",
            "[215]",
            '[""]',
            '["2"]',
            '["2.15.0"]',
            '["2.15.*"]',
            '["2.15rc1"]',
            '["2.15+cpu"]',
            '["2.015"]',
            '[" 2.15"]',
            '["2.15\\n"]',
            '["$(touch should-not-exist)"]',
            '["--index-url"]',
        ]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.select(value)

    def test_bad_default_config_fails_instead_of_falling_back(self):
        invalid = [
            [],
            {},
            {"series": []},
            {"series": ["3.0"]},
            {"series": ["3.0", "2.99"]},
            {"series": ["3.0", "2.99", "2.98", "2.97"]},
            {"series": ["3.0", "3.0", "2.98"]},
            {"series": ["3.0", "2.99", "2.98.1"]},
            {"series": ["3.0", "2.99", "2.98"], "smoke_count": 2},
            {"compat": ["3.0", "2.99", "2.98"]},
        ]
        for value in invalid:
            self.write_config(value)
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.select()

    def test_dependency_input_defaults_or_uses_series_override(self):
        self.assertEqual(
            VERSIONS.selected_dependency_version(config=self.config), "3.0"
        )
        self.assertEqual(
            VERSIONS.selected_dependency_version("2.98", self.config), "2.98"
        )

    def test_dependency_input_rejects_exact_patch_ranges_and_shell_text(self):
        for value in (
            " ",
            "2.15.0",
            ">=2.15",
            '["2.15"]',
            "$(touch marker)",
            None,
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                VERSIONS.selected_dependency_version(value, self.config)

    def test_missing_config_fails_clearly(self):
        self.config.unlink()
        with self.assertRaisesRegex(ValueError, "Cannot read"):
            self.select()

    def test_repository_defaults_have_exactly_three_distinct_series(self):
        series = VERSIONS.selected_versions()
        self.assertEqual(len(series), 3)
        self.assertEqual(len(set(series)), 3)
        for value in series:
            self.assertEqual(VERSIONS.validate_series(value), value)

    def cli(self, *args):
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--config", str(self.config), *args],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_cli_formats_and_first_selected_series(self):
        override = '["2.98", "3.0", "2.99"]'
        result = self.cli("--override", override)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), ["2.98", "3.0", "2.99"])
        result = self.cli("--override", override, "--format", "lines")
        self.assertEqual(result.stdout, "2.98\n3.0\n2.99\n")
        result = self.cli("--override", override, "--first")
        self.assertEqual(result.stdout, "2.98\n")

    def test_cli_invalid_override_has_no_output_or_traceback(self):
        for value in ("[]", '["2.15.0"]', '["3.0", "2.99", "2.98", "2.97"]'):
            result = self.cli("--override", value)
            with self.subTest(value=value):
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertNotIn("Traceback", result.stderr)

    def test_legacy_profiles_return_the_same_three_defaults(self):
        for profile in ("compat", "smoke"):
            result = self.cli("--profile", profile)
            with self.subTest(profile=profile):
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(
                    json.loads(result.stdout), ["3.0", "2.99", "2.98"]
                )

    def test_legacy_profiles_do_not_truncate_override(self):
        for profile in ("compat", "smoke"):
            result = self.cli(
                "--profile", profile, "--override", '["2.98", "3.0", "2.99"]'
            )
            with self.subTest(profile=profile):
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(
                    json.loads(result.stdout), ["2.98", "3.0", "2.99"]
                )


class ActualBuildTests(unittest.TestCase):
    def test_stable_release_postrelease_and_local_builds_match(self):
        for actual in (
            "2.15",
            "2.15.0",
            "2.15.1",
            "2.15.0.1",
            "2.15.post1",
            "2.15.1.post1+cpu",
            "2.15.2.post0+cu130",
            "2.15.23+cpu",
            "2.15.2+cu130",
            "2.15.2+CPU",
            "2.15.2+cpu.cxx11_abi-1",
        ):
            with self.subTest(actual=actual):
                self.assertTrue(VERSIONS.matches_series(actual, "2.15"))

    def test_prerelease_dev_and_malformed_builds_do_not_match(self):
        invalid = (
            None,
            2.15,
            "2.15.0a0",
            "2.15.0b1+cpu",
            "2.15.1rc1",
            "2.15.0.dev20261201+cpu",
            "2.15.0a0+git123",
            "2.15.0.post1.dev20261201+cpu",
            "2.15.1.post",
            "2.15.1.post01",
            "v2.15.0",
            "2.15.01",
            "2.15.0+",
            "2.15.0+cpu.",
            "2.15.0+-cpu",
            "2.15.0+cpu$(touch marker)",
            "2.15.0\n",
        )
        for actual in invalid:
            with self.subTest(actual=actual):
                self.assertFalse(VERSIONS.matches_series(actual, "2.15"))

    def test_other_series_and_prefix_lookalikes_do_not_match(self):
        for actual in ("2.14.9+cpu", "2.16.0", "2.150.1", "12.15.1"):
            with self.subTest(actual=actual):
                self.assertFalse(VERSIONS.matches_series(actual, "2.15"))

    def test_invalid_expected_series_is_an_error(self):
        for series in ("2.15.0", "2.15.*", "", None):
            with self.subTest(series=series), self.assertRaises(ValueError):
                VERSIONS.matches_series("2.15.1+cpu", series)


if __name__ == "__main__":
    unittest.main()
