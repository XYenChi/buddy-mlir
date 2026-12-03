# RUN: %PYTHON %s
"""Dependency-free regression for the production strict Scalar comparator."""

import ast
import math
import unittest
from pathlib import Path
from types import SimpleNamespace


def load_checker(policy="strict"):
    path = Path(__file__).with_name("aten_coverage_runner.py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_assert_scalar_close"
    )
    namespace = {
        "Any": object,
        "torch": SimpleNamespace(float32="float32"),
        "_dtype_tolerances": lambda dtype: (1e-4, 1e-5),
        "comparison_policy": lambda: policy,
    }
    exec(
        compile(
            ast.Module(body=[function], type_ignores=[]), str(path), "exec"
        ),
        namespace,
    )
    return namespace["_assert_scalar_close"]


class StrictScalarComparisonTests(unittest.TestCase):
    def setUp(self):
        self.check = load_checker()

    def rejects(self, expected, actual):
        with self.assertRaises(AssertionError):
            self.check(expected, actual)

    def test_float_nan_requires_nan_on_both_sides(self):
        self.check(math.nan, math.nan)
        for expected, actual in (
            (math.nan, 1.0),
            (1.0, math.nan),
            (math.nan, math.inf),
        ):
            self.rejects(expected, actual)

    def test_float_infinity_requires_identical_sign(self):
        self.check(math.inf, math.inf)
        self.check(-math.inf, -math.inf)
        for expected, actual in (
            (math.inf, 1.0),
            (1.0, math.inf),
            (math.inf, -math.inf),
            (-math.inf, math.inf),
        ):
            self.rejects(expected, actual)

    def test_float_signed_zero_is_observable(self):
        self.check(0.0, 0.0)
        self.check(-0.0, -0.0)
        self.rejects(0.0, -0.0)
        self.rejects(-0.0, 0.0)

    def test_finite_float_tolerances_are_preserved(self):
        self.check(1.0, 1.00005)
        self.check(0.0, 1e-6)
        self.rejects(1.0, 1.01)

    def test_complex_nan_components_are_position_sensitive(self):
        self.check(complex(math.nan, 1.0), complex(math.nan, 1.0))
        self.check(complex(1.0, math.nan), complex(1.0, math.nan))
        self.check(complex(math.nan, math.nan), complex(math.nan, math.nan))
        for expected, actual in (
            (complex(math.nan, 1.0), complex(1.0, math.nan)),
            (complex(math.nan, 1.0), complex(math.nan, 2.0)),
            (complex(1.0, math.nan), complex(2.0, math.nan)),
            (complex(1.0, 0.0), complex(math.nan, 0.0)),
        ):
            self.rejects(expected, actual)

    def test_complex_infinities_do_not_hide_finite_components(self):
        self.check(complex(math.inf, 1.0), complex(math.inf, 1.0))
        self.check(complex(-math.inf, math.nan), complex(-math.inf, math.nan))
        for expected, actual in (
            (complex(math.inf, 1.0), complex(math.inf, 2.0)),
            (complex(1.0, math.inf), complex(2.0, math.inf)),
            (complex(math.inf, 1.0), complex(-math.inf, 1.0)),
            (complex(math.inf, 1.0), complex(1.0, math.inf)),
            (complex(math.inf, 1.0), complex(1.0, 1.0)),
        ):
            self.rejects(expected, actual)

    def test_complex_signed_zero_components_are_observable(self):
        self.check(complex(-0.0, -0.0), complex(-0.0, -0.0))
        self.rejects(complex(-0.0, 1.0), complex(0.0, 1.0))
        self.rejects(complex(1.0, -0.0), complex(1.0, 0.0))

    def test_finite_complex_keeps_original_norm_tolerance(self):
        # 1.2e-4 passes the existing complex norm threshold ~1.51e-4;
        # componentwise thresholds would incorrectly change that finite policy.
        self.check(complex(1.0, 1.0), complex(1.00012, 1.0))
        self.rejects(complex(1.0, 1.0), complex(1.001, 1.0))

    def test_finite_complex_magnitude_overflow_cannot_false_green(self):
        value = complex(1.7e308, 1.7e308)
        self.check(value, value)
        self.rejects(value, complex(-1.7e308, -1.7e308))

    def test_matched_nan_keeps_finite_part_tolerance(self):
        self.check(complex(math.nan, 1.0), complex(math.nan, 1.00005))
        self.rejects(complex(math.nan, 1.0), complex(math.nan, 1.01))

    def test_complex_type_mismatch_stays_a_failure(self):
        self.rejects(complex(1.0, 0.0), 1.0)
        self.rejects(1.0, complex(1.0, 0.0))

    def test_legacy_finite_and_zero_behavior_is_unchanged(self):
        legacy = load_checker("legacy")
        legacy(1.0, 1.00005)
        legacy(0.0, -0.0)
        legacy(complex(1.0, 1.0), complex(1.00012, 1.0))


if __name__ == "__main__":
    unittest.main()
