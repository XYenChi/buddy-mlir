# RUN: %PYTHON %s
"""Validate original alias inputs and functional-derived real out execution."""

import unittest
from pathlib import Path

import torch
from aten_coverage_runner import (
    _get_inputs_for_op,
    _reset_dynamo_and_compiler,
    load_coverage_map,
    run_aten_coverage_numeric,
)
from aten_reference_fixtures import reference_fixture
from coverage_reporting import apply_comparison_policy

BASES = (
    "_chunk_cat",
    "multilabel_margin_loss",
    "nll_loss2d",
    "special_multigammaln",
)
NAMES = tuple(
    f"{base}.{overload}" for base in BASES for overload in ("default", "out")
)
SUITE = Path(__file__).resolve().parent


def target(name):
    base, overload = name.split(".", 1)
    return getattr(getattr(torch.ops.aten, base), overload)


class AliasReferenceFixturesTest(unittest.TestCase):
    def test_cpu_reference_and_original_out_shapes(self):
        initial = torch.get_default_dtype()
        try:
            for dtype in (torch.float32, torch.float64):
                torch.set_default_dtype(dtype)
                for base in BASES:
                    default, out = (
                        target(base + ".default"),
                        target(base + ".out"),
                    )
                    args, kwargs = reference_fixture(
                        base + ".default", default._schema
                    )
                    expected = default(*args, **kwargs)
                    self.assertTrue(bool(torch.isfinite(expected).all()))
                    self.assertIsNone(
                        reference_fixture(base + ".out", out._schema)
                    )
                    out_args, out_kwargs = _get_inputs_for_op(
                        base + ".out", out._schema, {}
                    )
                    buffer = out_kwargs["out"]
                    self.assertEqual(buffer.shape, expected.shape)
                    self.assertEqual(buffer.dtype, dtype)
                    actual = out(*out_args, **out_kwargs)
                    self.assertIs(actual, buffer)
                    torch.testing.assert_close(actual, expected)
        finally:
            torch.set_default_dtype(initial)

    def test_inputs_are_fresh_and_rng_is_unchanged(self):
        op = target("nll_loss2d.default")
        before = torch.random.get_rng_state().clone()
        a = reference_fixture("nll_loss2d.default", op._schema)
        b = reference_fixture("nll_loss2d.default", op._schema)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertNotEqual(a[0][0].data_ptr(), b[0][0].data_ptr())
        a[0][1].fill_(0)
        self.assertFalse(torch.equal(a[0][1], b[0][1]))

    def test_exact_name_namespace_and_explicit_template_priority(self):
        op = target("nll_loss2d.default")
        self.assertIsNone(reference_fixture("nll_loss2d.out", op._schema))
        schema = torch._C.parse_schema(
            "custom::nll_loss2d(Tensor self) -> Tensor"
        )
        self.assertIsNone(reference_fixture("nll_loss2d.default", schema))
        provided = ([torch.tensor([0.5])], {})
        actual = _get_inputs_for_op(
            "nll_loss2d.default",
            op._schema,
            {"nll_loss2d.default": lambda: provided},
        )
        self.assertIs(actual[0], provided[0])
        self.assertIs(actual[1], provided[1])

    def test_valid_categorical_and_multigamma_domains(self):
        for base in ("nll_loss2d", "multilabel_margin_loss"):
            op = target(base + ".default")
            args, kwargs = reference_fixture(base + ".default", op._schema)
            self.assertEqual(args[1].dtype, torch.int64)
            self.assertEqual(args[0].ndim, 4 if base == "nll_loss2d" else 2)
            self.assertTrue(bool((args[1] < args[0].shape[1]).all()))
        op = target("special_multigammaln.default")
        args, kwargs = reference_fixture(
            "special_multigammaln.default", op._schema
        )
        self.assertEqual(args[1], 2)
        self.assertTrue(bool((args[0] > (args[1] - 1) / 2).all()))

    def test_actual_original_overloads_strict_jit(self):
        apply_comparison_policy("strict")
        coverage = load_coverage_map(SUITE / "aten_coverage_catalog.json")
        for name in NAMES:
            with self.subTest(name=name):
                result = run_aten_coverage_numeric(
                    name, coverage[name], _reset_dynamo_and_compiler(), {}
                )
                self.assertEqual(result.status, "pass", result.reason)
                self.assertEqual(
                    result.evidence_kind, "jit_reference_value_comparison"
                )
                print(f"VALID_REFERENCE_STRICT_PASS {name}", flush=True)
        print("VALID_REFERENCE_JIT_PASS cases=8", flush=True)


if __name__ == "__main__":
    unittest.main()
