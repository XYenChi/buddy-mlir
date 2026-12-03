# RUN: %PYTHON %s
"""Check exact special-out fallback ownership and real curated strict JIT."""

import runpy
import unittest
from pathlib import Path

import torch
from aten_coverage_runner import (
    _get_inputs_for_op,
    _reset_dynamo_and_compiler,
    load_coverage_map,
    run_aten_coverage_numeric,
)
from aten_special_reference_fixtures import (
    VERIFIED_SPECIAL_OUT_OVERLOADS,
    _legacy_reason,
    verified_special_out_fixture,
)
from coverage_reporting import apply_comparison_policy

SUITE = Path(__file__).resolve().parent


def target(name):
    base, overload = name.split(".", 1)
    return getattr(getattr(torch.ops.aten, base), overload)


def old_error(name):
    return RuntimeError(_legacy_reason(name.removesuffix(".out")))


class SpecialReferenceFixturesTest(unittest.TestCase):
    def test_exact_eager_out_contracts(self):
        self.assertEqual(len(VERIFIED_SPECIAL_OUT_OVERLOADS), 19)
        original_dtype = torch.get_default_dtype()
        try:
            for dtype in (torch.float32, torch.float64):
                torch.set_default_dtype(dtype)
                for name in sorted(VERIFIED_SPECIAL_OUT_OVERLOADS):
                    with self.subTest(name=name, dtype=dtype):
                        op = target(name)
                        args, kwargs = verified_special_out_fixture(
                            name, op._schema, old_error(name)
                        )
                        expected = getattr(
                            torch.ops.aten, name.removesuffix(".out")
                        ).default(*args)
                        out = kwargs["out"]
                        self.assertEqual(out.shape, expected.shape)
                        self.assertEqual(out.dtype, expected.dtype)
                        self.assertEqual(out.device.type, "cpu")
                        self.assertTrue(bool(torch.isfinite(expected).all()))
                        result = op(*args, **kwargs)
                        self.assertIs(result, out)
                        torch.testing.assert_close(result, expected)
        finally:
            torch.set_default_dtype(original_dtype)

    def test_fresh_inputs_and_no_rng_consumption(self):
        name = "special_legendre_polynomial_p.out"
        op = target(name)
        rng = torch.random.get_rng_state().clone()
        left = verified_special_out_fixture(name, op._schema, old_error(name))
        right = verified_special_out_fixture(name, op._schema, old_error(name))
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        for first, second in zip(left[0], right[0]):
            self.assertNotEqual(first.data_ptr(), second.data_ptr())
        self.assertNotEqual(
            left[1]["out"].data_ptr(), right[1]["out"].data_ptr()
        )
        left[0][0].fill_(99)
        self.assertFalse(torch.equal(left[0][0], right[0][0]))

    def test_exact_schema_and_legacy_error_only(self):
        name = "special_zeta.out"
        op = target(name)
        for error in (
            ValueError("missing_op_implementation"),
            RuntimeError("missing_op_implementation:other"),
            RuntimeError("real_template_failure"),
        ):
            self.assertIsNone(
                verified_special_out_fixture(name, op._schema, error)
            )
        changed = torch._C.parse_schema(
            "aten::special_zeta.out(Tensor self, Tensor other, *, "
            "Tensor(a!) out, bool changed=False) -> Tensor(a!)"
        )
        self.assertIsNone(
            verified_special_out_fixture(name, changed, old_error(name))
        )
        other_namespace = torch._C.parse_schema(
            "custom::special_zeta.out(Tensor self, Tensor other, *, "
            "Tensor(a!) out) -> Tensor(a!)"
        )
        self.assertIsNone(
            verified_special_out_fixture(name, other_namespace, old_error(name))
        )

    def test_unverified_names_remain_untouched(self):
        schema = target("special_zeta.out")._schema
        excluded = [
            "special_chebyshev_polynomial_t.n_scalar_out",
            "special_xlog1py.other_scalar_out",
            "special_zeta.default",
            *[
                f"special_shifted_chebyshev_polynomial_{letter}.out"
                for letter in "tuvw"
            ],
        ]
        for name in excluded:
            self.assertIsNone(
                verified_special_out_fixture(
                    name, schema, RuntimeError("missing_op_implementation")
                )
            )

    def test_explicit_template_and_unrelated_failure_are_preserved(self):
        name = "special_zeta.out"
        schema = target(name)._schema
        provided = ([torch.tensor([2.0]), torch.tensor([1.0])], {})
        selected = _get_inputs_for_op(name, schema, {name: lambda: provided})
        self.assertIs(selected[0], provided[0])
        self.assertIs(selected[1], provided[1])

        def unrelated():
            raise ValueError("missing_op_implementation")

        rejected = _get_inputs_for_op(name, schema, {name: unrelated})
        self.assertEqual(rejected.status, "skip")
        self.assertEqual(rejected.reason, "template:missing_op_implementation")

    def test_real_original_curated_strict_jit(self):
        templates = {}
        for number in (7, 8):
            templates.update(
                runpy.run_path(
                    str(SUITE / f"test_aten_coverage_batch_{number:03d}.py"),
                    run_name="__batch__",
                )["CUSTOM_TEMPLATES"]
            )
        coverage = load_coverage_map(SUITE / "aten_coverage_catalog.json")
        apply_comparison_policy("strict")
        for name in sorted(VERIFIED_SPECIAL_OUT_OVERLOADS):
            with self.subTest(name=name):
                self.assertIn(name, templates)
                with self.assertRaises(RuntimeError) as caught:
                    templates[name]()
                self.assertEqual(str(caught.exception), str(old_error(name)))
                result = run_aten_coverage_numeric(
                    name,
                    coverage[name],
                    _reset_dynamo_and_compiler(),
                    templates,
                )
                self.assertEqual(result.status, "pass", result.reason)
                self.assertEqual(
                    result.evidence_kind, "jit_reference_value_comparison"
                )
                print(f"SPECIAL_REFERENCE_STRICT_PASS {name}", flush=True)
        print("SPECIAL_REFERENCE_JIT_PASS cases=19", flush=True)


if __name__ == "__main__":
    unittest.main()
