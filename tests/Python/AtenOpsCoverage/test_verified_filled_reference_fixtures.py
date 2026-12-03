# RUN: %PYTHON %s
"""Check exact legacy skips, original overload values, and real alias writes."""

import runpy
import unittest
from pathlib import Path

import aten_coverage_runner as runner
import torch
from buddy.compiler.frontend import TorchCompileBackend
from coverage_reporting import apply_comparison_policy
from verified_filled_reference_fixtures import (
    VERIFIED_FILLED_OVERLOADS,
    verified_filled_fixture,
)

SUITE = Path(__file__).resolve().parent
NAMES = tuple(sorted(VERIFIED_FILLED_OVERLOADS))


def target(name):
    base, overload = name.split(".", 1)
    return getattr(getattr(torch.ops.aten, base), overload)


def templates():
    result = {}
    for path in sorted(SUITE.glob("test_aten_coverage_batch_*.py")):
        result.update(
            runpy.run_path(str(path), run_name="__fixture_definition__").get(
                "CUSTOM_TEMPLATES", {}
            )
        )
    return result


def call_operator(op):
    def call(*args, **kwargs):
        return op(*args, **kwargs)

    return call


class FilledReferenceFixtureTest(unittest.TestCase):
    def test_exact_schema_and_skip_reason(self):
        for name, (schema_text, reason) in VERIFIED_FILLED_OVERLOADS.items():
            schema = target(name)._schema
            self.assertEqual(str(schema), schema_text)
            called = []

            def allocate(called=called):
                called.append(True)
                return ([], {})

            self.assertIsNone(
                verified_filled_fixture(
                    name, schema, ValueError(reason), allocate
                )
            )
            self.assertIsNone(
                verified_filled_fixture(
                    name, schema, RuntimeError("unrelated"), allocate
                )
            )
            wrong = torch._C.parse_schema("custom::fixture(Tensor x) -> Tensor")
            self.assertIsNone(
                verified_filled_fixture(
                    name, wrong, RuntimeError(reason), allocate
                )
            )
            self.assertEqual(called, [])
            self.assertIsNotNone(
                verified_filled_fixture(
                    name, schema, RuntimeError(reason), allocate
                )
            )
            self.assertEqual(
                len(called), 0 if name == "heaviside_.default" else 1
            )

    def test_successful_caller_template_priority(self):
        for name in NAMES:
            args, kwargs = [torch.tensor([0.25])], {}
            actual = runner._get_inputs_for_op(
                name,
                target(name)._schema,
                {name: lambda args=args, kwargs=kwargs: (args, kwargs)},
            )
            self.assertIs(actual[0], args)
            self.assertIs(actual[1], kwargs)

    def test_unrelated_template_failure_is_preserved(self):
        for name in NAMES:

            def invalid():
                raise ValueError("unrelated_fixture_error")

            result = runner._get_inputs_for_op(
                name, target(name)._schema, {name: invalid}
            )
            self.assertEqual(result.status, "skip")
            self.assertEqual(result.reason, "template:unrelated_fixture_error")

    def test_actual_original_overloads_strict_jit(self):
        apply_comparison_policy("strict")
        coverage = runner.load_coverage_map(
            SUITE / "aten_coverage_catalog.json"
        )
        for name in NAMES:
            with self.subTest(name=name):
                result = runner.run_aten_coverage_numeric(
                    name,
                    coverage[name],
                    runner._reset_dynamo_and_compiler(),
                    templates(),
                )
                self.assertEqual(result.status, "pass", (name, result.reason))
                self.assertEqual(
                    result.evidence_kind, "jit_reference_value_comparison"
                )
                print(f"\nFILLED_FIXTURE_STRICT_PASS {name}", flush=True)
        print("FILLED_FIXTURE_JIT_PASS cases=8", flush=True)

    def test_real_out_alias_and_repeated_writeback(self):
        kernels = calls = 0
        previous = torch.get_default_dtype()
        try:
            for dtype in (torch.float32, torch.float64):
                torch.set_default_dtype(dtype)
                for name in NAMES:
                    op = target(name)
                    torch._dynamo.reset()
                    compiler = runner._make_compiler()
                    compiled = torch.compile(
                        call_operator(op),
                        backend=TorchCompileBackend(compiler),
                        fullgraph=True,
                    )
                    for scale in (1.0, -0.625):
                        args, kwargs = runner._get_inputs_for_op(
                            name, op._schema, templates()
                        )

                        def cast_float(value, dtype=dtype):
                            if isinstance(value, torch.Tensor):
                                return (
                                    value.to(dtype)
                                    if value.is_floating_point()
                                    else value
                                )
                            if isinstance(value, (list, tuple)):
                                return type(value)(
                                    cast_float(item) for item in value
                                )
                            if isinstance(value, dict):
                                return {
                                    key: cast_float(item)
                                    for key, item in value.items()
                                }
                            return value

                        args, kwargs = cast_float(args), cast_float(kwargs)
                        self.assertEqual(args[0].dtype, dtype)
                        args[0].mul_(scale)
                        expected = op(
                            *runner.clone_inputs(args),
                            **runner.clone_inputs(kwargs),
                        )
                        buffer = (
                            args[0]
                            if name == "heaviside_.default"
                            else kwargs["out"]
                        )
                        if name != "heaviside_.default":
                            if buffer.dtype == torch.bool:
                                buffer.copy_(~expected)
                            else:
                                buffer.fill_(float("nan"))
                        actual = compiled(*args, **kwargs)
                        self.assertEqual(actual.data_ptr(), buffer.data_ptr())
                        torch.testing.assert_close(actual, expected)
                        torch.testing.assert_close(buffer, expected)
                        self.assertEqual(len(compiler._imported_graphs), 1)
                        calls += 1
                    kernels += 1
                    print(
                        f"\nFILLED_FIXTURE_ALIAS_CASE_PASS {name} dtype={dtype}",
                        flush=True,
                    )
        finally:
            torch.set_default_dtype(previous)
        self.assertEqual((kernels, calls), (16, 32))
        print("FILLED_FIXTURE_ALIAS_PASS kernels=16 calls=32", flush=True)


if __name__ == "__main__":
    unittest.main()
