# RUN: %PYTHON %s
"""Dependency-free routing contracts; native arithmetic is tested separately."""

import ast
import unittest
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace


@dataclass
class RouteResult:
    name: str
    status: str
    reason: str = ""
    evidence_kind: str = "unclassified"

    @classmethod
    def passed(cls, name, *, evidence_kind="unclassified"):
        return cls(name, "pass", evidence_kind=evidence_kind)

    @classmethod
    def fail(cls, name, reason):
        return cls(name, "fail", reason)


class Operator:
    def __init__(self, arguments=("int", "float"), returns=("float",)):
        self._schema = SimpleNamespace(
            arguments=[SimpleNamespace(type=value) for value in arguments],
            returns=[SimpleNamespace(type=value) for value in returns],
        )

    def __str__(self):
        return "aten.add.int_float"

    def __call__(self, *values):
        result = sum(values)
        return (
            int(result)
            if str(self._schema.returns[0].type) == "int"
            else float(result)
        )


class Compiled:
    def __init__(self, op):
        self.op = op
        self.lowered_targets = (str(op),)
        self.calls = 0
        self.error = None

    def __call__(self, *values):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.op(*values)


class ScalarRoutingTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).with_name("aten_coverage_runner.py")
        tree = ast.parse(path.read_text())
        node = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "_explicit_scalar_fx_result"
        )
        # The import selects the real module in native CLI tests. Here callbacks
        # isolate routing policy without importing Torch or Buddy native code.
        node.body = [
            value
            for value in node.body
            if not (
                isinstance(value, ast.ImportFrom)
                and value.module == "buddy.compiler.scalar_runtime"
            )
        ]
        self.whitelist = []
        self.samples = ((3, 0.75), (-2, -0.5))
        self.profiles = None
        self.checked_metadata = []
        self.comparison_failure = None
        namespace = {
            "Result": RouteResult,
            "replace": replace,
            "scalar_fx": lambda op, **kwargs: op,
            "scalar_input_profiles": lambda op: (
                self.profiles or ((None, self.samples),)
            ),
            "supported_scalar_overloads": lambda: tuple(self.whitelist),
            "_flatten_outputs": lambda value: (True, "", [value]),
            "_check_numeric_outputs": self.compare,
        }
        exec(
            compile(
                ast.Module(body=[node], type_ignores=[]), str(path), "exec"
            ),
            namespace,
        )
        self.route = namespace["_explicit_scalar_fx_result"]

    def compare(self, name, expected, actual, args, kwargs, *, metadata_only):
        self.checked_metadata.append(metadata_only)
        if self.comparison_failure is not None:
            return RouteResult.fail(name, self.comparison_failure)
        self.assertIs(type(expected[0]), type(actual))
        self.assertEqual(expected, [actual])
        return RouteResult.passed(name)

    def compiler(self, op):
        compiled = Compiled(op)
        calls = []

        def compile_fx(graph):
            calls.append(graph)
            return compiled

        return SimpleNamespace(compile_scalar_fx=compile_fx), compiled, calls

    def test_exact_typed_i64_numeric_route(self):
        op = Operator()
        self.whitelist = [op]
        compiler, compiled, calls = self.compiler(op)
        result = self.route("add.int_float", op, compiler, mode="numeric")
        self.assertEqual(result.status, "pass")
        self.assertEqual(result.reason, "runtime:explicit_scalar_fx")
        self.assertEqual(result.evidence_kind, "jit_reference_value_comparison")
        self.assertEqual(len(calls), 1)
        self.assertEqual(compiled.calls, 2)
        self.assertEqual(self.checked_metadata, [False, False])

    def test_i64_result_remains_exact_above_f64_precision(self):
        op = Operator(("int", "int"), ("int",))
        self.whitelist = [op]
        self.samples = (((1 << 53) + 1, 2), (-(1 << 63), 1))
        compiler, compiled, calls = self.compiler(op)
        result = self.route("add.int", op, compiler, mode="numeric")
        self.assertEqual(result.status, "pass")
        self.assertEqual(result.evidence_kind, "jit_reference_value_comparison")
        self.assertEqual(len(calls), 1)
        self.assertEqual(compiled.calls, 2)
        self.assertEqual(self.checked_metadata, [False, False])

    def test_generic_scalar_requires_both_real_profiles(self):
        op = Operator(("number",), ("number",))
        self.whitelist = [op]
        self.profiles = (
            ((float,), ((0.75,), (-1.25,))),
            ((int,), ((2,), (3,))),
        )
        compiler, compiled, calls = self.compiler(op)
        result = self.route("neg.Scalar", op, compiler, mode="numeric")
        self.assertEqual(result.status, "pass")
        self.assertEqual(
            result.reason,
            "runtime:explicit_scalar_fx;input_profiles=float,int;unsupported=bool,complex",
        )
        self.assertEqual(result.evidence_kind, "jit_reference_value_comparison")
        self.assertEqual(len(calls), 2)
        self.assertEqual(compiled.calls, 4)
        self.assertEqual(self.checked_metadata, [False] * 4)

    def test_generic_second_profile_failure_cannot_be_hidden(self):
        op = Operator(("number",), ("number",))
        self.whitelist = [op]
        self.profiles = (
            ((float,), ((0.75,), (-1.25,))),
            ((int,), ((2,), (3,))),
        )
        compiled_profiles = []

        def compile_fx(graph):
            compiled = Compiled(op)
            if compiled_profiles:
                compiled.error = RuntimeError("second-profile native failure")
            compiled_profiles.append(compiled)
            return compiled

        compiler = SimpleNamespace(compile_scalar_fx=compile_fx)
        result = self.route("neg.Scalar", op, compiler, mode="numeric")
        self.assertEqual(result.status, "fail")
        self.assertIn("second-profile native failure", result.reason)
        self.assertEqual(len(compiled_profiles), 2)
        self.assertEqual(
            [compiled.calls for compiled in compiled_profiles], [2, 1]
        )
        self.assertEqual(result.evidence_kind, "unclassified")

    def test_generic_graph_has_two_profiles_and_no_numeric_credit(self):
        op = Operator(("number",), ("number",))
        self.whitelist = [op]
        self.profiles = (
            ((float,), ((0.75,), (-1.25,))),
            ((int,), ((2,), (3,))),
        )
        compiler, compiled, calls = self.compiler(op)
        result = self.route("neg.Scalar", op, compiler, mode="graph")
        self.assertEqual(result.status, "pass")
        self.assertEqual(result.evidence_kind, "graph_import_and_lowering_only")
        self.assertEqual(len(calls), 2)
        self.assertEqual(compiled.calls, 0)
        self.assertEqual(self.checked_metadata, [])

    def test_generic_binary_requires_all_four_real_domains(self):
        op = Operator(("number", "number"), ("number",))
        self.whitelist = [op]
        self.profiles = (
            ((float, float), ((2.0, 3.0), (-3.0, 2.0))),
            ((float, int), ((2.0, 3), (-3.0, 2))),
            ((int, float), ((2, 3.0), (-3, 2.0))),
            ((int, int), ((2, 3), (-3, 2))),
        )
        compiler, compiled, calls = self.compiler(op)
        result = self.route("add.default", op, compiler, mode="numeric")
        self.assertEqual(result.status, "pass")
        self.assertEqual(
            result.reason,
            "runtime:explicit_scalar_fx;input_profiles=float_float,float_int,int_float,int_int;unsupported=bool,complex",
        )
        self.assertEqual(len(calls), 4)
        self.assertEqual(compiled.calls, 8)
        self.assertEqual(self.checked_metadata, [False] * 8)

    def test_registered_typed_complex_input_is_numeric_evidence(self):
        class ComplexAngleOperator(Operator):
            def __str__(self):
                return "aten.angle.complex"

            def __call__(self, value):
                return value.real

        op = ComplexAngleOperator(("complex",), ("float",))
        self.whitelist = [op]
        self.samples = ((complex(0.75, 0.25),), (complex(-1.25, -0.5),))
        compiler, compiled, calls = self.compiler(op)
        result = self.route("angle.complex", op, compiler, mode="numeric")
        self.assertEqual(result.status, "pass")
        self.assertEqual(result.reason, "runtime:explicit_scalar_fx")
        self.assertEqual(result.evidence_kind, "jit_reference_value_comparison")
        self.assertEqual(len(calls), 1)
        self.assertEqual(compiled.calls, 2)
        self.assertEqual(self.checked_metadata, [False, False])

    def test_unregistered_complex_input_is_not_routed(self):
        op = Operator(("complex",), ("float",))
        compiler, compiled, calls = self.compiler(op)
        self.assertIsNone(
            self.route("unverified.complex", op, compiler, mode="numeric")
        )
        self.assertEqual(calls, [])
        self.assertEqual(compiled.calls, 0)

    def test_generic_complex_profiles_are_disclosed(self):
        class ComplexOperator(Operator):
            def __call__(self, *values):
                return sum(values)

        op = ComplexOperator(("number", "number"), ("number",))
        self.whitelist = [op]
        self.profiles = (
            (
                (complex, complex),
                (
                    (complex(0.75, 0.25), complex(1.0, -0.5)),
                    (complex(-1.25, -0.5), complex(0.25, 1.0)),
                ),
            ),
            (
                (float, complex),
                ((0.75, complex(0.25, 0.5)), (-1.25, complex(0.5, -1.0))),
            ),
        )
        compiler, compiled, calls = self.compiler(op)
        result = self.route("add.default", op, compiler, mode="numeric")
        self.assertEqual(result.status, "pass")
        self.assertEqual(
            result.reason,
            "runtime:explicit_scalar_fx;input_profiles=complex_complex,float_complex;unsupported=bool",
        )
        self.assertEqual(len(calls), 2)
        self.assertEqual(compiled.calls, 4)
        self.assertEqual(self.checked_metadata, [False] * 4)

    def test_registered_complex_output_retains_type(self):
        class ComplexOutput(Operator):
            def __call__(self, value):
                return value

        op = ComplexOutput(("complex",), ("complex",))
        self.whitelist = [op]
        self.samples = ((complex(0.75, 0.25),), (complex(-1.25, -0.5),))
        compiler, compiled, calls = self.compiler(op)
        result = self.route("neg.complex", op, compiler, mode="numeric")
        self.assertEqual(result.status, "pass")
        self.assertEqual(result.evidence_kind, "jit_reference_value_comparison")
        self.assertEqual(compiled.calls, 2)
        self.assertEqual(self.checked_metadata, [False, False])

    def test_unregistered_complex_output_is_not_routed(self):
        op = Operator(("complex",), ("complex",))
        compiler, compiled, calls = self.compiler(op)
        self.assertIsNone(
            self.route("unverified.complex", op, compiler, mode="numeric")
        )
        self.assertEqual(calls, [])

    def test_graph_is_not_numeric_evidence(self):
        op = Operator()
        self.whitelist = [op]
        compiler, compiled, calls = self.compiler(op)
        result = self.route("add.int_float", op, compiler, mode="graph")
        self.assertEqual(result.status, "pass")
        self.assertEqual(result.evidence_kind, "graph_import_and_lowering_only")
        self.assertEqual(len(calls), 1)
        self.assertEqual(compiled.calls, 0)
        self.assertEqual(self.checked_metadata, [])

    def test_unsupported_and_metadata_schemas_are_not_routed(self):
        cases = [
            (("Tensor",), ("int",)),
            (("Tensor",), ("float",)),
            (("SymInt",), ("float",)),
            (("List[int]",), ("float",)),
            (("int",), ("float", "float")),
        ]
        for arguments, returns in cases:
            with self.subTest(arguments=arguments, returns=returns):
                op = Operator(arguments, returns)
                self.whitelist = [op]
                compiler, compiled, calls = self.compiler(op)
                self.assertIsNone(
                    self.route("unsupported", op, compiler, mode="numeric")
                )
                self.assertEqual(calls, [])
                self.assertEqual(compiled.calls, 0)
        self.assertEqual(self.checked_metadata, [])

    def test_registered_typed_bool_result_is_numeric_evidence(self):
        class BoolEquality(Operator):
            def __str__(self):
                return "aten.eq.bool"

            def __call__(self, left, right):
                return left == right

        op = BoolEquality(("bool", "bool"), ("bool",))
        self.whitelist = [op]
        self.samples = ((True, True), (True, False))
        compiler, compiled, calls = self.compiler(op)
        result = self.route("eq.bool", op, compiler, mode="numeric")
        self.assertEqual(result.status, "pass")
        self.assertEqual(result.evidence_kind, "jit_reference_value_comparison")
        self.assertEqual(calls, [op])
        self.assertEqual(compiled.calls, 2)
        self.assertEqual(self.checked_metadata, [False, False])

    def test_unregistered_bool_schema_is_not_routed(self):
        op = Operator(("bool",), ("float",))
        compiler, compiled, calls = self.compiler(op)
        self.assertIsNone(
            self.route("unverified.bool", op, compiler, mode="numeric")
        )
        self.assertEqual(calls, [])
        self.assertEqual(compiled.calls, 0)
        self.assertEqual(self.checked_metadata, [])

    def test_unregistered_typed_target_is_not_routed(self):
        op = Operator()
        compiler, compiled, calls = self.compiler(op)
        self.assertIsNone(
            self.route("not_registered", op, compiler, mode="numeric")
        )
        self.assertEqual(calls, [])
        self.assertEqual(compiled.calls, 0)

    def test_type_and_range_errors_remain_failures(self):
        for error in (
            TypeError("int input required"),
            OverflowError("outside i64 range"),
        ):
            with self.subTest(error=type(error).__name__):
                op = Operator()
                self.whitelist = [op]
                compiler, compiled, _ = self.compiler(op)
                compiled.error = error
                result = self.route(
                    "add.int_float", op, compiler, mode="numeric"
                )
                self.assertEqual(result.status, "fail")
                self.assertTrue(
                    result.reason.startswith(
                        f"scalar_runtime:{type(error).__name__}:"
                    )
                )
                self.assertEqual(result.evidence_kind, "unclassified")

    def test_wrong_original_target_is_a_failure(self):
        op = Operator()
        self.whitelist = [op]
        compiler, compiled, _ = self.compiler(op)
        compiled.lowered_targets = ("aten.add.Tensor",)
        result = self.route("add.int_float", op, compiler, mode="numeric")
        self.assertEqual(result.status, "fail")
        self.assertEqual(
            result.reason, "scalar_runtime:unexpected_lowered_targets"
        )
        self.assertEqual(compiled.calls, 0)

    def test_constant_reference_cannot_pass(self):
        op = Operator()
        self.whitelist = [op]
        self.samples = ((2, 0.0), (2, 0.0))
        compiler, compiled, _ = self.compiler(op)
        result = self.route("add.int_float", op, compiler, mode="numeric")
        self.assertEqual(result.status, "fail")
        self.assertEqual(
            result.reason, "scalar_runtime:constant_reference_samples"
        )
        self.assertEqual(compiled.calls, 0)

    def test_strict_comparison_failure_is_preserved(self):
        op = Operator()
        self.whitelist = [op]
        self.comparison_failure = "output:arity_mismatch_or_empty"
        compiler, _, _ = self.compiler(op)
        result = self.route("add.int_float", op, compiler, mode="numeric")
        self.assertEqual(result.status, "fail")
        self.assertEqual(result.reason, self.comparison_failure)
        self.assertEqual(result.evidence_kind, "unclassified")


if __name__ == "__main__":
    unittest.main()
