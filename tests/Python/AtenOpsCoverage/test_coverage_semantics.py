# RUN: %PYTHON %s
"""Regressions for false coverage credit; no torch, Buddy or native build needed.

Extract the actual runner definitions by AST so these orchestration/contract
regressions can also run before native dependencies are built. Tensor arithmetic
remains covered by the separate JIT tests; these fakes test the output contract.
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import json
import os
import subprocess
import sys
import tempfile
import traceback
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import run_unique_numeric_isolated as unique_cli
from coverage_reporting import (
    RESULT_SCHEMA_VERSION,
    apply_comparison_policy,
    comparison_policy,
    evaluate_records,
    prepare_result_file,
    result_manifest_path,
    validate_catalog_entries,
)


class Tensor:
    def __init__(self, values, shape=(1,), dtype="f32"):
        self.values, self.shape, self.dtype = values, shape, dtype

    def detach(self):
        return self

    def cpu(self):
        return self


def assert_metadata(expected, actual):
    if expected.shape != actual.shape or expected.dtype != actual.dtype:
        raise AssertionError("Tensor shape or dtype mismatch")


def assert_value(expected, actual):
    if isinstance(expected, Tensor):
        expected, actual = expected.values, actual.values
    if expected != actual:
        raise AssertionError("Value mismatch")


def extract_runner():
    names = {
        "Result",
        "_BackendImportFailure",
        "_is_backend_failure",
        "_backend_import_boundary",
        "check_graph_failures",
        "_import_graphs",
        "_import_graphs_impl",
        "run_aten_op",
        "_compare_output_items",
        "_compare_written_arguments",
        "_is_out_tensor_arg",
        "_run_public_numeric_check",
        "_flatten_outputs",
        "_written_arguments",
        "_run_metadata_scalar_semantic_check",
        "_scalar_value_equal",
    }
    tree = ast.parse(
        Path(__file__)
        .with_name("aten_coverage_runner.py")
        .read_text(encoding="utf-8")
    )
    nodes = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
        and node.name in names
    ]
    module = types.ModuleType("coverage_contract_probe")
    module.__dict__.update(
        {
            "__name__": __name__,
            "dataclass": dataclasses.dataclass,
            "RESULT_SCHEMA_VERSION": RESULT_SCHEMA_VERSION,
            "comparison_policy": comparison_policy,
            "_explicit_scalar_fx_result": lambda *args, **kwargs: None,
            "traceback": traceback,
            "contextmanager": contextlib.contextmanager,
            "RestartAnalysis": type("RestartAnalysis", (RuntimeError,), {}),
            # Match imported type identities without loading native packages.
            "BackendCompilerFailed": type(
                "BackendCompilerFailed", (RuntimeError,), {}
            ),
            "MLIRError": type("MLIRError", (RuntimeError,), {}),
            "torch": types.SimpleNamespace(
                Tensor=Tensor,
                manual_seed=lambda _: None,
                nn=types.SimpleNamespace(Module=object),
            ),
            "_assert_tensor_metadata_equal": assert_metadata,
            "_assert_tensor_close": assert_value,
            "_assert_scalar_close": assert_value,
            "_align_tensor_outputs_by_meta": lambda expected, actual: None,
            "clone_inputs": lambda values: values,
            "_maybe_capture_dynamic_output_shape_ops": lambda name: (
                contextlib.nullcontext()
            ),
        }
    )
    body = [
        ast.ImportFrom(
            module="__future__", names=[ast.alias(name="annotations")], level=0
        ),
        *nodes,
    ]
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])),
            __file__,
            "exec",
        ),
        module.__dict__,
    )
    return module


class CoverageContractTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        apply_comparison_policy("strict")
        self.runner = extract_runner()

    def compare(self, expected, actual, metadata_only=False):
        return self.runner._compare_output_items(
            "probe.default", expected, actual, metadata_only=metadata_only
        )

    def test_writeback_arguments_follow_schema_and_keyword_only_binding(self):
        write = types.SimpleNamespace(is_write=True)
        read = types.SimpleNamespace(is_write=False)
        schema = types.SimpleNamespace(
            name="aten::probe",
            arguments=[
                types.SimpleNamespace(
                    name="self", kwarg_only=False, alias_info=write
                ),
                types.SimpleNamespace(
                    name="other", kwarg_only=False, alias_info=read
                ),
                types.SimpleNamespace(
                    name="out", kwarg_only=True, alias_info=write
                ),
            ],
        )
        self_value, other, out = Tensor([0]), Tensor([1]), Tensor([2])
        self.assertEqual(
            self.runner._written_arguments(
                schema, (self_value, other), {"out": out}
            ),
            {"self": self_value, "out": out},
        )

    def test_schema_distinguishes_a_reference_output_from_an_out_buffer(self):
        self.assertFalse(
            self.runner._is_out_tensor_arg(
                types.SimpleNamespace(name="output", is_out=False), "tensor"
            )
        )
        self.assertTrue(
            self.runner._is_out_tensor_arg(
                types.SimpleNamespace(name="indices", is_out=True), "tensor"
            )
        )

    def test_native_batch_norm_tracks_unannotated_running_stats(self):
        names = ("input", "running_mean", "running_var")
        schema = types.SimpleNamespace(
            name="aten::native_batch_norm",
            arguments=[
                types.SimpleNamespace(
                    name=name, kwarg_only=False, alias_info=None
                )
                for name in names
            ],
        )
        values = (Tensor([0]), Tensor([1]), Tensor([2]))
        self.assertEqual(
            self.runner._written_arguments(schema, values, {}),
            {"running_mean": values[1], "running_var": values[2]},
        )

    def test_kernel_results_do_not_mask_missing_or_wrong_input_writeback(self):
        expected = {"out": [Tensor([3]), Tensor([5])]}
        for actual in (
            {"out": [Tensor([3]), Tensor([0])]},
            {"out": [Tensor([3])]},
        ):
            with self.subTest(actual=actual):
                result = self.runner._compare_written_arguments(
                    "probe.out", expected, actual, metadata_only=False
                )
                self.assertEqual(result.status, "fail")
                self.assertTrue(
                    result.reason.startswith("mutation:out:output:")
                )
        result = self.runner._compare_written_arguments(
            "probe.out",
            expected,
            {"out": [Tensor([3]), Tensor([5])]},
            metadata_only=False,
        )
        self.assertIsNone(result)

    def test_void_operator_requires_tensor_writeback_evidence(self):
        result = self.runner._compare_written_arguments(
            "probe.void",
            {"out": []},
            {"out": []},
            metadata_only=False,
            require_tensor=True,
        )
        self.assertEqual(result.status, "skip")
        self.assertEqual(result.reason, "mutation:no_written_tensor")

    def test_invalid_eager_fixture_does_not_count_as_jit_failure(self):
        def invalid_reference(*args, **kwargs):
            raise RuntimeError("invalid reference dimensions")

        result = self.runner._run_public_numeric_check(
            "probe.out",
            None,
            None,
            (),
            {},
            invalid_reference,
            (),
            {},
            None,
            metadata_only=False,
        )
        self.assertEqual(result.status, "skip")
        self.assertEqual(
            result.reason,
            "reference_eager:RuntimeError:invalid reference dimensions",
        )

    def test_extra_missing_and_empty_outputs_fail(self):
        for expected, actual in (
            ([], []),
            ([], [("int", 1)]),
            ([("int", 1)], []),
            ([("int", 1)], [("int", 1), ("int", 999)]),
        ):
            with self.subTest(expected=expected, actual=actual):
                self.assertEqual(self.compare(expected, actual).status, "fail")

    def test_order_shape_dtype_and_values_are_observable(self):
        expected = [("tensor", Tensor([1])), ("tensor", Tensor([2]))]
        bad = [
            list(reversed(expected)),
            [("tensor", Tensor([1], shape=())), expected[1]],
            [("tensor", Tensor([1], dtype="f64")), expected[1]],
            [("tensor", Tensor([9])), expected[1]],
        ]
        self.assertIsNone(self.compare(expected, expected))
        for actual in bad:
            with self.subTest(actual=actual):
                self.assertEqual(self.compare(expected, actual).status, "fail")

    def test_legacy_output_truncation_requires_explicit_opt_in(self):
        apply_comparison_policy("legacy")
        self.assertIsNone(
            self.compare([("int", 1)], [("int", 1), ("int", 999)])
        )
        result = self.runner.Result.passed(
            "probe.default", evidence_kind="jit_reference_value_comparison"
        )
        self.assertEqual(result.comparison, "legacy")
        summary, code = evaluate_records(
            [dataclasses.asdict(result)], [result.name], 100
        )
        self.assertEqual(summary["strict_jit_value_pass"], 0)
        self.assertEqual(code, 1)

    def test_metadata_values_can_differ_but_remain_weak_evidence(self):
        self.assertIsNone(
            self.compare(
                [("tensor", Tensor([1]))], [("tensor", Tensor([9]))], True
            )
        )
        result = self.runner.Result.passed(
            "probe.default",
            evidence_kind="jit_metadata_and_limited_semantics_only",
        )
        self.assertEqual(
            evaluate_records([dataclasses.asdict(result)], [result.name], 100)[
                1
            ],
            1,
        )

    def test_backend_types_and_subclasses_match_through_wrappers(self):
        for error_type in (
            self.runner.BackendCompilerFailed,
            self.runner.MLIRError,
            self.runner._BackendImportFailure,
        ):

            class BackendSubclass(error_type):
                pass

            for attr in (
                "__cause__",
                "__context__",
                "inner_exception",
                "orig_exc",
            ):
                with self.subTest(error_type=error_type, attr=attr):
                    original = BackendSubclass("actual backend subclass")
                    self.assertTrue(self.runner._is_backend_failure(original))
                    wrapper = RuntimeError("wrapper")
                    setattr(wrapper, attr, original)
                    self.assertTrue(self.runner._is_backend_failure(wrapper))

    def test_backend_failure_chain_cycles_terminate(self):
        first = RuntimeError("first")
        second = RuntimeError("second")
        first.__cause__ = second
        second.orig_exc = first
        self.assertFalse(self.runner._is_backend_failure(first))
        second.inner_exception = self.runner.MLIRError("actual MLIR failure")
        self.assertTrue(self.runner._is_backend_failure(first))

    def test_unrelated_same_named_errors_use_capture_classifier(self):
        self.runner._resolve_aten_op = lambda entry: types.SimpleNamespace(
            _schema=object()
        )
        self.runner._get_inputs_for_op = lambda *args: ([], {})
        self.runner.get_skip_reason = lambda _: ""
        self.runner._reset_graph_break_reasons = lambda: ["graphbreak"]
        self.runner._graph_break_count = lambda _: 1
        self.runner._classify_import_exception = lambda *args: "template"
        for name in (
            "BackendCompilerFailed",
            "MLIRError",
            "_BackendImportFailure",
        ):
            with self.subTest(name=name):
                unrelated = type(name, (RuntimeError,), {})("capture failure")
                wrapper = RuntimeError("wrapper")
                wrapper.__cause__ = unrelated
                self.assertFalse(self.runner._is_backend_failure(unrelated))
                self.assertFalse(self.runner._is_backend_failure(wrapper))

                def fail_import(*args, error=wrapper, **kwargs):
                    raise error

                self.runner._import_graphs = fail_import
                result = self.runner.run_aten_op(
                    "probe.default", {"op": "probe"}, object(), {}
                )
                self.assertEqual(result.status, "skip")
                self.assertEqual(result.reason, "dynamo_uncapturable:template")

    def test_unrelated_same_named_errors_allow_export_fallback(self):
        for name in (
            "BackendCompilerFailed",
            "MLIRError",
            "_BackendImportFailure",
        ):
            with self.subTest(name=name):
                unrelated = type(name, (RuntimeError,), {})("export capture")
                wrapper = RuntimeError("wrapper")
                wrapper.__cause__ = unrelated
                graph = object()

                class Compiler:
                    def __init__(self, error, graph):
                        self.error = error
                        self.graph = graph
                        self.fallback_called = False

                    def importer_by_export(self, *args):
                        raise self.error

                    def importer(self, *args, **kwargs):
                        self.fallback_called = True
                        return [self.graph]

                compiler = Compiler(wrapper, graph)
                graphs, _, reason = self.runner._import_graphs(
                    lambda: None, [], {}, None, compiler, prefer_export=True
                )
                self.assertTrue(compiler.fallback_called)
                self.assertEqual(graphs, [graph])
                self.assertEqual(reason, "")

    def test_graph_backend_error_is_fail_even_with_graphbreak_or_template(self):
        backend = self.runner.BackendCompilerFailed
        original = backend("missing compiler mapping")
        wrapper = RuntimeError("wrapped")
        wrapper.__cause__ = original
        self.runner._resolve_aten_op = lambda entry: types.SimpleNamespace(
            _schema=object()
        )
        self.runner._get_inputs_for_op = lambda *args: ([], {})
        self.runner.get_skip_reason = lambda _: ""
        self.runner._reset_graph_break_reasons = lambda: ["graphbreak"]
        self.runner._graph_break_count = lambda _: 1
        self.runner._classify_import_exception = lambda *args: "template"

        def fail_import(*args, **kwargs):
            raise wrapper

        self.runner._import_graphs = fail_import
        result = self.runner.run_aten_op(
            "probe.default", {"op": "probe"}, object(), {}
        )
        self.assertEqual(result.status, "fail")
        self.assertTrue(result.reason.startswith("import_backend:"))

    def test_export_backend_failure_does_not_fall_back(self):
        backend = self.runner.BackendCompilerFailed

        class Compiler:
            fallback_called = False

            def importer_by_export(self, *args):
                raise backend("backend failed after export")

            def importer(self, *args, **kwargs):
                self.fallback_called = True
                return []

        compiler = Compiler()
        with self.assertRaises(backend):
            self.runner._import_graphs(
                lambda: None, [], {}, None, compiler, prefer_export=True
            )
        self.assertFalse(compiler.fallback_called)

    def test_direct_compile_callback_error_is_not_a_capture_skip(self):
        class Compiler:
            fallback_called = False

            def _compile_fx(self, *args):
                raise KeyError("missing direct-export mapping")

            def importer_by_export(self, *args):
                return self._compile_fx()

            def importer(self, *args, **kwargs):
                self.fallback_called = True
                return []

        compiler = Compiler()
        with self.assertRaises(self.runner._BackendImportFailure):
            self.runner._import_graphs(
                lambda: None, [], {}, None, compiler, prefer_export=True
            )
        self.assertFalse(compiler.fallback_called)
        self.assertNotIn("_compile_fx", compiler.__dict__)

    def test_backend_boundary_preserves_dynamo_restart(self):
        restart_cls = self.runner.RestartAnalysis
        restart = restart_cls("retrace")

        class Compiler:
            def _compile_fx(self):
                raise restart

        compiler = Compiler()
        with (
            self.runner._backend_import_boundary(compiler),
            self.assertRaises(restart_cls) as outcome,
        ):
            compiler._compile_fx()
        self.assertIs(outcome.exception, restart)
        self.assertNotIn("_compile_fx", compiler.__dict__)

    def test_known_graph_failure_keeps_its_status_and_rejects_new_reasons(self):
        known = {
            "probe.default": "_BackendImportFailure: KeyError:'probe.default'"
        }
        reason = (
            "import_backend:BackendCompilerFailed:context\n"
            + known["probe.default"]
        )
        failure = self.runner.Result.fail("probe.default", reason)
        with patch("builtins.print"):
            self.runner.check_graph_failures([failure], known)
        self.assertEqual(failure.status, "fail")
        for unexpected in (
            self.runner.Result.fail("another.default", reason),
            self.runner.Result.fail(
                "probe.default", reason.replace("KeyError", "RuntimeError")
            ),
        ):
            with self.assertRaisesRegex(
                AssertionError, "Unexpected graph failures"
            ):
                self.runner.check_graph_failures([unexpected], known)

    def test_actual_scalar_semantics_path_is_labeled_eager_only(self):
        self.runner.METADATA_SCALAR_SEMANTIC_OPS = {"numel.default"}
        self.runner._metadata_scalar_expected_value = lambda *args: 3
        result = self.runner._run_metadata_scalar_semantic_check(
            "numel.default", lambda: 3, [], {}
        )
        self.assertEqual(result.status, "pass")
        self.assertEqual(result.evidence_kind, "pytorch_metadata_scalar_only")

    def test_old_eager_and_metadata_passes_cannot_pass_numeric_gate(self):
        records = [
            {"name": "old", "status": "pass", "reason": ""},
            {
                "name": "scalar",
                "status": "pass",
                "schema_version": 2,
                "comparison": "strict",
                "evidence_kind": "pytorch_metadata_scalar_only",
            },
            {
                "name": "metadata",
                "status": "pass",
                "schema_version": 2,
                "comparison": "strict",
                "evidence_kind": "jit_metadata_and_limited_semantics_only",
            },
        ]
        summary, code = evaluate_records(
            records, [r["name"] for r in records], 100
        )
        self.assertEqual(summary["strict_jit_value_pass"], 0)
        self.assertEqual(code, 1)

    def test_overload_gate_keeps_skip_and_fail_in_denominator(self):
        one = {
            "name": "op.Tensor",
            "status": "pass",
            "schema_version": 2,
            "comparison": "strict",
            "evidence_kind": "jit_reference_value_comparison",
        }
        records = [one, {"name": "op.out", "status": "skip"}]
        summary, code = evaluate_records(records, ["op.Tensor", "op.out"], 100)
        self.assertEqual(summary["strict_jit_value_percent"], 50)
        self.assertEqual(code, 1)
        records[1]["status"] = "fail"
        self.assertEqual(
            evaluate_records(records, ["op.Tensor", "op.out"])[1], 1
        )

    def test_duplicate_missing_and_extra_records_reject_gate(self):
        record = {
            "name": "a",
            "status": "pass",
            "schema_version": 2,
            "comparison": "strict",
            "evidence_kind": "jit_reference_value_comparison",
        }
        for rows, expected in (
            ([record, record], ["a"]),
            ([record], ["a", "b"]),
            ([record], ["b"]),
        ):
            summary, code = evaluate_records(rows, expected, 100)
            self.assertIsNone(summary["strict_jit_value_percent"])
            self.assertEqual(code, 1)

    def test_catalog_duplicates_are_not_silently_deduplicated(self):
        row = {"op": "probe", "overload": "default"}
        with self.assertRaisesRegex(ValueError, "Duplicate catalog"):
            validate_catalog_entries([row, row])

    def test_resume_rejects_unbound_and_changed_result_manifests(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "results.jsonl"
            output.write_text("old results\n")
            with self.assertRaisesRegex(RuntimeError, "no v2 manifest"):
                prepare_result_file(output, {"comparison": "strict"})
            prepare_result_file(output, {"comparison": "strict"}, fresh=True)
            output.write_text("new results\n")
            prepare_result_file(output, {"comparison": "strict"})
            with self.assertRaisesRegex(RuntimeError, "manifest mismatch"):
                prepare_result_file(output, {"comparison": "legacy"})
            self.assertEqual(output.read_text(), "new results\n")


class NativeResumeTests(unittest.TestCase):
    def test_changes_during_execution_leave_unbound_results(self):
        before = {"native_build": {"libraries": {"lib.so": "before"}}}
        after = {"native_build": {"libraries": {"lib.so": "after"}}}
        result = {"name": "add.Tensor", "status": "pass"}
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "results.jsonl"
            args = types.SimpleNamespace(out=output, fresh=False, jobs=1)
            with (
                patch.object(
                    unique_cli, "make_manifest", side_effect=(before, after)
                ),
                patch.object(
                    unique_cli, "_run_worker_safe", return_value=result
                ),
                self.assertRaisesRegex(RuntimeError, "Coverage inputs changed"),
            ):
                unique_cli._run_selected(args, ["add.Tensor"])
            self.assertEqual(json.loads(output.read_text()), result)
            self.assertFalse(result_manifest_path(output).exists())
            with self.assertRaisesRegex(RuntimeError, "no v2 manifest"):
                prepare_result_file(output, before)

    def test_interruption_preserves_a_prefix_for_the_same_build(self):
        manifest = {"native_build": {"libraries": {"lib.so": "unchanged"}}}
        completed = {"name": "add.Tensor", "status": "skip"}
        selected = ["add.Tensor", "mul.Tensor"]
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "results.jsonl"
            args = types.SimpleNamespace(
                out=output, fresh=False, jobs=1, min_jit_coverage=None
            )
            with patch.object(
                unique_cli, "make_manifest", return_value=manifest
            ):
                with (
                    patch.object(
                        unique_cli,
                        "_run_worker_safe",
                        side_effect=[completed, KeyboardInterrupt()],
                    ),
                    self.assertRaises(KeyboardInterrupt),
                ):
                    unique_cli._run_selected(args, selected)
                self.assertEqual(
                    json.loads(result_manifest_path(output).read_text()),
                    manifest,
                )
                with patch.object(
                    unique_cli,
                    "_run_worker_safe",
                    return_value={"name": "mul.Tensor", "status": "skip"},
                ) as worker:
                    self.assertEqual(
                        unique_cli._run_selected(args, selected), 0
                    )
                    worker.assert_called_once_with("mul.Tensor")

    def test_output_lock_excludes_a_second_launcher(self):
        script = (
            "import sys\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, sys.argv[2])\n"
            "from run_unique_numeric_isolated import _lock_output\n"
            "with _lock_output(Path(sys.argv[1])): pass\n"
        )
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "results.jsonl"
            command = [
                sys.executable,
                "-c",
                script,
                str(output),
                str(Path(__file__).parent),
            ]
            with unique_cli._lock_output(output):
                blocked = subprocess.run(
                    command, capture_output=True, text=True, check=False
                )
            self.assertNotEqual(blocked.returncode, 0)
            self.assertIn("Coverage output is already in use", blocked.stderr)
            subprocess.run(command, capture_output=True, check=True)


if __name__ == "__main__":
    unittest.main()
