# RUN: %PYTHON %s
"""Exercise schema-derived out buffers and legal bitwise/factory inputs."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import aten_coverage_runner as runner
import torch


class InputGenerationTests(unittest.TestCase):
    def test_list_out_cardinality_shapes_and_dtypes_come_from_functional_result(
        self,
    ):
        first = torch.tensor(
            [[-2.0, 3.0, -4.0], [1.0, 2.0, 3.0]], dtype=torch.float64
        )
        second = torch.tensor([3.0, -5.0], dtype=torch.float32)

        def template():
            return [[first, second]], {}

        args, kwargs = runner._get_inputs_for_op(
            "_foreach_abs.out",
            torch.ops.aten._foreach_abs.out._schema,
            {"_foreach_abs.default": template},
        )
        self.assertIs(args[0][0], first)
        self.assertEqual(len(kwargs["out"]), 2)
        for actual, expected in zip(kwargs["out"], (first, second)):
            self.assertEqual(actual.shape, expected.shape)
            self.assertEqual(actual.dtype, expected.dtype)
        torch.testing.assert_close(
            first,
            torch.tensor(
                [[-2.0, 3.0, -4.0], [1.0, 2.0, 3.0]], dtype=torch.float64
            ),
        )
        torch.ops.aten._foreach_abs.out(*args, **kwargs)
        for actual, expected in zip(
            kwargs["out"], torch.ops.aten._foreach_abs.default(args[0])
        ):
            torch.testing.assert_close(actual, expected)

    def test_explicit_out_template_has_priority_without_reference_execution(
        self,
    ):
        supplied = ([[torch.tensor([-2.0, 3.0])]], {"out": [torch.empty(2)]})
        with patch.object(
            runner,
            "_reference_out_inputs",
            side_effect=AssertionError("must not run"),
        ):
            actual = runner._get_inputs_for_op(
                "_foreach_abs.out",
                torch.ops.aten._foreach_abs.out._schema,
                {"_foreach_abs.out": lambda: supplied},
            )
        self.assertIs(actual[0], supplied[0])
        self.assertIs(actual[1], supplied[1])

    def test_single_out_uses_broadcast_result_shape_and_promoted_dtype(self):
        first = torch.tensor([[-2.0], [3.0]], dtype=torch.float32)
        second = torch.tensor([[1.0, -4.0, 2.0]], dtype=torch.float64)
        args, kwargs = runner._get_inputs_for_op(
            "add.out",
            torch.ops.aten.add.out._schema,
            {"add.Tensor": lambda: ([first, second], {"alpha": -0.75})},
        )
        expected = torch.ops.aten.add.Tensor(first, second, alpha=-0.75)
        out = kwargs["out"]
        self.assertEqual(out.shape, (2, 3))
        self.assertEqual(out.dtype, torch.float64)
        self.assertEqual(kwargs["alpha"], -0.75)
        self.assertNotEqual(out.data_ptr(), first.data_ptr())
        self.assertNotEqual(out.data_ptr(), second.data_ptr())
        out.fill_(-17)
        result = runner._run_numeric_check(
            "add.out",
            torch.ops.aten.add.out,
            torch.ops.aten.add.out._schema,
            args,
            kwargs,
            torch.ops.aten.add.out,
            args,
            kwargs,
            runner._reset_dynamo_and_compiler(),
            metadata_only=False,
        )
        self.assertEqual(result.status, "pass", result.reason)
        self.assertEqual(result.evidence_kind, "jit_reference_value_comparison")
        actual = torch.ops.aten.add.out(*args, **kwargs)
        self.assertEqual(actual.data_ptr(), out.data_ptr())
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(first, torch.tensor([[-2.0], [3.0]]))

    def test_multiple_out_buffers_preserve_return_order_shapes_and_dtypes(self):
        tensor = torch.tensor(
            [[-2.0, 5.0, 1.0], [7.0, -3.0, 2.0]], dtype=torch.float64
        )
        target = torch.ops.aten.max.dim_max
        args, kwargs = runner._get_inputs_for_op(
            "max.dim_max",
            target._schema,
            {"max.dim": lambda: ([tensor, 1], {"keepdim": True})},
        )
        expected = torch.ops.aten.max.dim(tensor, 1, keepdim=True)
        outs = runner._out_arguments(target._schema)
        self.assertEqual(len(outs), 2)
        for argument, value in zip(outs, expected):
            out = kwargs[argument.name]
            self.assertEqual(out.shape, (2, 1))
            self.assertEqual(out.dtype, value.dtype)
            out.fill_(-17)
        result = runner._run_numeric_check(
            "max.dim_max",
            target,
            target._schema,
            args,
            kwargs,
            target,
            args,
            kwargs,
            runner._reset_dynamo_and_compiler(),
            metadata_only=False,
        )
        self.assertEqual(result.status, "pass", result.reason)
        self.assertEqual(result.evidence_kind, "jit_reference_value_comparison")
        actual = target(*args, **kwargs)
        for argument, value, reference in zip(outs, actual, expected):
            self.assertEqual(value.data_ptr(), kwargs[argument.name].data_ptr())
            torch.testing.assert_close(value, reference)

    def test_explicit_single_out_and_resize_fixtures_are_not_normalized(self):
        for name, target, supplied in (
            (
                "add.out",
                torch.ops.aten.add.out,
                ([torch.ones(2), torch.ones(2)], {"out": torch.empty(0)}),
            ),
            (
                "resize_.default",
                torch.ops.aten.resize_.default,
                ([torch.ones(2), [4]], {}),
            ),
        ):
            with (
                self.subTest(name=name),
                patch.object(
                    runner,
                    "_reference_out_inputs",
                    side_effect=AssertionError(
                        "must preserve explicit fixture"
                    ),
                ),
            ):
                args, kwargs = runner._get_inputs_for_op(
                    name,
                    target._schema,
                    {name: lambda supplied=supplied: supplied},
                )
            self.assertIs(args, supplied[0])
            self.assertIs(kwargs, supplied[1])

    def test_non_cpu_reference_output_is_not_used_to_allocate_out(self):
        class Target:
            _schema = SimpleNamespace(returns=[object()])

            def __str__(self):
                return "aten.fake.default"

            def __call__(self):
                return torch.empty(2, device="meta")

        with (
            patch.object(
                runner, "_functional_out_target", return_value=Target()
            ),
            patch.object(runner, "_get_inputs_for_op", return_value=([], {})),
        ):
            result = runner._reference_out_inputs(
                "neg.out", torch.ops.aten.neg.out._schema, {}
            )
        self.assertEqual(result.status, "fail")
        self.assertEqual(result.reason, "input_gen:out_reference_requires_cpu")

    def test_functional_matching_is_exact_and_preserves_input_overload(self):
        target = runner._functional_out_target(
            torch.ops.aten._foreach_add.ScalarList_out._schema
        )
        self.assertIs(target, torch.ops.aten._foreach_add.ScalarList)
        target = runner._functional_out_target(
            torch.ops.aten._foreach_add.List_out._schema
        )
        self.assertIs(target, torch.ops.aten._foreach_add.List)
        target = runner._functional_out_target(
            torch.ops.aten.bartlett_window.out._schema
        )
        self.assertIs(target, torch.ops.aten.bartlett_window.default)

    def test_reference_preserves_cpu_rng_and_explicit_generator_state(self):
        generator = torch.Generator().manual_seed(42)
        global_before = torch.random.get_rng_state().clone()
        generator_before = generator.get_state().clone()

        def reference(values, generator):
            torch.rand(3)
            return [
                value + torch.rand(value.shape, generator=generator)
                for value in values
            ]

        class Target:
            _schema = type("Schema", (), {"returns": [object()]})()

            def __str__(self):
                return "aten.fake.default"

            def __call__(self, *args, **kwargs):
                return reference(*args, **kwargs)

        with (
            patch.object(
                runner, "_functional_out_target", return_value=Target()
            ),
            patch.object(
                runner,
                "_get_inputs_for_op",
                return_value=([[torch.ones(3)]], {"generator": generator}),
            ),
        ):
            result = runner._reference_out_inputs(
                "_foreach_abs.out", torch.ops.aten._foreach_abs.out._schema, {}
            )
        self.assertIsInstance(result, tuple)
        self.assertTrue(
            torch.equal(torch.random.get_rng_state(), global_before)
        )
        self.assertTrue(torch.equal(generator.get_state(), generator_before))

    def test_mixed_functional_returns_bind_out_arguments_in_schema_order(self):
        schema = SimpleNamespace(
            name="aten::fake",
            arguments=[
                SimpleNamespace(
                    name="samples", type="List[Tensor]", is_out=True
                ),
                SimpleNamespace(name="indices", type="Tensor", is_out=True),
            ],
        )

        class Target:
            _schema = SimpleNamespace(returns=[object(), object()])

            def __str__(self):
                return "aten.fake.default"

            def __call__(self):
                return [
                    torch.ones(2, dtype=torch.float64),
                    torch.ones(3),
                ], torch.ones(4, dtype=torch.int64)

        with (
            patch.object(
                runner, "_functional_out_target", return_value=Target()
            ),
            patch.object(runner, "_get_inputs_for_op", return_value=([], {})),
        ):
            args, kwargs = runner._reference_out_inputs("fake.out", schema, {})
        self.assertEqual(args, [])
        self.assertEqual(
            [tuple(x.shape) for x in kwargs["samples"]], [(2,), (3,)]
        )
        self.assertEqual(kwargs["samples"][0].dtype, torch.float64)
        self.assertEqual(kwargs["indices"].dtype, torch.int64)
        self.assertEqual(kwargs["indices"].shape, (4,))

    def test_unknown_return_binding_does_not_guess_list_lengths(self):
        class Target:
            _schema = type("Schema", (), {"returns": [object()]})()

            def __str__(self):
                return "aten.fake.default"

            def __call__(self, *args, **kwargs):
                return 7

        with (
            patch.object(
                runner, "_functional_out_target", return_value=Target()
            ),
            patch.object(
                runner,
                "_get_inputs_for_op",
                return_value=([[torch.ones(3)]], {}),
            ),
        ):
            self.assertIsNone(
                runner._reference_out_inputs(
                    "_foreach_abs.out",
                    torch.ops.aten._foreach_abs.out._schema,
                    {},
                )
            )

    def test_schema_generated_bitwise_alias_inputs_are_integral_and_eager_valid(
        self,
    ):
        for name in (
            "__iand__.Tensor",
            "__ixor__.Scalar",
            "__ilshift__.Tensor",
            "__rshift__.Scalar_out",
        ):
            with self.subTest(name=name):
                packet, overload = name.split(".")
                op = getattr(getattr(torch.ops.aten, packet), overload)
                ok, reason, args, kwargs = runner.build_inputs(op._schema)
                self.assertTrue(ok, reason)
                for item in (*args, *kwargs.values()):
                    if isinstance(item, torch.Tensor):
                        self.assertEqual(item.dtype, torch.int64)
                op(*args, **kwargs)
        self.assertEqual(
            runner._canonical_base_op("__irshift__"), "bitwise_right_shift"
        )
        self.assertEqual(runner._canonical_base_op("add_"), "add")

    def test_single_tensor_list_out_really_writes_nonuniform_values_through_jit(
        self,
    ):
        name = "_foreach_abs.out"
        entry = {"op": "_foreach_abs", "overload": "out", "notes": ""}
        result = runner.run_aten_coverage_numeric(
            name,
            entry,
            runner._reset_dynamo_and_compiler(),
            {
                "_foreach_abs.default": lambda: (
                    [[torch.tensor([-2.0, 3.0, -4.0])]],
                    {},
                )
            },
        )
        self.assertEqual(result.status, "pass", result.reason)
        self.assertEqual(result.evidence_kind, "jit_reference_value_comparison")

    def test_backward_evidence_requires_the_original_explicit_fixture(self):
        verified = "diagonal_backward.default"
        for run in (runner.run_aten_op, runner.run_aten_coverage_numeric):
            result = run(
                verified,
                {"op": "diagonal_backward", "overload": "default"},
                None,
                {},
            )
            self.assertEqual(result.status, "skip")
            self.assertEqual(result.reason, "skip:backward")
            name = "unverified_backward.default"
            result = run(
                name,
                {"op": "unverified_backward", "overload": "default"},
                None,
                {
                    name: lambda: (_ for _ in ()).throw(
                        AssertionError("must not execute")
                    )
                },
            )
            self.assertEqual(result.status, "skip")
            self.assertEqual(result.reason, "skip:backward")

    def test_nonempty_window_length_without_replacing_dtype_defaults(self):
        for name in (
            "bartlett_window",
            "blackman_window",
            "hamming_window",
            "hann_window",
            "kaiser_window",
        ):
            op = getattr(torch.ops.aten, name).default
            ok, reason, args, kwargs = runner.build_inputs(op._schema)
            self.assertTrue(ok, reason)
            self.assertEqual(args[0], 8)
            self.assertNotIn("dtype", kwargs)
            result = op(*args, **kwargs)
            self.assertEqual(result.shape, (8,))
            self.assertEqual(result.dtype, torch.get_default_dtype())


if __name__ == "__main__":
    unittest.main()
