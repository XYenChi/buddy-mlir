# RUN: %PYTHON %s
"""Check full gradients, out alias/writeback, and live nonconstant operands."""

import unittest

import aten_coverage_runner as runner
import torch
from activation_backward_profiles import (
    VERIFIED_ACTIVATION_BACKWARD_OVERLOADS,
    activation_backward_inputs,
)
from buddy.compiler.frontend import TorchCompileBackend
from coverage_reporting import apply_comparison_policy


def target(name):
    base, overload = name.split(".", 1)
    return getattr(getattr(torch.ops.aten, base), overload)


def _call_operator(op):
    def call(*args, **kwargs):
        return op(*args, **kwargs)

    return call


def numeric(name, args, kwargs):
    coverage = runner.load_coverage_map(
        __import__("pathlib")
        .Path(__file__)
        .with_name("aten_coverage_catalog.json")
    )
    result = runner.run_aten_coverage_numeric(
        name,
        coverage[name],
        runner._reset_dynamo_and_compiler(),
        {
            name: lambda: (
                runner.clone_inputs(args),
                runner.clone_inputs(kwargs),
            )
        },
    )
    assert result.status == "pass", (name, result.reason)
    assert result.evidence_kind == "jit_reference_value_comparison", result


class ActivationBackwardProfilesTest(unittest.TestCase):
    def test_profiles_are_fresh_cpu_values_and_preserve_rng(self):
        self.assertEqual(len(VERIFIED_ACTIVATION_BACKWARD_OVERLOADS), 21)
        before = torch.random.get_rng_state().clone()
        for name in sorted(VERIFIED_ACTIVATION_BACKWARD_OVERLOADS):
            for dtype in (torch.float32, torch.float64):
                args, kwargs = activation_backward_inputs(name, dtype)
                op = target(name)
                result = op(
                    *runner.clone_inputs(args), **runner.clone_inputs(kwargs)
                )
                valid, reason, items = runner._flatten_outputs(result)
                self.assertTrue(valid, reason)
                self.assertTrue(items)
                self.assertTrue(
                    all(
                        kind == "tensor"
                        and value.device.type == "cpu"
                        and value.dtype == dtype
                        and value.numel()
                        and torch.isfinite(value).all()
                        for kind, value in items
                    )
                )
                if name == "_prelu_kernel_backward.default":
                    self.assertEqual(len(items), 2)
                    self.assertFalse(torch.equal(items[0][1], items[1][1]))
                again, _ = activation_backward_inputs(name, dtype)
                self.assertNotEqual(args[0].data_ptr(), again[0].data_ptr())
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_exact_names_and_caller_template_priority(self):
        with self.assertRaises(KeyError):
            activation_backward_inputs("silu_backward.default")
        name = "mish_backward.default"
        op = target(name)
        provided = ([torch.tensor([0.25]), torch.tensor([-0.5])], {})
        actual = runner._get_inputs_for_op(
            name, op._schema, {name: lambda: provided}
        )
        self.assertIs(actual[0], provided[0])
        self.assertIs(actual[1], provided[1])

    def test_native_original_gradients_both_dtypes(self):
        apply_comparison_policy("strict")
        calls = 0
        for name in sorted(VERIFIED_ACTIVATION_BACKWARD_OVERLOADS):
            for dtype in (torch.float32, torch.float64):
                with self.subTest(name=name, dtype=dtype):
                    args, kwargs = activation_backward_inputs(name, dtype)
                    numeric(name, args, kwargs)
                    calls += 1
                    print(
                        f"ACTIVATION_BACKWARD_STRICT_PASS {name} dtype={dtype}",
                        flush=True,
                    )
        self.assertEqual(calls, 42)
        print("ACTIVATION_BACKWARD_JIT_PASS cases=42", flush=True)

    def test_gelu_tanh_approximation_both_dtypes(self):
        apply_comparison_policy("strict")
        calls = 0
        for name in ("gelu_backward.default", "gelu_backward.grad_input"):
            for dtype in (torch.float32, torch.float64):
                args, kwargs = activation_backward_inputs(name, dtype)
                kwargs["approximate"] = "tanh"
                numeric(name, args, kwargs)
                calls += 1
        self.assertEqual(calls, 4)
        print("ACTIVATION_GELU_TANH_PASS cases=4", flush=True)

    def test_out_alias_live_input_and_repeated_writeback(self):
        kernels = calls = 0
        for name in sorted(VERIFIED_ACTIVATION_BACKWARD_OVERLOADS):
            op = target(name)
            outs = [a for a in op._schema.arguments if a.is_out]
            if not outs:
                continue
            self.assertEqual(len(outs), 1)
            for dtype in (torch.float32, torch.float64):
                torch._dynamo.reset()
                compiler = runner._make_compiler()
                compiled = torch.compile(
                    _call_operator(op),
                    backend=TorchCompileBackend(compiler),
                    fullgraph=True,
                )
                for scale in (1.0, -0.625):
                    args, kwargs = activation_backward_inputs(name, dtype)
                    args[0].mul_(scale)
                    expected = op(
                        *runner.clone_inputs(args),
                        **runner.clone_inputs(kwargs),
                    )
                    readonly = runner.clone_inputs(args)
                    out = kwargs[outs[0].name]
                    out.fill_(float("nan"))
                    actual = compiled(*args, **kwargs)
                    self.assertIsInstance(actual, torch.Tensor)
                    self.assertEqual(actual.data_ptr(), out.data_ptr())
                    self.assertEqual(actual.shape, out.shape)
                    self.assertEqual(actual.dtype, dtype)
                    rtol, atol = (
                        (1e-4, 1e-5) if dtype == torch.float32 else (1e-6, 1e-8)
                    )
                    torch.testing.assert_close(
                        actual, expected, rtol=rtol, atol=atol
                    )
                    torch.testing.assert_close(
                        out, expected, rtol=rtol, atol=atol
                    )
                    for old, value in zip(readonly, args):
                        if isinstance(old, torch.Tensor):
                            torch.testing.assert_close(
                                value, old, rtol=0, atol=0
                            )
                    self.assertEqual(len(compiler._imported_graphs), 1)
                    calls += 1
                kernels += 1
        self.assertEqual((kernels, calls), (18, 36))
        print("ACTIVATION_OUT_ALIAS_PASS kernels=18 calls=36", flush=True)


if __name__ == "__main__":
    unittest.main()
