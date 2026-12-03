# RUN: %PYTHON %s
"""Real schema/eager contracts for the generated CPU reference fixtures."""

import unittest

import torch
from aten_reference_fixtures import reference_fixture


def tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for child in value:
            yield from tensors(child)
    elif isinstance(value, dict):
        for child in value.values():
            yield from tensors(child)


class ReferenceFixtureTests(unittest.TestCase):
    def test_cpu_eager_exact_overloads(self):
        # These exercise distinct rank, scalar, TensorList and dimension rules.
        names = (
            "adaptive_avg_pool1d.default",
            "adaptive_avg_pool2d.default",
            "adaptive_avg_pool3d.default",
            "_adaptive_avg_pool2d.default",
            "_adaptive_avg_pool3d.default",
            "avg_pool1d.default",
            "_upsample_nearest_exact1d.default",
            "_upsample_nearest_exact2d.default",
            "_upsample_nearest_exact3d.default",
            "_convolution.default",
            "thnn_conv2d.default",
            "slow_conv3d.default",
            "matrix_power.default",
            "linalg_matrix_norm.default",
            "linalg_matrix_norm.str_ord",
            "linalg_multi_dot.default",
            "cross.default",
            "_cdist_forward.default",
            "_unsafe_view.default",
            "_foreach_add.Tensor",
        )
        for name in names:
            with self.subTest(name=name):
                base, overload = name.rsplit(".", 1)
                op = getattr(getattr(torch.ops.aten, base), overload)
                fixture = reference_fixture(name, op._schema)
                self.assertIsNotNone(fixture)
                args, kwargs = fixture
                result = op(*args, **kwargs)
                values = list(tensors(result))
                self.assertTrue(values)
                self.assertTrue(any(t.numel() for t in values))
                self.assertTrue(all(t.device.type == "cpu" for t in values))
                self.assertTrue(all(torch.isfinite(t).all() for t in values))

    def test_schema_identity_and_out_ownership(self):
        op = torch.ops.aten.cross.default
        self.assertIsNone(reference_fixture("cross.out", op._schema))
        out = torch.ops.aten.cross.out
        self.assertIsNone(reference_fixture("cross.out", out._schema))
        self.assertIsNone(
            reference_fixture("add.Tensor", torch.ops.aten.add.Tensor._schema)
        )

    def test_fresh_inputs_without_rng_consumption(self):
        op = torch.ops.aten._convolution.default
        state = torch.random.get_rng_state().clone()
        first = reference_fixture("_convolution.default", op._schema)
        second = reference_fixture("_convolution.default", op._schema)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        left, right = list(tensors(first)), list(tensors(second))
        self.assertEqual(len(left), len(right))
        for a, b in zip(left, right):
            self.assertTrue(torch.equal(a, b))
            self.assertNotEqual(a.data_ptr(), b.data_ptr())

    def test_default_dtype_is_respected(self):
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            fixture = reference_fixture(
                "cross.default", torch.ops.aten.cross.default._schema
            )
            self.assertTrue(
                all(t.dtype == torch.float64 for t in tensors(fixture))
            )
        finally:
            torch.set_default_dtype(previous)

    def test_mutable_examples_have_real_writeback(self):
        for base in ("addr_", "fill_diagonal_", "put_"):
            with self.subTest(base=base):
                op = getattr(torch.ops.aten, base).default
                args, kwargs = reference_fixture(base + ".default", op._schema)
                before = args[0].clone()
                result = op(*args, **kwargs)
                self.assertEqual(result.data_ptr(), args[0].data_ptr())
                self.assertFalse(torch.equal(before, args[0]))


if __name__ == "__main__":
    unittest.main()
