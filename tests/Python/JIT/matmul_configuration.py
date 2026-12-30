# RUN: %PYTHON %s

import unittest

import buddy_mlir.ir as ir
import torch
import torch.nn.functional as F
from buddy.compiler.frontend import (
    DynamoCompiler,
    _host_has_riscv_v,
    make_default_torch_backend,
)
from buddy.compiler.graph import Graph
from buddy.compiler.graph.graph import _should_run_matmul_decode_pass
from buddy.compiler.ops import tosa
from torch._inductor.decomposition import decompositions


class Matmul(torch.nn.Module):
    def forward(self, a, b):
        return a @ b


class BatchMatmul(torch.nn.Module):
    def forward(self, a, b):
        return torch.bmm(a, b)


class TestMatmulConfiguration(unittest.TestCase):
    def run_matmul(self, size, vector_type):
        torch.manual_seed(42)
        a, b = torch.randn(31, 37), torch.randn(37, 43)
        compiler = DynamoCompiler(
            primary_registry=tosa.ops_registry,
            aot_autograd_decomposition=decompositions,
        )
        compiler.importer_by_export(Matmul(), a, b)
        execute = compiler.dynamo_run(
            matmul_vector_size=size, matmul_vector_type=vector_type
        )
        torch.testing.assert_close(
            execute(a, b)[0], a @ b, atol=1e-4, rtol=1e-4
        )
        torch.testing.assert_close(
            execute(a + 1, b)[0], (a + 1) @ b, atol=1e-4, rtol=1e-4
        )
        spelling = f"[{size}]" if vector_type == "scalable" else str(size)
        ir_text = str(compiler._imported_graphs[-1]._imported_module)
        self.assertIn(f"vector<{spelling}xf32>", ir_text)

    def run_batch_matmul(self, size):
        torch.manual_seed(7)
        a, b = torch.randn(3, 19, 23), torch.randn(3, 23, 29)
        compiler = DynamoCompiler(
            primary_registry=tosa.ops_registry,
            aot_autograd_decomposition=decompositions,
            matmul_vector_size=size,
        )
        compiler.importer_by_export(BatchMatmul(), a, b)
        execute = compiler.dynamo_run()
        torch.testing.assert_close(
            execute(a, b)[0], torch.bmm(a, b), atol=1e-4, rtol=1e-4
        )
        ir_text = str(compiler._imported_graphs[-1]._imported_module)
        self.assertIn(f"vector<{size}xf32>", ir_text)

    def test_fixed_widths(self):
        for size in (4, 8, 16, 32):
            with self.subTest(size=size):
                self.run_matmul(size, "fixed")
                self.run_batch_matmul(size)

    @unittest.skipUnless(
        _host_has_riscv_v(),
        "requires an RVV execution target",
    )
    def test_scalable_rvv(self):
        self.run_matmul(4, "scalable")
        a, b = torch.randn(17, 23), torch.randn(23, 19)
        backend = make_default_torch_backend(
            matmul_vector_size=4, matmul_vector_type="scalable"
        )
        compiled = torch.compile(Matmul().eval(), backend=backend)
        torch.testing.assert_close(compiled(a, b), a @ b, atol=1e-4, rtol=1e-4)

    def test_default_target_vector_selection_and_decode_matmul(self):
        torch.manual_seed(11)
        for k, n in ((32, 43), (256, 517)):
            with self.subTest(shape=(1, k, n)):
                x, w = torch.randn(1, k), torch.randn(k, n)
                compiler = DynamoCompiler(
                    primary_registry=tosa.ops_registry,
                    aot_autograd_decomposition=decompositions,
                )
                compiler.importer_by_export(Matmul(), x, w)
                execute = compiler.dynamo_run()
                torch.testing.assert_close(
                    execute(x, w)[0], x @ w, atol=1e-4, rtol=1e-4
                )
                expected_vec = (
                    "vector<[4]xf32>"
                    if _host_has_riscv_v()
                    else "vector<32xf32>"
                )
                ir_text = str(compiler._imported_graphs[-1]._imported_module)
                self.assertIn(expected_vec, ir_text)
                self.assertNotIn("__constant_", ir_text)
                if n == 517:
                    self.assertIn("omp.loop_nest", ir_text)

        # Direct Graph.lower_to_llvm_ir() stays target-neutral (32 fixed lanes).
        x_aot, w_aot = torch.randn(32, 64), torch.randn(64, 64)
        aot_compiler = DynamoCompiler(
            primary_registry=tosa.ops_registry,
            aot_autograd_decomposition=decompositions,
        )
        (aot_graph,) = aot_compiler.importer_by_export(Matmul(), x_aot, w_aot)
        aot_graph.compile()
        aot_ir = str(aot_graph._imported_module)
        self.assertIn("vector<32xf32>", aot_ir)
        self.assertIn("llvm.alloca", aot_ir)

        # Non-unit-last-stride buffers must not be routed to decode vector.load.
        with ir.Context():
            strided_mod = ir.Module.parse(
                "module {\n"
                "  func.func @decode("
                "%a: memref<1x16xf32>, "
                "%b: memref<16x16xf32, strided<[1, 16]>>, "
                "%c: memref<1x16xf32>) {\n"
                "    linalg.matmul ins(%a, %b : memref<1x16xf32>, "
                "memref<16x16xf32, strided<[1, 16]>>) "
                "outs(%c : memref<1x16xf32>)\n"
                "    return\n"
                "  }\n"
                "}\n"
            )
            self.assertFalse(
                _should_run_matmul_decode_pass(strided_mod.operation, 8)
            )

    def test_l1_tiled_gemm_and_2d_parallel_batch_matmul(self):
        torch.manual_seed(29)

        class AddMM2D(torch.nn.Module):
            def forward(self, bias, a, b):
                return torch.addmm(bias, a, b)

        for dtype, tol in ((torch.float32, 1e-4), (torch.float64, 1e-10)):
            with self.subTest(dtype=dtype):
                a = torch.randn(67, 131, dtype=dtype)
                b = torch.randn(131, 73, dtype=dtype)
                compiler = DynamoCompiler(
                    primary_registry=tosa.ops_registry,
                    aot_autograd_decomposition=decompositions,
                )
                compiler.importer_by_export(Matmul(), a, b)
                execute = compiler.dynamo_run()
                torch.testing.assert_close(
                    execute(a, b)[0], a @ b, atol=tol, rtol=tol
                )
                ir_text = str(compiler._imported_graphs[-1]._imported_module)
                self.assertNotIn("__constant_", ir_text)
                self.assertIn("omp.loop_nest", ir_text)
                self.assertIn("llvm.alloca", ir_text)

        bias = torch.randn(73)
        a2, b2 = torch.randn(67, 131), torch.randn(131, 73)
        compiled_addmm = torch.compile(
            AddMM2D().eval(), backend=make_default_torch_backend()
        )
        torch.testing.assert_close(
            compiled_addmm(bias, a2, b2),
            AddMM2D()(bias, a2, b2),
            atol=1e-4,
            rtol=1e-4,
        )

        ba = torch.randn(2, 65, 129)
        bb = torch.randn(2, 129, 71)
        comp_bmm = DynamoCompiler(
            primary_registry=tosa.ops_registry,
            aot_autograd_decomposition=decompositions,
        )
        comp_bmm.importer_by_export(BatchMatmul(), ba, bb)
        exec_bmm = comp_bmm.dynamo_run()
        torch.testing.assert_close(
            exec_bmm(ba, bb)[0], torch.bmm(ba, bb), atol=1e-4, rtol=1e-4
        )
        bmm_ir = str(comp_bmm._imported_graphs[-1]._imported_module)
        self.assertNotIn("__constant_", bmm_ir)
        self.assertIn("omp.loop_nest", bmm_ir)
        self.assertIn("llvm.alloca", bmm_ir)

    def test_fused_transposed_rhs_and_zero_init_elision(self):
        torch.manual_seed(19)

        class LinearNoBias(torch.nn.Module):
            def forward(self, x, w):
                return F.linear(x, w)

        class AddMMTransposed(torch.nn.Module):
            def forward(self, bias, x, w):
                return torch.addmm(bias, x, w.t())

        class AttentionScores(torch.nn.Module):
            def forward(self, q, k):
                return torch.matmul(q, k.transpose(-2, -1))

        x, w = torch.randn(37, 131), torch.randn(67, 131)
        w_t_contig = w.t().contiguous()

        # Default matmul_allow_fp_reassoc=False is bit-identical to A @ B_trans.
        ref_comp = DynamoCompiler(
            primary_registry=tosa.ops_registry,
            aot_autograd_decomposition=decompositions,
        )
        ref_comp.importer_by_export(Matmul(), x, w_t_contig)
        ref_out = ref_comp.dynamo_run()(x, w_t_contig)[0]

        ordered_comp = DynamoCompiler(
            primary_registry=tosa.ops_registry,
            aot_autograd_decomposition=decompositions,
        )
        ordered_comp.importer_by_export(LinearNoBias(), x, w)
        ordered_exec = ordered_comp.dynamo_run()
        ordered_out = ordered_exec(x, w)[0]
        self.assertTrue(torch.equal(ordered_out, ref_out))
        ordered_ir = str(ordered_comp._imported_graphs[-1]._imported_module)
        self.assertNotIn("linalg.transpose", ordered_ir)
        self.assertNotIn("__constant_", ordered_ir)
        self.assertIn("omp.loop_nest", ordered_ir)

        # Opt-in matmul_allow_fp_reassoc=True enables horizontal SIMD reduction.
        reassoc_comp = DynamoCompiler(
            primary_registry=tosa.ops_registry,
            aot_autograd_decomposition=decompositions,
            matmul_allow_fp_reassoc=True,
        )
        reassoc_comp.importer_by_export(LinearNoBias(), x, w)
        reassoc_exec = reassoc_comp.dynamo_run()
        torch.testing.assert_close(
            reassoc_exec(x, w)[0],
            LinearNoBias()(x, w),
            atol=1e-4,
            rtol=1e-4,
        )

        bias = torch.randn(67)
        compiled_addmm = torch.compile(
            AddMMTransposed().eval(),
            backend=make_default_torch_backend(matmul_allow_fp_reassoc=True),
        )
        torch.testing.assert_close(
            compiled_addmm(bias, x, w),
            AddMMTransposed()(bias, x, w),
            atol=1e-4,
            rtol=1e-4,
        )

        q = torch.randn(2, 4, 29, 68)
        k = torch.randn(2, 4, 31, 68)
        for reassoc in (False, True):
            with self.subTest(reassoc=reassoc):
                comp_attn = DynamoCompiler(
                    primary_registry=tosa.ops_registry,
                    aot_autograd_decomposition=decompositions,
                )
                comp_attn.importer_by_export(AttentionScores(), q, k)
                exec_attn = comp_attn.dynamo_run(
                    matmul_allow_fp_reassoc=reassoc
                )
                torch.testing.assert_close(
                    exec_attn(q, k)[0],
                    AttentionScores()(q, k),
                    atol=1e-4,
                    rtol=1e-4,
                )
                attn_ir = str(comp_attn._imported_graphs[-1]._imported_module)
                self.assertNotIn("linalg.transpose", attn_ir)
                self.assertNotIn("__constant_", attn_ir)

    def test_invalid_configuration(self):
        graph = Graph.__new__(Graph)
        for size in (0, -1, True, "4"):
            with (
                self.subTest(size=size),
                self.assertRaisesRegex(ValueError, "positive integer"),
            ):
                graph.lower_to_llvm_ir(matmul_vector_size=size)
            with (
                self.subTest(vscale=size),
                self.assertRaisesRegex(ValueError, "positive integer"),
            ):
                graph.lower_to_llvm_ir(matmul_vscale=size)
            with (
                self.subTest(compiler_size=size),
                self.assertRaisesRegex(ValueError, "positive integer"),
            ):
                DynamoCompiler(matmul_vector_size=size)
        with self.assertRaisesRegex(ValueError, "fixed or scalable"):
            graph.lower_to_llvm_ir(matmul_vector_type="unknown")
        with self.assertRaisesRegex(ValueError, "fixed or scalable"):
            DynamoCompiler(matmul_vector_type="unknown")
        for bad_bool in (1, "true"):
            with self.assertRaisesRegex(ValueError, "boolean"):
                graph.lower_to_llvm_ir(matmul_allow_fp_reassoc=bad_bool)
            with self.assertRaisesRegex(ValueError, "boolean"):
                DynamoCompiler(matmul_allow_fp_reassoc=bad_bool)


if __name__ == "__main__":
    unittest.main()
