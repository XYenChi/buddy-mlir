# RUN: %PYTHON %s
"""Check standalone and composite ATen symbolic metadata ops in native execution."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from buddy.compiler.ops.linalg import ops_registry as linalg_ops_registry
from torch._inductor.decomposition import decompositions


def _assert_standalone_op(compiler, op_key: str):
    assert compiler.imported_graphs, f"No Buddy graph imported for {op_key}"
    found = any(
        getattr(node, "_torch_op", None) == op_key
        for graph in compiler.imported_graphs
        for node in graph.body
    )
    assert found, f"Expected standalone {op_key} node in Buddy graph"


base4d = torch.arange(3 * 3 * 4 * 5, dtype=torch.float32).reshape(3, 3, 4, 5)
base5d = torch.arange(2 * 3 * 2 * 3 * 4, dtype=torch.float32).reshape(
    2, 3, 2, 3, 4
)

for primary_registry in (None, linalg_ops_registry):
    compiler = DynamoCompiler(
        primary_registry=primary_registry,
        aot_autograd_decomposition=decompositions,
    )

    def run_size(x, dim):
        return torch.ops.aten.sym_size.int(x, dim)

    native_size = torch.compile(
        run_size,
        backend=TorchCompileBackend(compiler),
        fullgraph=True,
        dynamic=False,
    )
    for tensor, dim in (
        (base4d, 0),
        (base4d, -1),
        (base4d[1:, :, ::2], 2),
        (torch.empty(2, 0, 4), 1),
    ):
        actual = native_size(tensor, dim)
        expected = run_size(tensor, dim)
        assert type(actual) is int and actual == expected
        _assert_standalone_op(compiler, "sym_size.int")

    def run_stride(x, dim):
        return torch.ops.aten.sym_stride.int(x, dim)

    native_stride = torch.compile(
        run_stride,
        backend=TorchCompileBackend(compiler),
        fullgraph=True,
        dynamic=False,
    )
    for tensor, dim in (
        (base4d, 0),
        (base4d.transpose(1, 2), 1),
        (base4d.transpose(1, 2), -2),
        (base4d.contiguous(memory_format=torch.channels_last), 1),
    ):
        actual = native_stride(tensor, dim)
        expected = run_stride(tensor, dim)
        assert type(actual) is int and actual == expected
        _assert_standalone_op(compiler, "sym_stride.int")

    def run_numel(x):
        return torch.ops.aten.sym_numel.default(x)

    native_numel = torch.compile(
        run_numel,
        backend=TorchCompileBackend(compiler),
        fullgraph=True,
        dynamic=False,
    )
    for tensor in (
        torch.tensor(7.0),
        torch.empty(2, 0, 5),
        base4d[1:].transpose(1, 2),
    ):
        actual = native_numel(tensor)
        expected = run_numel(tensor)
        assert type(actual) is int and actual == expected
        _assert_standalone_op(compiler, "sym_numel.default")

    def run_offset(x):
        return torch.ops.aten.sym_storage_offset.default(x)

    native_offset = torch.compile(
        run_offset,
        backend=TorchCompileBackend(compiler),
        fullgraph=True,
        dynamic=False,
    )
    # base4d[0:2] and base4d[1:3] share identical shape and strides; the
    # storage-offset guard must invalidate across distinct offsets.
    for tensor in (
        base4d,
        base4d[0:2],
        base4d[1:3],
        base4d[0:2],
        base4d[1:, 2:, 1:].transpose(1, 2),
    ):
        actual = native_offset(tensor)
        expected = run_offset(tensor)
        assert type(actual) is int and actual == expected
        _assert_standalone_op(compiler, "sym_storage_offset.default")

    def run_contig(x, memory_format=torch.contiguous_format):
        return torch.ops.aten.sym_is_contiguous.default(
            x, memory_format=memory_format
        )

    native_contig = torch.compile(
        run_contig,
        backend=TorchCompileBackend(compiler),
        fullgraph=True,
        dynamic=False,
    )
    for tensor, fmt in (
        (base4d, torch.contiguous_format),
        (base4d.transpose(1, 2), torch.contiguous_format),
        (
            base4d.contiguous(memory_format=torch.channels_last),
            torch.contiguous_format,
        ),
        (
            base4d.contiguous(memory_format=torch.channels_last),
            torch.channels_last,
        ),
        (torch.ones(2, 1, 4, 5), torch.channels_last),
        (torch.empty(2, 0, 4, 5), torch.channels_last),
        (
            base5d.contiguous(memory_format=torch.channels_last_3d),
            torch.channels_last_3d,
        ),
    ):
        actual = native_contig(tensor, fmt)
        expected = run_contig(tensor, fmt)
        assert type(actual) is bool and actual == expected
        _assert_standalone_op(compiler, "sym_is_contiguous.default")

# Verify direct importer + dynamo_run() scalar unboxing and arity preservation.
direct_compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
sliced = base4d[1:].transpose(1, 2)
direct_compiler.importer(
    lambda t: (
        torch.ops.aten.sym_storage_offset.default(t),
        torch.ops.aten.sym_is_contiguous.default(t),
    ),
    sliced,
)
direct_out = direct_compiler.dynamo_run()(sliced)
assert direct_out == [60, False]
assert type(direct_out[0]) is int and type(direct_out[1]) is bool

print("SYM_METADATA_NATIVE_PASS")
