# RUN: %PYTHON %s | FileCheck %s
# CHECK: BCE_OUT_COMPOSITION_PASS
import json
import operator
import tempfile
import time
import traceback
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from buddy.compiler.bce_out import _CallerOutNumpyScope
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from buddy.compiler.ops import tosa
from torch._inductor.decomposition import decompositions

_temporary = tempfile.TemporaryDirectory(prefix="buddy-bce-composition-")
ROOT = Path(_temporary.name)
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
records, errors, cases, controls = ([], [], [], [])


def values(tensor):
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "stride": list(tensor.stride()),
        "offset": tensor.storage_offset(),
        "values": tensor.tolist(),
        "resizable": tensor.untyped_storage().resizable(),
    }


def storage(tensor):
    return torch.as_strided(
        tensor,
        (tensor.untyped_storage().nbytes() // tensor.element_size(),),
        (1,),
        storage_offset=0,
    )


def same(actual, expected):
    assert (
        actual.dtype == expected.dtype
        and actual.shape == expected.shape
        and (actual.stride() == expected.stride())
        and (actual.storage_offset() == expected.storage_offset())
    )
    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-13 if actual.dtype == torch.float64 else 2e-06,
        atol=1e-14 if actual.dtype == torch.float64 else 2e-07,
        equal_nan=True,
    )
    mask = (actual == 0) & (expected == 0)
    assert torch.equal(
        torch.signbit(actual)[mask], torch.signbit(expected)[mask]
    )


@contextmanager
def no_host_math():
    original = torch._ops.OpOverload.__call__

    def checked(op, *args, **kwargs):
        assert op._schema.name != "aten::binary_cross_entropy", (
            "Original BCE host fallback"
        )
        return original(op, *args, **kwargs)

    def denied(*args, **kwargs):
        raise AssertionError("Host numerical fallback")

    with (
        patch.object(torch._ops.OpOverload, "__call__", checked),
        patch.object(torch.Tensor, "add_", denied),
        patch.object(torch.Tensor, "mul_", denied),
        patch.object(torch.Tensor, "sum", denied),
        patch.object(torch, "log", denied),
        patch.object(torch, "log1p", denied),
    ):
        yield


def before_after(x, y, out, marker):
    out.add_(2.0)
    marker.add_(3.0)
    before = marker.clone()
    result = torch.ops.aten.binary_cross_entropy.out(x, y, None, 1, out=out)
    out.mul_(0.5)
    after = out + marker.sum()
    return (result, out, marker, before, after)


def other_inputs(x, y, out, marker):
    shifted = x * 0.75 + 0.1
    marker.add_(1.0)
    result = torch.ops.aten.binary_cross_entropy.out(
        shifted, y, None, 1, out=out
    )
    after = marker * 2.0
    return (result, out, marker, after)


def alias_chain(x, y, out, marker):
    aliased = torch.ops.aten.add_.Tensor(out, 2.0)
    marker.add_(1.0)
    before = marker.clone()
    result = torch.ops.aten.binary_cross_entropy.out(x, y, None, 1, out=aliased)
    marker.mul_(2.0)
    after = out + marker.sum()
    return (result, aliased, out, marker, before, after)


def inplace_operator(x, y, out, marker):
    aliased = operator.iadd(out, 2.0)
    marker.add_(1.0)
    result = torch.ops.aten.binary_cross_entropy.out(x, y, None, 1, out=aliased)
    after = out * 2.0
    return (result, aliased, out, marker, after)


def caller_view(x, y, out, marker):
    aliased = out.view(1)
    marker.add_(1.0)
    result = torch.ops.aten.binary_cross_entropy.out(x, y, None, 1, out=aliased)
    after = aliased + marker.sum()
    return (result, aliased, out, marker, after)


def two_bce(x, y, wide_x, wide_y, out, marker):
    first = torch.ops.aten.binary_cross_entropy.out(x, y, None, 1, out=out)
    out.add_(0.5)
    marker.add_(1.0)
    second = torch.ops.aten.binary_cross_entropy.out(
        wide_x, wide_y, None, 2, out=out
    )
    after = out * 2.0
    return (first, second, out, marker, after)


def factory(name, dtype, variant=0, bad=False):
    x = torch.tensor([0.2, 0.7] if variant == 0 else [0.35, 0.8], dtype=dtype)
    y = torch.tensor([1.0, 0.0] if variant == 0 else [0.25, 0.9], dtype=dtype)
    shape = (3,) if name in ("alias_chain", "inplace_operator") else ()
    sentinel = -7.0 if variant == 0 else -3.0
    out = (
        torch.as_strided(
            torch.full((8,), sentinel, dtype=dtype),
            shape,
            torch.empty(shape).stride(),
        )
        if bad
        else torch.full(shape, sentinel, dtype=dtype)
    )
    marker = torch.tensor(
        [2.0, 4.0] if variant == 0 else [1.0, -1.0], dtype=dtype
    )
    if name == "two_bce":
        wide_x = torch.tensor(
            [0.1, 0.25, 0.4, 0.7, 0.9]
            if variant == 0
            else [0.15, 0.3, 0.45, 0.6, 0.8],
            dtype=dtype,
        )
        wide_y = torch.tensor([1.0, 0.0, 0.25, 0.75, 0.5], dtype=dtype)
        if bad:
            wide_x[1 if bad == "late" else 0] = 2.0
        return (x, y, wide_x, wide_y, out, marker)
    if bad:
        x[1 if bad == "late" else 0] = 2.0
    return (x, y, out, marker)


def check_outputs(name, returned, expected, args, reference):
    for actual, oracle in zip(returned, expected):
        same(actual, oracle)
    out_position = 4 if name == "two_bce" else 2
    caller = args[out_position]
    assert returned[0] is returned[1]
    if name == "caller_view":
        assert returned[2] is caller and returned[0] is not caller
        assert torch._C._is_alias_of(returned[0], caller)
    elif name in ("alias_chain", "inplace_operator", "two_bce"):
        assert returned[0] is returned[2] is caller
    else:
        assert returned[0] is caller
    same(storage(caller), storage(reference[out_position]))
    same(args[-1], reference[-1])
    assert caller.untyped_storage().resizable()
    return out_position


def run_case(name, fn, dtype, entry):
    torch._dynamo.reset()
    compiler = DynamoCompiler(
        primary_registry=tosa.ops_registry,
        aot_autograd_decomposition=decompositions,
    )
    wrappers = []
    tag = name + "-" + str(dtype).split(".")[-1]

    def backend(gm, examples):
        (OUT / (tag + ".original_fx.txt")).write_text(gm.code)
        wrapper = TorchCompileBackend(compiler)(gm, examples)
        wrappers.append(wrapper)
        (OUT / (tag + ".partitioned_fx.txt")).write_text(
            wrapper.bce_partitioned_fx.code
        )
        return wrapper

    compiled = (
        torch.compile(fn, backend=backend, fullgraph=True)
        if entry == "dynamo"
        else None
    )
    for variant in (0, 1):
        reference = factory(name, dtype, variant)
        args = factory(name, dtype, variant)
        expected = fn(*reference)
        if compiled is None:
            if name == "inplace_operator":
                fx = torch.fx.Graph()
                x = fx.placeholder("x")
                y = fx.placeholder("y")
                out = fx.placeholder("out")
                marker = fx.placeholder("marker")
                alias = fx.call_function(operator.iadd, (out, 2.0))
                fx.call_method("add_", (marker, 1.0))
                result = fx.call_function(
                    torch.ops.aten.binary_cross_entropy.out,
                    (x, y, None, 1),
                    {"out": alias},
                )
                after = fx.call_function(operator.mul, (out, 2.0))
                fx.output((result, alias, out, marker, after))
                gm = torch.fx.GraphModule({}, fx)
            else:
                gm = torch.fx.symbolic_trace(fn)
            assert any(
                node.op == "call_function"
                and node.target is torch.ops.aten.binary_cross_entropy.out
                for node in gm.graph.nodes
            )
            compiled = backend(gm, args)
        if variant:
            with no_host_math():
                returned = compiled(*args)
        else:
            returned = compiled(*args)
        out_position = check_outputs(name, returned, expected, args, reference)
        records.append(
            {
                "case": tag,
                "entry": entry,
                "variant": variant,
                "out": values(args[out_position]),
                "oracle": values(reference[out_position]),
                "full_storage": values(storage(args[out_position])),
                "stats": json.loads(
                    json.dumps(wrappers[0].bce_partition_stats)
                ),
            }
        )
    assert len(wrappers) == 1
    graphs = len(compiler.imported_graphs)
    before = json.loads(json.dumps(wrappers[0].bce_partition_stats))
    assert all(
        partition["compiled_profiles"] == 1
        for partition in before["partitions"]
    )
    for number, bad in enumerate((True, "late"), 1):
        reference = factory(name, dtype, bad=bad)
        args = factory(name, dtype, bad=bad)
        try:
            fn(*reference)
        except RuntimeError as error:
            message = str(error)
        else:
            raise AssertionError("Reference invalid input accepted")
        try:
            with no_host_math():
                compiled(*args)
        except RuntimeError as error:
            assert str(error) == message, (str(error), message)
        else:
            raise AssertionError("Native invalid input accepted")
        same(args[out_position], reference[out_position])
        same(storage(args[out_position]), storage(reference[out_position]))
        same(args[-1], reference[-1])
        after = wrappers[0].bce_partition_stats
        assert (
            after["partitions"][-1]["calls"]
            == before["partitions"][-1]["calls"]
        )
        assert sum(item["errors"] for item in after["partitions"]) == number
        errors.append(
            {
                "case": tag,
                "error": message,
                "caller": values(args[out_position]),
                "marker": values(args[-1]),
                "full_storage": values(storage(args[out_position])),
                "stats": json.loads(json.dumps(after)),
            }
        )
    reference = factory(name, dtype, 1)
    args = factory(name, dtype, 1)
    expected = fn(*reference)
    with no_host_math():
        returned = compiled(*args)
    check_outputs(name, returned, expected, args, reference)
    records.append(
        {"case": tag, "recovery": True, "out": values(args[out_position])}
    )
    if name == "other_inputs":
        assert wrappers[0].bce_partition_stats["numpy_snapshot_copies"] == 0
    if name in ("before_after", "other_inputs") and dtype == torch.float32:
        prepared = [factory(name, dtype, i % 2) for i in range(6)]
        snapshots = wrappers[0].bce_partition_stats["numpy_snapshot_copies"]
        start = time.perf_counter()
        with no_host_math():
            for args in prepared:
                result = compiled(*args)
                assert (
                    result[0] is args[out_position]
                    and args[out_position].untyped_storage().resizable()
                )
        controls.append(
            {
                "case": tag,
                "kind": "warm_native_timing_not_coverage_count",
                "calls": 6,
                "elapsed_seconds": time.perf_counter() - start,
                "added_numpy_snapshots": wrappers[0].bce_partition_stats[
                    "numpy_snapshot_copies"
                ]
                - snapshots,
            }
        )
    if name == "before_after" and dtype == torch.float32:
        for borrowed in (False, True):
            prepared = []
            for i in range(6):
                args = list(factory(name, dtype, i % 2))
                base = (
                    torch.from_numpy(np.full(8, -7.0, dtype=np.float32))
                    if borrowed
                    else torch.full((8,), -7.0)
                )
                args[2] = torch.as_strided(base, (), ())
                prepared.append(tuple(args))
            snapshots = wrappers[0].bce_partition_stats["numpy_snapshot_copies"]
            start = time.perf_counter()
            with no_host_math():
                for args in prepared:
                    result = compiled(*args)
                    assert (
                        result[0] is args[2]
                        and args[2].untyped_storage().resizable()
                        is not borrowed
                    )
            delta = (
                wrappers[0].bce_partition_stats["numpy_snapshot_copies"]
                - snapshots
            )
            assert delta == (0 if borrowed else 12)
            controls.append(
                {
                    "case": tag,
                    "kind": "equal_capacity_scope_timing",
                    "borrowed_nonresizable": borrowed,
                    "storage_elements": 8,
                    "calls": 6,
                    "elapsed_seconds": time.perf_counter() - start,
                    "added_numpy_snapshots": delta,
                }
            )

        def no_snapshot(self, func, types, args=(), kwargs=None):
            return func(*args, **{} if kwargs is None else kwargs)

        args = factory(name, dtype)
        with patch.object(
            _CallerOutNumpyScope, "__torch_function__", no_snapshot
        ):
            try:
                compiled(*args)
            except RuntimeError as error:
                assert "not resizable" in str(error)
                text = str(error)
            else:
                raise AssertionError(
                    "Disabled snapshot did not expose NumPy ABI transition"
                )
        controls.append(
            {
                "case": tag,
                "kind": "disabled_guard_negative",
                "error": text,
                "caller": values(args[out_position]),
            }
        )
        args = factory(name, dtype)
        reference = factory(name, dtype)
        expected = fn(*reference)
        with no_host_math():
            returned = compiled(*args)
        check_outputs(name, returned, expected, args, reference)
    assert len(compiler.imported_graphs) == graphs
    for i, graph in enumerate(compiler.imported_graphs):
        text = str(graph._imported_module)
        assert "llvm.func" in text
        (OUT / (tag + f".kernel-{i}.llvm.mlir")).write_text(text)
    cases.append(
        {
            "case": tag,
            "entry": entry,
            "real_native_graphs": graphs,
            "stats": wrappers[0].bce_partition_stats,
        }
    )


try:
    for dtype in (torch.float32, torch.float64):
        for name, fn, entry in [
            ("before_after", before_after, "dynamo"),
            ("other_inputs", other_inputs, "dynamo"),
            ("alias_chain", alias_chain, "exact_fx"),
            ("inplace_operator", inplace_operator, "exact_fx"),
            ("caller_view", caller_view, "exact_fx"),
            ("two_bce", two_bce, "dynamo"),
        ]:
            run_case(name, fn, dtype, entry)

    def plain(x, y):
        return (x + y * 2.0,)

    comp = DynamoCompiler(primary_registry=tosa.ops_registry)

    def denied_scope(*args, **kwargs):
        raise AssertionError("Generic ordinary graph entered BCE scope")

    with patch.object(_CallerOutNumpyScope, "__init__", denied_scope):
        args = (torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0]))
        compiled = TorchCompileBackend(comp)(
            torch.fx.symbolic_trace(plain), args
        )
        result = compiled(*args)
        same(result[0], torch.tensor([7.0, 10.0]))
    assert len(comp.imported_graphs) == 1
    controls.append(
        {"kind": "no_bce_ordinary_native_scope_bypass", "native_graphs": 1}
    )
    status = {
        "status": "pass",
        "torch": torch.__version__,
        "git": torch.version.git_version,
        "cases": len(cases),
        "native_graphs": sum(case["real_native_graphs"] for case in cases),
        "success_calls": len(records),
        "range_error_calls": len(errors),
        "controls": len(controls),
    }
except BaseException as error:
    status = {
        "status": "fail",
        "type": type(error).__name__,
        "error": str(error),
        "traceback": traceback.format_exc(),
        "cases": len(cases),
        "records": len(records),
        "errors": len(errors),
    }
for name, data in [
    ("status", status),
    ("records", records),
    ("errors", errors),
    ("cases", cases),
    ("controls", controls),
]:
    (OUT / (name + ".json")).write_text(json.dumps(data, indent=2) + "\n")
print(json.dumps(status, indent=2), flush=True)
if status["status"] == "pass":
    print(
        "BCE_OUT_COMPOSITION_PASS",
        status["cases"],
        status["native_graphs"],
        status["success_calls"],
        status["range_error_calls"],
    )
raise SystemExit(status["status"] != "pass")
