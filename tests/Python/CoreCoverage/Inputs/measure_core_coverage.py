"""Run the installed PyTorch Core ATen and workload-observed prims cases."""
import argparse
import json
import os
import platform
import multiprocessing
import sys
import traceback
from pathlib import Path

import torch
import torchgen
import yaml
from torch._inductor.decomposition import decompositions

from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from closure_models import discover

# Static metadata calls must themselves reach Buddy in standalone tests.
STANDALONE_METADATA = {
    "aten.sym_is_contiguous.default", "aten.sym_numel.default",
    "aten.sym_size.int", "aten.sym_storage_offset.default", "aten.sym_stride.int",
}


def decode(value):
    if isinstance(value, list):
        return [decode(item) for item in value]
    if not isinstance(value, dict):
        return value
    if "tensor" in value:
        shape, stride = value["shape"], value["stride"]
        dtype = getattr(torch, value["dtype"])
        data = torch.tensor(decode(value["tensor"]), dtype=dtype).reshape(shape)
        if tuple(stride) == data.stride():
            return data
        return torch.empty_strided(shape, stride, dtype=dtype).copy_(data)
    if "complex" in value:
        return complex(*value["complex"])
    if isinstance(value.get("device"), str):
        return torch.device(value["device"])
    if "torch" in value:
        return getattr(torch, value["torch"])
    return {key: decode(item) for key, item in value.items()}


def targets():
    path = Path(torchgen.__file__).parent / "packaged/ATen/native/native_functions.yaml"
    names = set()
    for entry in yaml.safe_load(path.read_text()):
        tags = entry.get("tags", [])
        if "core" in ([tags] if isinstance(tags, str) else tags):
            name = entry["func"].split("(")[0]
            names.add("aten." + (name if "." in name else name + ".default"))
    if not names:
        raise RuntimeError(f"No core tags in {path}")
    workloads = discover()
    names.update(op for ops in workloads.values() for op in ops if op.startswith("prims."))
    return sorted(names), workloads


def measure(name, templates, connection):
    stage = "INPUT_FAIL"
    try:
        namespace, packet, overload = name.split(".")
        op = getattr(getattr(getattr(torch.ops, namespace), packet), overload)
        torch.manual_seed(42)
        case = templates[name]
        args, kwargs = decode(case)
        ref_args, ref_kwargs = decode(case)
        torch.manual_seed(123)
        expected = op(*ref_args, **ref_kwargs)
        stage = "COMPILE_FAIL"
        compiler = DynamoCompiler(aot_autograd_decomposition=decompositions)
        def invoke(*args, **kwargs):
            return op(*args, **kwargs)

        fn = torch.compile(invoke, backend=TorchCompileBackend(compiler), fullgraph=True, dynamic=False)
        torch.manual_seed(123)
        actual = fn(*args, **kwargs)
        if not compiler.imported_graphs:
            raise RuntimeError("Dynamo did not send a graph to Buddy")
        if name in STANDALONE_METADATA:
            op_key = name.removeprefix("aten.")
            if not any(getattr(node, "_torch_op", None) == op_key
                       for graph in compiler.imported_graphs for node in graph.body):
                raise RuntimeError(f"{name} did not reach the Buddy graph as a standalone node")
        stage = "WRONG"
        if packet in {"empty", "empty_strided", "empty_like", "new_empty", "new_empty_strided"}:
            assert (actual.shape, actual.dtype, actual.stride()) == (expected.shape, expected.dtype, expected.stride())
        else:
            torch.testing.assert_close(actual, expected, equal_nan=True)
        for i, arg in enumerate(op._schema.arguments):
            if arg.alias_info and arg.alias_info.is_write:
                torch.testing.assert_close(
                    args[i] if i < len(args) else kwargs[arg.name],
                    ref_args[i] if i < len(ref_args) else ref_kwargs[arg.name],
                    equal_nan=True,
                )
        result = {"status": "PASS"}
    except Exception:
        result = {"status": stage, "error": traceback.format_exc()[-12000:]}
    finally:
        torch._dynamo.reset()
    connection.send(result)
    connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    names, workloads = targets()
    cases = json.loads(Path(__file__).with_name("core_cases.json").read_text())
    templates = {"aten." + name: case for name, case in cases.items()}
    ctx = multiprocessing.get_context("fork")
    results = {}
    for name in names:
        reader, writer = ctx.Pipe(duplex=False)
        worker = ctx.Process(target=measure, args=(name, templates, writer))
        worker.start()
        writer.close()
        try:
            if reader.poll(180):
                results[name] = reader.recv()
            else:
                results[name] = {"status": "TIMEOUT"}
        except EOFError:
            results[name] = {"status": "PROCESS_FAIL"}
        finally:
            if name in results and results[name]["status"] == "TIMEOUT":
                worker.kill()
            worker.join()
            reader.close()
        if worker.exitcode:
            results[name].update(status="PROCESS_FAIL", exitcode=worker.exitcode)
        print(name, results[name]["status"], flush=True)
    passed = sum(row["status"] == "PASS" for row in results.values())
    args.json.write_text(json.dumps(dict(torch=torch.__version__, torch_git=torch.version.git_version,
                                         arch=platform.machine(), python=sys.version,
                                         buddy_commit=os.environ.get("GITHUB_SHA"), workloads=workloads,
                                         passed=passed, total=len(names), results=results), indent=2))
    print(f"{passed}/{len(names)} passed")
    return int(passed != len(names))


if __name__ == "__main__":
    sys.exit(main())
