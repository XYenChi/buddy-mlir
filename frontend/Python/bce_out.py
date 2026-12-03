"""Preserve CPU BCE's caller-buffer geometry across AOT functionalization.

ATen native/Loss.cpp binary_cross_entropy_out_cpu first writes a squeezed,
possibly resized view, then weights and reduces the original caller Tensor.
Its shape and unselected storage tail are therefore part of the computation.
All arithmetic and range predicates below are compiled by Buddy. The host
wrapper only commits native results using the existing resize/copy ABI.
"""

import copy
import operator
from contextvars import ContextVar

import torch
from torch.overrides import TorchFunctionMode


class _CallerOutNumpyScope(TorchFunctionMode):
    """Snapshot only caller-out aliases crossing the existing NumPy ABI."""

    def __init__(self, protected):
        self.protected = protected
        self.copies = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if (
            func is torch.Tensor.numpy
            and args
            and args[0].untyped_storage().resizable()
            and any(
                torch._C._is_alias_of(args[0], value)
                for value in self.protected
            )
        ):
            self.copies += 1
            return func(args[0].clone(), *args[1:], **kwargs)
        return func(*args, **kwargs)


def _alias_roots(value):
    """Resolve only caller-backed aliases, without examining tensor values."""
    if not isinstance(value, torch.fx.Node):
        return set()
    if value.op in {"placeholder", "get_attr"}:
        return {value}
    schema = getattr(value.target, "_schema", None)
    if schema is not None:
        result_aliases = set().union(
            *(
                result.alias_info.before_set | result.alias_info.after_set
                for result in schema.returns
                if result.alias_info is not None
            )
        )
        roots = set()
        for index, argument in enumerate(schema.arguments):
            alias = argument.alias_info
            if alias is None or not result_aliases.intersection(
                alias.before_set | alias.after_set
            ):
                continue
            operand = (
                value.args[index]
                if index < len(value.args)
                else value.kwargs.get(argument.name)
            )
            roots.update(_alias_roots(operand))
        return roots
    if value.op == "call_method" and (
        value.target
        in {
            "view",
            "view_as",
            "squeeze",
            "unsqueeze",
            "transpose",
            "t",
            "detach",
            "as_strided",
        }
        or value.target.endswith("_")
        and not value.target.startswith("__")
    ):
        return _alias_roots(value.args[0])
    if value.op == "call_function" and value.target in {
        operator.iadd,
        operator.isub,
        operator.imul,
        operator.itruediv,
        operator.ifloordiv,
        operator.imod,
        operator.ipow,
        operator.iand,
        operator.ior,
        operator.ixor,
        operator.ilshift,
        operator.irshift,
    }:
        return _alias_roots(value.args[0])
    return set()


def _runtime_profile(values):
    tensors = []

    def item(value):
        if isinstance(value, torch.Tensor):
            tensors.append(value)
            return (
                "tensor",
                tuple(value.shape),
                tuple(value.stride()),
                value.storage_offset(),
                value.dtype,
                value.device,
                value.requires_grad,
            )
        if isinstance(value, (list, tuple)):
            return (type(value), tuple(item(x) for x in value))
        if isinstance(value, dict):
            return (dict, tuple((key, item(x)) for key, x in value.items()))
        return (type(value), value)

    signature = item(values)
    aliases = tuple(
        (left is right, torch._C._is_alias_of(left, right))
        for i, left in enumerate(tensors)
        for right in tensors[:i]
    )
    return signature, aliases


def _compile_bce_partitions(compiler, gm, inputs, return_type, target):
    """Preserve original side-effect order and compile every numerical child."""
    from torch.fx.passes.split_module import split_module

    graph = copy.deepcopy(gm.graph)
    original = torch.fx.GraphModule(gm, graph)
    placeholders = list(graph.find_nodes(op="placeholder"))
    positions = {node: i for i, node in enumerate(placeholders)}
    protected_roots = set()
    groups = {}
    group = 0
    in_normal_group = False
    for node in graph.nodes:
        if node.op in {"placeholder", "get_attr", "output"}:
            continue
        if node.op == "call_function" and node.target is target:
            roots = _alias_roots(node.kwargs.get("out"))
            if not roots:
                raise NotImplementedError(
                    "Composed BCE.out currently requires caller-backed out storage"
                )
            protected_roots.update(roots)
            if in_normal_group:
                group += 1
            groups[node] = group
            group += 1
            in_normal_group = False
        else:
            groups[node] = group
            in_normal_group = True
    partitioned = split_module(
        original, original, groups.__getitem__, keep_original_order=True
    )
    active_outputs = ContextVar("buddy_bce_caller_outputs")
    stats = {"numpy_snapshot_copies": 0, "partitions": []}
    for call in partitioned.graph.find_nodes(op="call_module"):
        partition = partitioned.get_submodule(call.target)
        output = next(iter(partition.graph.find_nodes(op="output")))
        single = isinstance(output.args[0], torch.fx.Node)
        if single:
            output.args = ((output.args[0],),)
            partition.recompile()
        body = torch.fx.GraphModule(partition, copy.deepcopy(partition.graph))
        body_inputs = list(body.graph.find_nodes(op="placeholder"))
        out_slot = None
        for operation in body.graph.find_nodes(
            op="call_function", target=target
        ):
            if operation.target is target:
                operand = operation.kwargs.get("out")
                if operand not in body_inputs:
                    raise NotImplementedError(
                        "BCE.out partition requires an existing output argument"
                    )
                out_slot = body_inputs.index(operand)
        cache = {}
        record = {
            "name": call.target,
            "compiled_profiles": 0,
            "calls": 0,
            "errors": 0,
        }
        stats["partitions"].append(record)

        def run_partition(
            *args,
            partition=body,
            single=single,
            cache=cache,
            record=record,
            out_slot=out_slot,
        ):
            if out_slot is not None and not any(
                torch._C._is_alias_of(args[out_slot], value)
                for value in active_outputs.get()
            ):
                raise NotImplementedError(
                    "BCE.out composed result does not alias caller-backed storage"
                )
            profile = _runtime_profile(args)
            if profile not in cache:
                # Compile only when execution reaches this boundary. Earlier
                # writes survive a later BCE error or unsupported operation.
                cache[profile] = compiler._compile_fx(
                    partition, list(args), return_type
                )
                record["compiled_profiles"] += 1
            record["calls"] += 1
            try:
                result = cache[profile](*args)
            except Exception:
                record["errors"] += 1
                raise
            return result[0] if single else tuple(result)

        partition.forward = run_partition

    def execute(*args):
        protected = []
        for root in protected_roots:
            if root.op == "placeholder":
                value = args[positions[root]]
            else:
                value = gm
                for name in root.target.split("."):
                    value = getattr(value, name)
            if not isinstance(value, torch.Tensor):
                raise NotImplementedError(
                    "BCE.out caller storage requires Tensor inputs/buffers"
                )
            protected.append(value)
        scope = _CallerOutNumpyScope(protected)
        token = active_outputs.set(tuple(protected))
        try:
            with scope:
                return partitioned(*args)
        finally:
            stats["numpy_snapshot_copies"] += scope.copies
            active_outputs.reset(token)

    execute.bce_partition_stats = stats
    execute.bce_partitioned_fx = partitioned
    return execute


def _weight_error(out, weight):
    if weight is None:
        return None
    try:
        shape = torch.broadcast_shapes(tuple(out.shape), tuple(weight.shape))
    except RuntimeError:
        a, b = tuple(out.shape), tuple(weight.shape)
        rank = max(len(a), len(b))
        a, b = (1,) * (rank - len(a)) + a, (1,) * (rank - len(b)) + b
        for i in range(rank - 1, -1, -1):
            if a[i] != b[i] and a[i] != 1 and b[i] != 1:
                return f"The size of tensor a ({a[i]}) must match the size of tensor b ({b[i]}) at non-singleton dimension {i}"
        raise
    if tuple(shape) != tuple(out.shape):
        return f"output with shape {list(out.shape)} doesn't match the broadcast shape {list(shape)}"
    return None


def _bce_cpu_formula(self, target, weight=None, reduction=1, *, out):
    x, y = torch.broadcast_tensors(self.squeeze(), target.squeeze())
    flat_x, flat_y = x.reshape(-1), y.reshape(-1)
    clamp = x.new_full((), -100.0)
    loss = (
        (y - 1) * torch.maximum(torch.log1p(-x), clamp)
        - y * torch.maximum(torch.log(x), clamp)
        if x.numel()
        else x
    )
    loss_flat = loss.reshape(-1)
    if tuple(out.squeeze().shape) == tuple(loss.shape):
        staged = loss.reshape(out.shape)
    else:
        visible = out.numel()
        written = loss.numel()
        if visible <= written:
            staged = loss_flat[:visible].reshape(out.shape)
        else:
            staged = torch.cat((loss_flat, out.reshape(-1)[written:])).reshape(
                out.shape
            )
    if weight is not None and _weight_error(out, weight) is None:
        staged = (staged * weight).to(out.dtype)
    if reduction == 1:
        reduced = (
            staged.mean()
            if staged.numel()
            else staged.new_full((), float("nan"))
        )
    elif reduction == 2:
        reduced = staged.sum() if staged.numel() else staged.new_zeros(())
    else:
        reduced = staged
    # Keep original CPU elementwise input/target error priority and prefix.
    if loss.numel():
        bad_x = torch.logical_not((flat_x >= 0) & (flat_x <= 1))
        bad_y = torch.logical_not((flat_y >= 0) & (flat_y <= 1))
        bad = bad_x | bad_y
        first = torch.argmax(bad.to(torch.float32))
        first_x_bad = torch.gather(bad_x, 0, first.reshape(1)).reshape(())
        code = torch.where(bad.any(), torch.where(first_x_bad, 1, 2), 0).to(
            torch.int32
        )
    else:
        first = out.new_zeros((), dtype=torch.int64)
        code = out.new_zeros((), dtype=torch.int32)
    return loss, staged, reduced, code, first


def _example(node):
    return (
        node.meta.get("example_value", node.meta.get("val"))
        if isinstance(node, torch.fx.Node)
        else node
    )


def compile_bce_out_fx(compiler, gm, inputs, return_type):
    """Compile one original BCE.out graph; unsupported contracts fail explicitly."""
    target = getattr(
        getattr(torch.ops.aten, "binary_cross_entropy", None), "out", None
    )
    # Respect a caller's actual replacement. PyTorch's stock out wrapper is
    # exactly the implementation whose caller-buffer contract is repaired.
    configured = compiler._aot_autograd_decomposition.get(target)
    if configured is not None:
        from torch._inductor.decomposition import decompositions

        if configured is not decompositions.get(target):
            return None
    original_calls = [
        node
        for node in gm.graph.nodes
        if node.op == "call_function" and node.target is target
    ]
    if not original_calls:
        return None
    nodes = list(gm.graph.nodes)
    calls = [
        node
        for node in nodes
        if node.op in {"call_function", "call_method", "call_module"}
    ]
    if (
        len(original_calls) != 1
        or len(calls) != 1
        or any(node.op == "get_attr" for node in nodes)
    ):
        return _compile_bce_partitions(
            compiler, gm, inputs, return_type, target
        )
    operation = original_calls[0]
    if len(operation.args) < 2 or "out" not in operation.kwargs:
        raise NotImplementedError(
            "BCE.out requires its original explicit caller buffer"
        )
    placeholders = [node for node in nodes if node.op == "placeholder"]
    if len(placeholders) != len(inputs):
        raise NotImplementedError("BCE.out placeholder profile mismatch")
    examples = dict(zip(placeholders, inputs))

    def example(value):
        return (
            examples.get(value, _example(value))
            if isinstance(value, torch.fx.Node)
            else value
        )

    self, target_value = map(example, operation.args[:2])
    out = example(operation.kwargs["out"])
    weight = example(
        operation.args[2]
        if len(operation.args) > 2
        else operation.kwargs.get("weight")
    )
    reduction = (
        operation.args[3]
        if len(operation.args) > 3
        else operation.kwargs.get("reduction", 1)
    )
    tensors = [self, target_value, out] + ([] if weight is None else [weight])
    if (
        type(reduction) is not int
        or not all(isinstance(value, torch.Tensor) for value in tensors)
        or self.dtype not in (torch.float32, torch.float64)
        or any(
            value.device.type != "cpu"
            or value.dtype != self.dtype
            or value.requires_grad
            or not value.is_contiguous()
            for value in tensors
        )
        or any(
            torch._C._is_alias_of(out, value)
            for value in (self, target_value)
            + (() if weight is None else (weight,))
        )
    ):
        raise NotImplementedError(
            "BCE.out supports separate contiguous CPU no-grad f32/f64 buffers"
        )
    profile = tuple(
        (tuple(value.shape), value.dtype, tuple(value.stride()))
        for value in tensors
    )
    weight_error = _weight_error(out, weight)
    pure_graph = copy.deepcopy(gm.graph)
    pure_call = next(
        node for node in pure_graph.nodes if node.name == operation.name
    )
    pure_call.target = _bce_cpu_formula
    output = next(node for node in pure_graph.nodes if node.op == "output")
    values = []
    for i in range(5):
        with pure_graph.inserting_before(output):
            values.append(
                pure_graph.call_function(operator.getitem, (pure_call, i))
            )
    output.args = (tuple(values),)
    native = compiler._compile_prepared_fx(
        torch.fx.GraphModule(gm, pure_graph), inputs, return_type
    )
    if not compiler.imported_graphs:
        raise RuntimeError("BCE.out native graph was not imported")
    compiler.imported_graphs[-1].original_bce_out_schema = str(target._schema)
    original_output = next(node for node in nodes if node.op == "output").args[
        0
    ]
    positions = {node: i for i, node in enumerate(placeholders)}

    def resolve(value, args):
        if value is operation:
            return resolve(operation.kwargs["out"], args)
        if isinstance(value, torch.fx.Node):
            if value in positions:
                return args[positions[value]]
            raise NotImplementedError("Unsupported BCE.out output expression")
        if isinstance(value, tuple):
            return tuple(resolve(x, args) for x in value)
        if isinstance(value, list):
            return [resolve(x, args) for x in value]
        if isinstance(value, dict):
            return {k: resolve(v, args) for k, v in value.items()}
        return value

    def execute(*args):
        x, y = (resolve(value, args) for value in operation.args[:2])
        destination = resolve(operation.kwargs["out"], args)
        current_weight = (
            resolve(operation.args[2], args)
            if len(operation.args) > 2
            else resolve(operation.kwargs.get("weight"), args)
        )
        current = [x, y, destination] + (
            [] if current_weight is None else [current_weight]
        )
        if any(
            value.device.type != "cpu" or value.requires_grad
            for value in current
        ) or any(
            torch._C._is_alias_of(destination, value)
            for value in (x, y)
            + (() if current_weight is None else (current_weight,))
        ):
            raise NotImplementedError(
                "BCE.out requires separate CPU no-grad runtime buffers"
            )
        if (
            tuple(
                (tuple(value.shape), value.dtype, tuple(value.stride()))
                for value in current
            )
            != profile
        ):
            raise NotImplementedError(
                "BCE.out caller shape/dtype/stride changed without recompilation"
            )
        # The ordinary NumPy input ABI marks Torch storage non-resizable.
        # Snapshot ABI inputs so the actual caller buffer can still grow.
        # These are copies only; every arithmetic result is native-produced.
        native_args = tuple(
            value.clone() if isinstance(value, torch.Tensor) else value
            for value in args
        )
        raw, weighted, reduced, code, first = native(*native_args)
        view = destination.squeeze()
        if tuple(view.shape) != tuple(raw.shape):
            view.resize_(raw.shape)
        error = int(code.item())
        if error:
            count = int(first.item())
            if count:
                view.reshape(-1)[:count].copy_(raw.reshape(-1)[:count])
            name = "input" if error == 1 else "target"
            raise RuntimeError(
                f"all elements of {name} should be between 0 and 1"
            )
        view.copy_(raw)
        if weight_error is not None:
            raise RuntimeError(weight_error)
        if current_weight is not None:
            destination.copy_(weighted)
        if reduction in (1, 2):
            destination.resize_(reduced.shape).copy_(reduced)
        return resolve(original_output, args)

    execute.bce_original_schema = str(target._schema)
    execute.bce_native = native
    return execute
