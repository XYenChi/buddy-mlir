"""Import functional data-dependent tensor shapes from an existing FX graph."""

import copy
import operator

import torch

_ATEN = torch.ops.aten
_INDEX_RESULTS = frozenset({_ATEN.argwhere.default, _ATEN.nonzero.default})
_DYNAMIC_RESULTS = _INDEX_RESULTS | {_ATEN.masked_select.default}
_SIZE_COMPARISONS = frozenset({operator.ge, operator.le})
_ADD = frozenset({operator.add, torch.add, _ATEN.add.Scalar, _ATEN.add.Tensor})


def _example(node):
    if isinstance(node, torch.fx.Node):
        return node.meta.get("val", node.meta.get("example_value"))
    return node


def _static_cpu_tensor(value):
    return (
        isinstance(value, torch.Tensor)
        and value.device.type == "cpu"
        and value.layout == torch.strided
        and not value.is_quantized
        and all(type(size) is int for size in value.shape)
    )


def _normalize_call(node):
    target = node.target
    if target in _DYNAMIC_RESULTS:
        examples = tuple(map(_example, node.args))
        arity = 2 if target is _ATEN.masked_select.default else 1
        if (
            len(examples) != arity
            or node.kwargs
            or not all(map(_static_cpu_tensor, examples))
            or (arity == 1 and examples[0].is_complex())
        ):
            return None
        return target
    if target is _ATEN.sym_size.int and len(node.args) == 2:
        value, dim = node.args
        if (
            isinstance(value, torch.fx.Node)
            and value.target in _DYNAMIC_RESULTS
            and type(dim) is int
            and not node.kwargs
        ):
            return target
    if target in _SIZE_COMPARISONS and len(node.args) == 2:
        lhs, rhs = node.args
        if (
            isinstance(lhs, torch.fx.Node)
            and lhs.target is _ATEN.sym_size.int
            and type(rhs) is int
            and not node.kwargs
        ):
            return target
    if target is _ATEN._assert_scalar.default and len(node.args) == 2:
        predicate, message = node.args
        if (
            isinstance(predicate, torch.fx.Node)
            and predicate.target in _SIZE_COMPARISONS
            and isinstance(message, str)
            and not node.kwargs
        ):
            return _ATEN._assert_async.msg
    if target in _ADD:
        if len(node.args) != 2 or node.kwargs:
            return None
        lhs, rhs = map(_example, node.args)
        if (
            _static_cpu_tensor(lhs)
            and lhs.is_floating_point()
            and _static_cpu_tensor(_example(node))
        ):
            if _static_cpu_tensor(rhs):
                return _ATEN.add.Tensor
            if type(rhs) in (int, float):
                return _ATEN.add.Scalar
    return None


def prepare_dynamic_tensor_results(gm, inputs):
    """Reuse captured tensor metadata and symbolic sizes for a pure region."""
    if not any(
        node.op == "call_function" and node.target in _DYNAMIC_RESULTS
        for node in gm.graph.nodes
    ):
        return None
    placeholders = gm.graph.find_nodes(op="placeholder")
    if len(placeholders) != len(inputs) or not all(
        _static_cpu_tensor(value) and not value.requires_grad
        for value in inputs
    ):
        return None

    graph = copy.deepcopy(gm.graph)
    scalar_slots = []
    index_slots = []
    for node in graph.nodes:
        if node.op == "placeholder":
            example = _example(node)
            if not _static_cpu_tensor(example):
                return None
        elif node.op == "call_function":
            example = _example(node)
            target = _normalize_call(node)
            if target is None:
                return None
            node.target = target
        elif node.op == "output":
            values = node.args[0]
            if not isinstance(values, (tuple, list)) or not all(
                isinstance(value, torch.fx.Node) and value.op == "call_function"
                for value in values
            ):
                return None
            for slot, value in enumerate(values):
                if value.target in _INDEX_RESULTS:
                    index_slots.append(slot)
                elif isinstance(_example(value), (torch.SymInt, torch.SymBool)):
                    scalar_slots.append(slot)
            continue
        else:
            return None
        if isinstance(example, torch.Tensor):
            node.meta["tensor_meta"] = example

    graph.lint()
    return (
        torch.fx.GraphModule(gm, graph),
        tuple(scalar_slots),
        tuple(index_slots),
    )


def restore_dynamic_tensor_results(compiled, scalar_slots, index_slots):
    """Rebuild the public scalar leaves and ATen's column-major index layout."""
    if not (scalar_slots or index_slots):
        return compiled

    def invoke(*args):
        results = list(compiled(*args))
        for slot in scalar_slots:
            results[slot] = results[slot].item()
        for slot in index_slots:
            value = results[slot]
            stride = (1, value.shape[0])
            if value.stride() != stride:
                results[slot] = value.T.contiguous().as_strided(
                    value.shape, stride
                )
        return tuple(results)

    return invoke
