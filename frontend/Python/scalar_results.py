"""Lower tensor-to-scalar FX results without evaluating input data during AOT."""

import copy
import math
import operator

import torch
from torch.utils import _pytree

_ATEN = torch.ops.aten
_ITEM = {_ATEN.item.default, _ATEN._local_scalar_dense.default}
_BINARY = {
    operator.add: _ATEN.add,
    operator.sub: _ATEN.sub,
    operator.mul: _ATEN.mul,
}
_COMPARISON = {
    operator.ge: _ATEN.ge,
    operator.le: _ATEN.le,
}


def _example(node):
    return node.meta.get("val", node.meta.get("example_value"))


def _is_item(node):
    return (node.op == "call_function" and node.target in _ITEM) or (
        node.op == "call_method" and node.target == "item"
    )


def _single_cpu_tensor(node):
    value = _example(node) if isinstance(node, torch.fx.Node) else None
    if not isinstance(value, torch.Tensor):
        return None
    if value.device.type != "cpu" or value.layout != torch.strided:
        return None
    if any(type(size) is not int for size in value.shape):
        return None
    return value if math.prod(value.shape) == 1 else None


def _copy_as(graph, tensor, dtype):
    return graph.call_function(
        _ATEN._to_copy.default, (tensor,), {"dtype": dtype}
    )


def _tensorize_item(graph, node):
    if len(node.args) != 1 or node.kwargs:
        return None
    source = _single_cpu_tensor(node.args[0])
    if source is None:
        return None
    value = graph.call_function(_ATEN.detach.default, node.args)
    dtype = source.dtype
    if source.is_floating_point():
        dtype = torch.float64
    elif dtype in (torch.uint8, torch.uint16, torch.uint32):
        # Widen before reshaping: this preserves unsigned values and keeps
        # TOSA's shape operators away from unsupported unsigned element types.
        dtype = torch.int64
    value = _copy_as(graph, value, dtype)
    return graph.call_function(_ATEN.reshape.default, (value, []))


def _tensorize_user(graph, node, scalars):
    target = node.target
    if target is torch.scalar_tensor and len(node.args) == 1:
        wrapped = _example(node)
        if (
            isinstance(wrapped, torch.Tensor)
            and wrapped.device.type == "cpu"
            and wrapped.layout == torch.strided
            and wrapped.ndim == 0
        ):
            return _copy_as(graph, scalars[node.args[0]], wrapped.dtype), False
    if target is torch.sym_ite and node.args[1:] == (1, 0) and not node.kwargs:
        return _copy_as(graph, scalars[node.args[0]], torch.int64), True
    if target is _ATEN._assert_scalar.default and len(node.args) == 2:
        condition, message = node.args
        if condition in scalars and isinstance(message, str):
            return graph.call_function(
                _ATEN._assert_async.msg, (scalars[condition], message)
            ), False
    if target is operator.neg and isinstance(_example(node), torch.SymFloat):
        return graph.call_function(
            _ATEN.neg.default, (scalars[node.args[0]],)
        ), True
    if target in _BINARY and isinstance(_example(node), torch.SymFloat):
        operands = []
        for argument in node.args:
            if argument in scalars:
                operands.append(
                    _copy_as(graph, scalars[argument], torch.float64)
                )
            elif type(argument) in (int, float):
                operands.append(
                    graph.call_function(
                        _ATEN.scalar_tensor.default,
                        (argument,),
                        {"dtype": torch.float64},
                    )
                )
            else:
                return None
        return graph.call_function(
            _BINARY[target].Tensor, tuple(operands)
        ), True
    if target in _COMPARISON and not node.kwargs and len(node.args) == 2:
        left, right = node.args
        if left in scalars and type(right) is int:
            return graph.call_function(
                _COMPARISON[target].Scalar, (scalars[left], right)
            ), True
    return None


def prepare_scalar_results(gm):
    """Keep values boxed until Dynamo's callable boundary."""
    if not any(_is_item(node) for node in gm.graph.nodes):
        return gm, ()
    graph = copy.deepcopy(gm.graph)
    scalars = {}
    replacements = {}
    direct_slots = ()
    for node in list(graph.nodes):
        if node.op == "output":
            leaves = _pytree.tree_leaves(node.args[0])
            direct_slots = tuple(
                i
                for i, leaf in enumerate(leaves)
                if isinstance(leaf, torch.fx.Node) and leaf in scalars
            )
        elif _is_item(node):
            with graph.inserting_before(node):
                value = _tensorize_item(graph, node)
            if value is None:
                return gm, ()
            scalars[node] = replacements[node] = value
        elif any(operand in scalars for operand in node.all_input_nodes):
            if node.op != "call_function":
                return gm, ()
            with graph.inserting_before(node):
                result = _tensorize_user(graph, node, scalars)
            if result is None:
                return gm, ()
            value, scalar = result
            replacements[node] = value
            if scalar:
                scalars[node] = value

    for old, new in reversed(tuple(replacements.items())):
        old.replace_all_uses_with(new)
        graph.erase_node(old)
    graph.lint()
    return torch.fx.GraphModule(gm, graph), direct_slots


def unbox_scalar_results(compiled, slots):
    if not slots:
        return compiled

    def invoke(*args):
        leaves, spec = _pytree.tree_flatten(compiled(*args))
        for slot in slots:
            leaves[slot] = leaves[slot].item()
        return _pytree.tree_unflatten(leaves, spec)

    return invoke
