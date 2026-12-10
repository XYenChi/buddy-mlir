# ===- dynamic_tensor_results.py ----------------------------------------------
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# ===----------------------------------------------------------------------===
#
# Import functional data-dependent tensor shape regions from an FX graph.
#
# ===----------------------------------------------------------------------===

import copy
import operator

import torch

_ATEN = torch.ops.aten
_INDEX_RESULTS = frozenset({_ATEN.argwhere.default, _ATEN.nonzero.default})
_UNIQUE_RESULTS = frozenset(
    {
        _ATEN._unique.default,
        _ATEN._unique2.default,
        _ATEN.unique_dim.default,
        _ATEN.unique_consecutive.default,
    }
)
_DYNAMIC_RESULTS = (
    _INDEX_RESULTS | {_ATEN.masked_select.default} | _UNIQUE_RESULTS
)
_DYNAMIC_OUT_TO_DEFAULT = {
    _ATEN.nonzero.out: (_ATEN.nonzero.default, ("out",)),
    _ATEN.masked_select.out: (_ATEN.masked_select.default, ("out",)),
    _ATEN._unique.out: (_ATEN._unique.default, ("out0", "out1")),
    _ATEN._unique2.out: (_ATEN._unique2.default, ("out0", "out1", "out2")),
    _ATEN.unique_dim.out: (
        _ATEN.unique_dim.default,
        ("out0", "out1", "out2"),
    ),
    _ATEN.unique_consecutive.out: (
        _ATEN.unique_consecutive.default,
        ("out0", "out1", "out2"),
    ),
}
_BUILTIN_DYNAMIC = frozenset(
    {
        torch.nonzero,
        torch.argwhere,
        torch.masked_select,
        torch.unique,
        torch.unique_consecutive,
    }
)
_SIZE_COMPARISONS = frozenset({operator.ge, operator.le})
_ADD = frozenset({operator.add, torch.add, _ATEN.add.Scalar, _ATEN.add.Tensor})
_SUB = frozenset({operator.sub, torch.sub, _ATEN.sub.Scalar, _ATEN.sub.Tensor})
_MUL = frozenset({operator.mul, torch.mul, _ATEN.mul.Scalar, _ATEN.mul.Tensor})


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


def _dynamic_cpu_tensor(value):
    return (
        isinstance(value, torch.Tensor)
        and value.device.type == "cpu"
        and value.layout == torch.strided
        and not value.is_quantized
    )


def _wire_unique_call(graph, node, call, return_inverse, return_counts):
    ex_out = _example(node)
    empty_i64 = torch.empty((0,), dtype=torch.int64)
    if isinstance(ex_out, torch.Tensor):
        meta_tuple = (ex_out, empty_i64, empty_i64)
        call.meta["val"] = meta_tuple
        call.meta["tensor_meta"] = meta_tuple
        item0 = graph.call_function(operator.getitem, (call, 0))
        item0.meta["val"] = ex_out
        item0.meta["tensor_meta"] = ex_out
        node.replace_all_uses_with(item0)
        return True
    if not isinstance(ex_out, tuple):
        return False
    if return_inverse and return_counts and len(ex_out) == 3:
        meta_tuple = ex_out
        slot_map = {0: 0, 1: 1, 2: 2}
    elif return_inverse and not return_counts and len(ex_out) == 2:
        meta_tuple = (ex_out[0], ex_out[1], empty_i64)
        slot_map = {0: 0, 1: 1}
    elif not return_inverse and return_counts and len(ex_out) == 2:
        meta_tuple = (ex_out[0], empty_i64, ex_out[1])
        slot_map = {0: 0, 1: 2}
    else:
        return False
    call.meta["val"] = meta_tuple
    call.meta["tensor_meta"] = meta_tuple
    for user in list(node.users):
        if (
            user.op != "call_function"
            or user.target is not operator.getitem
            or len(user.args) != 2
            or user.args[1] not in slot_map
        ):
            return False
        user.args = (call, slot_map[user.args[1]])
    return True


def _rewrite_builtin_unique(graph, node):
    if node.target is torch.unique:
        x = node.args[0]
        sorted_flag = bool(
            node.args[1]
            if len(node.args) > 1
            else node.kwargs.get("sorted", True)
        )
        return_inverse = bool(
            node.args[2]
            if len(node.args) > 2
            else node.kwargs.get("return_inverse", False)
        )
        return_counts = bool(
            node.args[3]
            if len(node.args) > 3
            else node.kwargs.get("return_counts", False)
        )
        dim = (
            node.args[4] if len(node.args) > 4 else node.kwargs.get("dim", None)
        )
        ex_x = _example(x)
        if not _static_cpu_tensor(ex_x) or ex_x.is_complex():
            return False
        with graph.inserting_before(node):
            if dim is None:
                call = graph.call_function(
                    _ATEN._unique2.default,
                    (x, sorted_flag, return_inverse, return_counts),
                )
            else:
                if type(dim) is not int:
                    return False
                call = graph.call_function(
                    _ATEN.unique_dim.default,
                    (x, dim, sorted_flag, return_inverse, return_counts),
                )
            if not _wire_unique_call(
                graph, node, call, return_inverse, return_counts
            ):
                return False
        graph.erase_node(node)
        return True

    if node.target is torch.unique_consecutive:
        x = node.args[0]
        return_inverse = bool(
            node.args[1]
            if len(node.args) > 1
            else node.kwargs.get("return_inverse", False)
        )
        return_counts = bool(
            node.args[2]
            if len(node.args) > 2
            else node.kwargs.get("return_counts", False)
        )
        dim = (
            node.args[3] if len(node.args) > 3 else node.kwargs.get("dim", None)
        )
        ex_x = _example(x)
        if not _static_cpu_tensor(ex_x) or ex_x.is_complex():
            return False
        if dim is not None and type(dim) is not int:
            return False
        with graph.inserting_before(node):
            call = graph.call_function(
                _ATEN.unique_consecutive.default,
                (x, return_inverse, return_counts, dim),
            )
            if not _wire_unique_call(
                graph, node, call, return_inverse, return_counts
            ):
                return False
        graph.erase_node(node)
        return True

    return False


def _normalize_call(node):
    target = node.target
    if target is torch.nonzero:
        if node.kwargs.get("as_tuple", False) or (
            len(node.args) > 1 and node.args[1]
        ):
            return None
        target = _ATEN.nonzero.default
        node.args = (node.args[0],)
        node.kwargs = {}
    elif target is torch.argwhere:
        target = _ATEN.argwhere.default
    elif target is torch.masked_select:
        target = _ATEN.masked_select.default

    if target in _INDEX_RESULTS or target is _ATEN.masked_select.default:
        examples = tuple(map(_example, node.args))
        arity = 2 if target is _ATEN.masked_select.default else 1
        if (
            len(examples) != arity
            or node.kwargs
            or not all(map(_static_cpu_tensor, examples))
        ):
            return None
        return target

    if target in _UNIQUE_RESULTS:
        if node.kwargs or not node.args:
            return None
        ex_x = _example(node.args[0])
        if not _static_cpu_tensor(ex_x) or ex_x.is_complex():
            return None
        return target

    if target is operator.getitem and len(node.args) == 2 and not node.kwargs:
        src, idx = node.args
        if (
            isinstance(src, torch.fx.Node)
            and src.target in _UNIQUE_RESULTS
            and type(idx) is int
        ):
            return target

    if target is _ATEN.sym_size.int and len(node.args) == 2 and not node.kwargs:
        value, dim = node.args
        if (
            isinstance(value, torch.fx.Node)
            and (
                value.target in _DYNAMIC_RESULTS
                or (
                    value.target is operator.getitem
                    and isinstance(value.args[0], torch.fx.Node)
                    and value.args[0].target in _UNIQUE_RESULTS
                )
            )
            and type(dim) is int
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

    for group, tensor_op, scalar_op in (
        (_ADD, _ATEN.add.Tensor, _ATEN.add.Scalar),
        (_SUB, _ATEN.sub.Tensor, _ATEN.sub.Scalar),
        (_MUL, _ATEN.mul.Tensor, _ATEN.mul.Scalar),
    ):
        if target in group:
            if len(node.args) != 2 or node.kwargs:
                return None
            lhs, rhs = map(_example, node.args)
            if _dynamic_cpu_tensor(lhs) and _dynamic_cpu_tensor(_example(node)):
                if _dynamic_cpu_tensor(rhs):
                    return tensor_op
                if type(rhs) in (int, float):
                    return scalar_op
    return None


def prepare_dynamic_tensor_results(gm, inputs):
    """Reuse captured tensor metadata and symbolic sizes for a pure region."""
    if not any(
        node.op == "call_function"
        and (
            node.target in _DYNAMIC_RESULTS
            or node.target in _BUILTIN_DYNAMIC
            or node.target in _DYNAMIC_OUT_TO_DEFAULT
        )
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
    copied_placeholders = graph.find_nodes(op="placeholder")
    ph_index = {ph: idx for idx, ph in enumerate(copied_placeholders)}
    for idx, ph in enumerate(copied_placeholders):
        if _example(ph) is None:
            ph.meta["val"] = inputs[idx]
            ph.meta["tensor_meta"] = inputs[idx]

    out_bindings = []
    for node in list(graph.nodes):
        if node.op != "call_function":
            continue
        if node.target in (torch.unique, torch.unique_consecutive):
            if not _rewrite_builtin_unique(graph, node):
                return None
        elif node.target in _DYNAMIC_OUT_TO_DEFAULT:
            default_op, out_names = _DYNAMIC_OUT_TO_DEFAULT[node.target]
            if set(node.kwargs.keys()) != set(out_names):
                return None
            dest_phs = []
            for key in out_names:
                dest = node.kwargs[key]
                if dest not in ph_index:
                    return None
                dest_phs.append(ph_index[dest])
            if len(set(dest_phs)) != len(dest_phs):
                return None
            ex_node = _example(node)
            node.target = default_op
            node.kwargs = {}
            if len(out_names) == 1:
                out_bindings.append((dest_phs[0], node))
            else:
                if not isinstance(ex_node, tuple) or len(ex_node) != len(
                    out_names
                ):
                    return None
                items = []
                for i, ex_item in enumerate(ex_node):
                    matches = [
                        u
                        for u in list(node.users)
                        if u.op == "call_function"
                        and u.target is operator.getitem
                        and u.args == (node, i)
                    ]
                    if matches:
                        gi = matches[0]
                        for dup in matches[1:]:
                            dup.replace_all_uses_with(gi)
                            graph.erase_node(dup)
                    else:
                        with graph.inserting_after(
                            items[-1] if items else node
                        ):
                            gi = graph.call_function(
                                operator.getitem, (node, i)
                            )
                            gi.meta["val"] = ex_item
                            gi.meta["tensor_meta"] = ex_item
                    items.append(gi)
                for ph_i, gi in zip(dest_phs, items):
                    out_bindings.append((ph_i, gi))

    scalar_slots = []
    index_slots = []
    out_copy_slots = []
    out_kind = "tuple"
    user_arity = 0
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
            raw = node.args[0]
            if isinstance(raw, torch.fx.Node):
                out_kind = "single"
                values = [raw]
            elif isinstance(raw, tuple):
                out_kind = "tuple"
                values = list(raw)
            elif isinstance(raw, list):
                out_kind = "list"
                values = list(raw)
            else:
                return None
            user_arity = len(values)
            for idx, value in enumerate(values):
                if isinstance(value, torch.fx.Node) and value in ph_index:
                    bound = next(
                        (
                            v
                            for p_i, v in out_bindings
                            if p_i == ph_index[value]
                        ),
                        None,
                    )
                    if bound is not None:
                        values[idx] = bound
            for ph_i, bound_node in out_bindings:
                if bound_node in values:
                    slot = values.index(bound_node)
                else:
                    slot = len(values)
                    values.append(bound_node)
                out_copy_slots.append((ph_i, slot))
            if not all(
                isinstance(value, torch.fx.Node) and value.op == "call_function"
                for value in values
            ):
                return None
            node.args = (tuple(values),)
            for slot, value in enumerate(values):
                if value.target in _INDEX_RESULTS:
                    index_slots.append(slot)
                elif isinstance(_example(value), (torch.SymInt, torch.SymBool)):
                    scalar_slots.append(slot)
            continue
        else:
            return None
        if isinstance(example, torch.Tensor) or (
            isinstance(example, tuple)
            and all(isinstance(item, torch.Tensor) for item in example)
        ):
            node.meta["val"] = example
            node.meta["tensor_meta"] = example

    graph.lint()
    return (
        torch.fx.GraphModule(gm, graph),
        tuple(scalar_slots),
        tuple(index_slots),
        tuple(out_copy_slots),
        out_kind,
        user_arity,
    )


def restore_dynamic_tensor_results(
    compiled,
    scalar_slots,
    index_slots,
    out_copy_slots=(),
    out_kind="tuple",
    user_arity=None,
):
    """Rebuild public scalar leaves, .out buffers, and column-major index layout."""
    if (
        not (scalar_slots or index_slots or out_copy_slots)
        and out_kind == "tuple"
    ):
        return compiled

    out_ph_set = {ph_i for ph_i, _ in out_copy_slots}

    def invoke(*args):
        call_args = (
            tuple(
                arg.clone()
                if (i in out_ph_set and isinstance(arg, torch.Tensor))
                else arg
                for i, arg in enumerate(args)
            )
            if out_ph_set
            else args
        )
        raw_res = compiled(*call_args)
        results = (
            list(raw_res) if isinstance(raw_res, (tuple, list)) else [raw_res]
        )
        for slot in scalar_slots:
            if isinstance(results[slot], torch.Tensor):
                results[slot] = results[slot].item()
        for slot in index_slots:
            value = results[slot]
            stride = (1, 1 if value.shape == (1, 0) else value.shape[0])
            if value.stride() != stride:
                results[slot] = value.T.contiguous().as_strided(
                    value.shape, stride
                )
        index_slot_set = set(index_slots)
        for ph_i, slot in out_copy_slots:
            dest = args[ph_i]
            src = results[slot]
            if slot in index_slot_set:
                stride = (1, 1 if src.shape == (1, 0) else src.shape[0])
                dest.resize_(src.shape)
                if dest.stride() != stride:
                    dest.as_strided_(src.shape, stride)
            else:
                dest.resize_(src.shape)
            dest.copy_(src)
            results[slot] = dest
        trimmed = results[:user_arity] if user_arity is not None else results
        if out_kind == "single":
            return trimmed[0]
        if out_kind == "list":
            return list(trimmed)
        return tuple(trimmed)

    return invoke
