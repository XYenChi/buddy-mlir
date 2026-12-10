# ===- frontend.py -------------------------------------------------------------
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
# ===---------------------------------------------------------------------------
#
# This is the entry of the Buddy Compiler frontend.
#
# TODO[Low]: When integrating more frameworks, `frontend.py` acts as a unified
# entry and driver, separating out compilers/importers for various platforms
# (e.g. DynamoCompiler).
#
# ===---------------------------------------------------------------------------

import contextlib
import copy
import ctypes
import ctypes.util
import operator
import os
import platform
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch._dynamo as dynamo
from buddy_mlir import runtime as rt
from buddy_mlir.execution_engine import ExecutionEngine
from torch._functorch.aot_autograd import aot_module_simplified
from torch._subclasses.fake_tensor import (
    FakeTensor,
    FakeTensorMode,
    unset_fake_temporarily,
)
from torch.fx.experimental.proxy_tensor import make_fx

from .amp_decompositions import (
    amp_functional_graph,
    amp_output_strides,
    prepare_amp_graph,
    restore_amp_output_strides,
)
from .bce_out import compile_bce_out_fx
from .dynamic_tensor_results import (
    prepare_dynamic_tensor_results,
    restore_dynamic_tensor_results,
)
from .foreach_decompositions import prepare_pre_aot_foreach_graph
from .graph import DeviceType, Graph, NodeType, TensorDType
from .graph.operation import *
from .graph.source_meta import extract_source_meta
from .graph.transform import (
    RUNTIME_RNG_TRANSFORMS,
    maxpool2d_simplify,
    trace_insertion,
)
from .histogram_decompositions import prepare_histogram_assertions
from .legacy_decompositions import _compute_linear_combination_accumulating_out
from .linalg_decompositions import _linalg_check_errors, _narrow_tensor
from .ops import _cpu_random
from .ops.func import ops_registry as func_ops_registry
from .ops.linalg import ops_registry as linalg_ops_registry
from .ops.math import ops_registry as math_ops_registry
from .ops.tosa import ops_registry as tosa_ops_registry
from .optimizer_decompositions import prepare_optimizer_graph
from .torch_decompositions import default_decompositions
from .trace.config import TraceConfig as _TraceConfig

EXTERNAL_CALL_TRANSFORM_GROUPS = {
    "rng": tuple(RUNTIME_RNG_TRANSFORMS),
}

EXTERNAL_CALL_GROUP_LIBS = {
    "rng": "libbuddy_external_rng",
}


def _is_unsupported_get_attr(gm_node) -> bool:
    return gm_node.op == "get_attr" and "_tensor_constant" not in gm_node.name


def _ldexp_promoted_out(self, other, *, out):
    """Match ATen's fallback when the output dtype differs from the input."""
    power_base = (
        2.0
        if self.dtype == torch.float32
        or not (self.is_floating_point() or self.is_complex())
        else self.new_full((), 2.0)
    )
    power_dtype = torch.result_type(power_base, other)
    if power_dtype.is_complex:
        scale = torch.pow(power_base, other)
    else:
        work_dtype = (
            torch.float32
            if power_dtype in (torch.float16, torch.bfloat16)
            else power_dtype
        )
        scale = torch.exp2(other.to(work_dtype)).to(power_dtype)
    return torch.ops.aten.mul.out(self, scale, out=out)


_QUANTILE_FUNCTIONS = {
    fn
    for fn in (
        getattr(torch, "quantile", None),
        getattr(torch, "nanquantile", None),
    )
    if fn is not None
}
_QUANTILE_TENSOR_OVERLOADS = {
    op
    for op in (
        getattr(getattr(torch.ops.aten, "quantile", None), "default", None),
        getattr(getattr(torch.ops.aten, "quantile", None), "out", None),
        getattr(getattr(torch.ops.aten, "nanquantile", None), "default", None),
        getattr(getattr(torch.ops.aten, "nanquantile", None), "out", None),
    )
    if op is not None
}
_ASSERT_NONZERO_MESSAGE = (
    "Expected Tensor with single nonzero value, but got zero"
)
_QUANTILE_RANGE_MESSAGE = "quantile() q values must be in the range [0, 1]"


def _fx_example_value(value):
    if isinstance(value, torch.fx.Node):
        return value.meta.get("example_value", value.meta.get("val"))
    return value


def _quantile_q(node):
    if (
        node.op == "call_function"
        and (
            node.target in _QUANTILE_TENSOR_OVERLOADS
            or node.target in _QUANTILE_FUNCTIONS
        )
    ) or (
        node.op == "call_method"
        and node.target in {"quantile", "nanquantile"}
        and isinstance(_fx_example_value(node.args[0]), torch.Tensor)
    ):
        q = node.args[1] if len(node.args) > 1 else node.kwargs.get("q")
        example = _fx_example_value(q)
        if isinstance(example, torch.Tensor) and example.device.type == "cpu":
            # The eager CPU kernel skips the data-dependent check when AOT
            # traces with FakeTensors. An empty q is valid without a check.
            if not any(
                isinstance(dim, int) and dim == 0 for dim in example.shape
            ):
                return q
    return None


def _linalg_ldl_factor_ex_checked(
    self: torch.Tensor, *, hermitian: bool = False, check_errors: bool = False
):
    ld, piv, info = torch.ops.aten.linalg_ldl_factor_ex.default(
        self, hermitian=hermitian, check_errors=False
    )
    if check_errors:
        _linalg_check_errors(info, "linalg.ldl_factor_ex")
    return ld, piv, info


def _linalg_cholesky_ex_checked(
    self: torch.Tensor, *, upper: bool = False, check_errors: bool = False
):
    factor, info = torch.ops.aten.linalg_cholesky_ex.default(
        self, upper=upper, check_errors=False
    )
    if check_errors:
        _linalg_check_errors(info, "linalg.cholesky_ex")
    return factor, info


def _linalg_lu_factor_ex_checked(
    A: torch.Tensor, *, pivot: bool = True, check_errors: bool = False
):
    lu, piv, info = torch.ops.aten.linalg_lu_factor_ex.default(
        A, pivot=pivot, check_errors=False
    )
    if check_errors:
        _linalg_check_errors(info, "linalg.lu_factor_ex")
    return lu, piv, info


def _prepare_builtin_graph(gm):
    """Keep out and assertion contracts across AOT functionalization."""
    replacements = {}
    method_to_function = set()
    assertions = set()
    quantiles = set()
    assert_async_targets = {
        t
        for t in (
            getattr(torch, "_assert_async", None),
            getattr(torch.ops.aten, "_assert_async", None),
            getattr(
                getattr(torch.ops.aten, "_assert_async", None), "default", None
            ),
        )
        if t is not None
    }
    linear_comb_out = getattr(
        getattr(torch.ops.aten, "_compute_linear_combination", None),
        "out",
        None,
    )
    ldexp_out = getattr(getattr(torch.ops.aten, "ldexp", None), "out", None)
    narrow_targets = {
        t
        for t in (
            getattr(torch, "narrow", None),
            getattr(getattr(torch.ops.aten, "narrow", None), "Tensor", None),
        )
        if t is not None
    }
    ldl_ex_targets = {
        t
        for t in (
            getattr(torch.linalg, "ldl_factor_ex", None),
            getattr(
                getattr(torch.ops.aten, "linalg_ldl_factor_ex", None),
                "default",
                None,
            ),
        )
        if t is not None
    }
    chol_ex_targets = {
        t
        for t in (
            getattr(torch.linalg, "cholesky_ex", None),
            getattr(
                getattr(torch.ops.aten, "linalg_cholesky_ex", None),
                "default",
                None,
            ),
        )
        if t is not None
    }
    lu_ex_targets = {
        t
        for t in (
            getattr(torch.linalg, "lu_factor_ex", None),
            getattr(
                getattr(torch.ops.aten, "linalg_lu_factor_ex", None),
                "default",
                None,
            ),
        )
        if t is not None
    }
    for node in gm.graph.nodes:
        if _quantile_q(node) is not None:
            quantiles.add(node.name)
        if node.op == "call_method" and node.target == "narrow":
            start_arg = (
                node.args[2] if len(node.args) > 2 else node.kwargs.get("start")
            )
            if isinstance(_fx_example_value(start_arg), torch.Tensor):
                replacements[node.name] = _narrow_tensor
                method_to_function.add(node.name)
            continue
        if node.op != "call_function":
            continue
        if node.target in assert_async_targets:
            # The .msg overload is preserved by AOT tracing.
            assertions.add(node.name)
        elif linear_comb_out is not None and node.target is linear_comb_out:
            replacements[node.name] = (
                _compute_linear_combination_accumulating_out
            )
        elif ldexp_out is not None and node.target is ldexp_out:
            base = node.args[0] if node.args else node.kwargs.get("self")
            base_dtype = getattr(_fx_example_value(base), "dtype", None)
            out_dtype = getattr(
                _fx_example_value(node.kwargs.get("out")), "dtype", None
            )
            if (
                base_dtype is not None
                and out_dtype is not None
                and base_dtype != out_dtype
            ):
                replacements[node.name] = _ldexp_promoted_out
        elif node.target in narrow_targets:
            start_arg = (
                node.args[2] if len(node.args) > 2 else node.kwargs.get("start")
            )
            if isinstance(_fx_example_value(start_arg), torch.Tensor):
                replacements[node.name] = _narrow_tensor
        elif (
            node.target in ldl_ex_targets
            and node.kwargs.get("check_errors", False) is True
            and "LD" not in node.kwargs
            and "out" not in node.kwargs
        ):
            replacements[node.name] = _linalg_ldl_factor_ex_checked
        elif (
            node.target in chol_ex_targets
            and node.kwargs.get("check_errors", False) is True
            and "L" not in node.kwargs
            and "out" not in node.kwargs
        ):
            replacements[node.name] = _linalg_cholesky_ex_checked
        elif (
            node.target in lu_ex_targets
            and node.kwargs.get("check_errors", False) is True
            and "LU" not in node.kwargs
            and "out" not in node.kwargs
        ):
            replacements[node.name] = _linalg_lu_factor_ex_checked

    if not (replacements or assertions or quantiles):
        return gm
    graph = copy.deepcopy(gm.graph)
    aten = torch.ops.aten
    for node in list(graph.nodes):
        if node.name in replacements:
            if node.name in method_to_function:
                node.op = "call_function"
            node.target = replacements[node.name]
        if node.name in assertions:
            argument = node.args[0] if node.args else node.kwargs["self"]
            msg = (
                node.args[1]
                if len(node.args) > 1
                else node.kwargs.get("msg", _ASSERT_NONZERO_MESSAGE)
            )
            node.target = aten._assert_async.msg
            node.args = (argument, msg)
            node.kwargs = {}
        if node.name in quantiles:
            q = _quantile_q(node)
            with graph.inserting_before(node):
                lower = graph.call_function(aten.ge.Scalar, (q, 0))
                upper = graph.call_function(aten.le.Scalar, (q, 1))
                in_range = graph.call_function(
                    aten.bitwise_and.Tensor, (lower, upper)
                )
                condition = graph.call_function(aten.all.default, (in_range,))
                # The predicate can cross an AOT boundary after a preceding
                # write. Compile that segment with a shape-only bool example.
                condition.meta["example_value"] = _fx_example_value(
                    q
                ).new_empty((), dtype=torch.bool)
                graph.call_function(
                    aten._assert_async.msg, (condition, _QUANTILE_RANGE_MESSAGE)
                )
    return torch.fx.GraphModule(gm, graph)


_PYTHON_INPLACE_OPERATORS = {
    operator.iadd,
    operator.iand,
    operator.ifloordiv,
    operator.ilshift,
    operator.imatmul,
    operator.imod,
    operator.imul,
    operator.ior,
    operator.ipow,
    operator.irshift,
    operator.isub,
    operator.itruediv,
    operator.ixor,
    operator.setitem,
}


def _split_at_runtime_assertions(gm):
    """End the AOT call before a guard if preceding nodes can write inputs."""
    groups = {}
    partition = 0
    pending_mutation = False
    assert_async_msg = getattr(
        getattr(torch.ops.aten, "_assert_async", None), "msg", None
    )
    for node in gm.graph.nodes:
        if node.op not in {"call_function", "call_method", "call_module"}:
            continue
        if (
            assert_async_msg is not None
            and node.target is assert_async_msg
            and pending_mutation
        ):
            partition += 1
            pending_mutation = False
        schema = getattr(node.target, "_schema", None)
        pending_mutation |= (
            bool(schema and schema.is_mutable)
            or node.target in _PYTHON_INPLACE_OPERATORS
            or node.kwargs.get("out") is not None
            or (
                node.op == "call_method"
                and node.target.endswith("_")
                and not node.target.startswith("__")
            )
            or node.op == "call_module"
        )
        groups[node] = partition

    if partition == 0:
        return None
    from torch.fx.passes.split_module import split_module

    return split_module(gm, gm, groups.__getitem__, keep_original_order=True)


def _foreach_clone(self, *, memory_format=None):
    if not self:
        raise RuntimeError("_foreach_clone expects a nonempty tensor list")
    return [torch.clone(tensor, memory_format=memory_format) for tensor in self]


def _foreach_mm(self, mat2):
    if not self or len(self) != len(mat2):
        raise RuntimeError(
            "_foreach_mm expects equally sized nonempty tensor lists"
        )
    return [torch.mm(left, right) for left, right in zip(self, mat2)]


_PADDING_BACKWARD_LAYOUT_TARGETS = tuple(
    op
    for op in (
        getattr(
            getattr(torch.ops.aten, "reflection_pad2d_backward", None),
            "default",
            None,
        ),
        getattr(
            getattr(torch.ops.aten, "reflection_pad3d_backward", None),
            "default",
            None,
        ),
        getattr(
            getattr(torch.ops.aten, "replication_pad2d_backward", None),
            "default",
            None,
        ),
        getattr(
            getattr(torch.ops.aten, "replication_pad3d_backward", None),
            "default",
            None,
        ),
    )
    if op is not None
)


_SYM_METADATA_TARGETS = tuple(
    op
    for op in (
        getattr(getattr(torch.ops.aten, "sym_size", None), "int", None),
        getattr(getattr(torch.ops.aten, "sym_stride", None), "int", None),
        getattr(getattr(torch.ops.aten, "sym_numel", None), "default", None),
        getattr(
            getattr(torch.ops.aten, "sym_storage_offset", None),
            "default",
            None,
        ),
        getattr(
            getattr(torch.ops.aten, "sym_is_contiguous", None),
            "default",
            None,
        ),
    )
    if op is not None
)

_BUDDY_SYM_HANDLERS_INSTALLED = False


def _is_buddy_compiler_callable(obj) -> bool:
    return bool(
        getattr(obj, "_is_buddy_compiler_backend", False)
        or getattr(
            getattr(obj, "__self__", None), "_is_buddy_compiler_backend", False
        )
    )


def _is_buddy_compiler_tx(tx) -> bool:
    fn = getattr(getattr(tx, "output", None), "compiler_fn", None)
    seen = set()
    while fn is not None and id(fn) not in seen:
        seen.add(id(fn))
        if _is_buddy_compiler_callable(fn):
            return True
        for attr in ("compiler_fn", "backend", "__wrapped__"):
            nxt = getattr(fn, attr, None)
            if nxt is not None:
                fn = nxt
                break
        else:
            closure = getattr(fn, "__closure__", None) or ()
            found = None
            for cell in closure:
                try:
                    val = cell.cell_contents
                except ValueError:
                    continue
                if _is_buddy_compiler_callable(val):
                    return True
                if callable(val) and id(val) not in seen:
                    found = val
            fn = found
    return False


def _install_buddy_sym_metadata_handlers() -> None:
    global _BUDDY_SYM_HANDLERS_INSTALLED
    if _BUDDY_SYM_HANDLERS_INSTALLED or not _SYM_METADATA_TARGETS:
        return
    with contextlib.suppress(Exception):
        from torch._dynamo.guards import GuardBuilder, install_guard
        from torch._dynamo.source import TensorProperty, TensorPropertySource
        from torch._dynamo.utils import proxy_args_kwargs
        from torch._dynamo.variables.builder import (
            get_fake_value,
            set_example_value,
        )
        from torch._dynamo.variables.functions import UserFunctionVariable
        from torch._dynamo.variables.tensor import (
            SymNodeVariable,
            TensorVariable,
        )
        from torch._dynamo.variables.torch import TorchInGraphFunctionVariable

        handlers = TorchInGraphFunctionVariable._get_handlers()
        storage_offset_op = getattr(
            getattr(torch.ops.aten, "sym_storage_offset", None),
            "default",
            None,
        )

        def _is_tensor_vt(vt) -> bool:
            if hasattr(vt, "is_tensor"):
                return bool(vt.is_tensor())
            return isinstance(vt, TensorVariable)

        def _make_handler(op_overload, orig_handler):
            def _handler(self_, tx, *args, **kwargs):
                if (
                    not _is_buddy_compiler_tx(tx)
                    or not args
                    or not _is_tensor_vt(args[0])
                ):
                    return (
                        orig_handler(self_, tx, *args, **kwargs)
                        if orig_handler is not None
                        else None
                    )
                source = getattr(args[0], "source", None)
                if (
                    op_overload is storage_offset_op
                    and source is not None
                    and (
                        not hasattr(source, "subguards_allowed")
                        or source.subguards_allowed()
                    )
                ):
                    src = TensorPropertySource(
                        source, TensorProperty.STORAGE_OFFSET
                    )
                    install_guard(src.make_guard(GuardBuilder.EQUALS_MATCH))
                proxy = tx.output.create_proxy(
                    "call_function",
                    op_overload,
                    *proxy_args_kwargs(args, kwargs),
                )
                sym_num = get_fake_value(proxy.node, tx)
                tracer = tx.output.current_tracer
                if isinstance(
                    sym_num, (torch.SymInt, torch.SymFloat, torch.SymBool)
                ) and hasattr(tracer, "track_produced_symints"):
                    tracer.track_produced_symints(sym_num, proxy)
                set_example_value(proxy.node, sym_num)
                out = SymNodeVariable(proxy, sym_num)
                if hasattr(tracer, "record_proxyable_vt"):
                    tracer.record_proxyable_vt(out)
                return out

            return _handler

        for op_overload in _SYM_METADATA_TARGETS:
            handlers[op_overload] = _make_handler(
                op_overload, handlers.get(op_overload)
            )

        def _make_narrow_handler(orig_handler):
            def _narrow_handler(self_, tx, *args, **kwargs):
                start_vt = args[2] if len(args) > 2 else kwargs.get("start")
                if (
                    _is_buddy_compiler_tx(tx)
                    and args
                    and _is_tensor_vt(args[0])
                    and start_vt is not None
                    and _is_tensor_vt(start_vt)
                ):
                    return UserFunctionVariable(_narrow_tensor).call_function(
                        tx, list(args), kwargs
                    )
                return (
                    orig_handler(self_, tx, *args, **kwargs)
                    if orig_handler is not None
                    else None
                )

            return _narrow_handler

        for narrow_target in (
            getattr(torch, "narrow", None),
            getattr(getattr(torch.ops.aten, "narrow", None), "Tensor", None),
        ):
            if narrow_target is not None:
                handlers[narrow_target] = _make_narrow_handler(
                    handlers.get(narrow_target)
                )

        orig_call_method = TensorVariable.call_method

        def _buddy_tensor_call_method(self_, tx, name, args, kwargs):
            if name == "narrow" and _is_buddy_compiler_tx(tx):
                start_vt = args[1] if len(args) > 1 else kwargs.get("start")
                if start_vt is not None and _is_tensor_vt(start_vt):
                    return UserFunctionVariable(_narrow_tensor).call_function(
                        tx, [self_, *args], kwargs
                    )
            return orig_call_method(self_, tx, name, args, kwargs)

        TensorVariable.call_method = _buddy_tensor_call_method
        _BUDDY_SYM_HANDLERS_INSTALLED = True


class DynamoCompiler:
    """
    Dynamo Compiler is one of the frontends of Buddy Compiler.
    Dynamo Compiler acts as a custom compiler for the TorchDynamo framework,
    which converts an FX Graph into an equivalent Buddy Graph and MLIR module.

    Attributes:
        imported_graphs: The imported graphs.
        imported_params: The imported parameters from the model.
    """

    _is_buddy_compiler_backend = True

    def __init__(
        self,
        func_name: str = "forward",
        primary_registry: dict | None = None,
        aot_autograd_decomposition: dict | None = None,
        verbose=False,
        verbose_path: str | os.PathLike | None = None,
        enable_external_calls: bool = False,
        capture_scalar_outputs: bool = False,
        capture_dynamic_output_shape_ops: bool | None = None,
        trace: _TraceConfig | None = None,
    ) -> None:
        """
        Initializes the Dynamo Compiler.

        Args:
            func_name: The function name to be used.
            primary_registry (dict, optional): The primary operations registry.
            aot_autograd_decomposition (Optional[dict], optional):
            The ahead-of-time autograd decomposition dictionary.
            verbose (bool): Controls whether to print additional information for
                debugging purposes. The default value is False, indicating that
                no extra debug information will be printed.
            verbose_path (str | os.PathLike, optional): Redirect verbose output
                to this file instead of stdout.
            enable_external_calls (bool): Enable external function call support (for oneDNN, etc.)
            capture_scalar_outputs (bool): Enable scalar output capture in
                TorchDynamo to avoid graph breaks from scalar escapes.
            trace (TraceConfig, optional): Trace node metadata and output paths.
        Attributes:
            _func_name: The function name to be used.
            _aot_autograd_decomposition (Optional[dict], optional):
            The ahead-of-time autograd decomposition dictionary.
            _verbose: The option for the verbosity option of output.
            _imported_graphs: The buddy graphs from dynamo importer.
            _ops_registry (dict, optional): The buddy operations' lower func
            registry.
            _imported_params: The model params extract from torch.
            _ops_map: The torch aten ops map with buddy ops.

        """
        # Make custom dynamo compiler take effect.
        _install_buddy_sym_metadata_handlers()
        dynamo.reset()
        dynamo.config.capture_scalar_outputs = capture_scalar_outputs
        if capture_dynamic_output_shape_ops is not None:
            dynamo.config.capture_dynamic_output_shape_ops = (
                capture_dynamic_output_shape_ops
            )
        # Initialize the attributes.
        if primary_registry is None:
            primary_registry = {}
        self._func_name = func_name
        self._aot_autograd_decomposition = default_decompositions(
            aot_autograd_decomposition
        )
        foreach_clone = getattr(torch.ops.aten, "_foreach_clone", None)
        if foreach_clone is not None:
            self._aot_autograd_decomposition.setdefault(
                foreach_clone.default, _foreach_clone
            )
        foreach_mm = getattr(torch.ops.aten, "_foreach_mm", None)
        if foreach_mm is not None:
            self._aot_autograd_decomposition.setdefault(
                foreach_mm.default, _foreach_mm
            )
        self._verbose = verbose
        self._verbose_path = (
            Path(verbose_path) if verbose_path is not None else None
        )
        self._enable_external_calls = enable_external_calls
        self._imported_graphs = []
        self._ops_registry = {}
        self._imported_params = {}
        self._trace = trace
        self._model_config = type("Config", (), {"decode_with_cache": False})
        self._ops_registry.update(math_ops_registry)
        self._ops_registry.update(linalg_ops_registry)
        self._ops_registry.update(tosa_ops_registry)
        self._ops_registry.update(func_ops_registry)
        self._ops_registry.update(primary_registry)
        self._ops_map = {
            "output": OutputOp,
            "placeholder": PlaceholderOp,
            "_assert_async.default": RuntimeAssertOp,
            "_assert_async.msg": RuntimeAssertOp,
            "arange.start": ArangeOp,
            "arange.default": ArangeOp,
            "unsqueeze.default": UnsqueezeOp,
            "view.default": ViewOp,
            "_unsafe_view.default": ViewOp,
            "view.dtype": ViewDtypeOp,
            "ones.default": OnesOp,
            "new_ones.default": OnesOp,
            "full.default": FullOp,
            "new_full.default": FullOp,
            "embedding.default": EmbeddingOp,
            "masked_fill.Scalar": MaskedFillOp,
            "slice.Tensor": SliceOp,
            "expand.default": ExpandOp,
            "_to_copy.default": ToCopyOp,
            "rsub.Scalar": RsubOp,
            "pow.Tensor_Scalar": PowOp,
            "mean.dim": MeanOp,
            "rsqrt.default": RsqrtOp,
            "mul.Tensor": MulOp,
            "mul.Scalar": MulOp,
            "t.default": TOp,
            "mm.default": MatmulOp,
            "transpose.int": TransposeOp,
            "index.Tensor": IndexOp,
            "_philox_key_fold_in.default": PhiloxKeyFoldOp,
            "_philox_key_fold_in.Tensor": PhiloxKeyFoldTensorOp,
            "_philox_uniform.Tensor": PhiloxUniformOp,
            "_philox_uniform.Tensor_out": PhiloxUniformOp,
            "_philox_uniform.default": PhiloxUniformOp,
            "_philox_uniform.out": PhiloxUniformOp,
            "_philox_uniform_.default": PhiloxUniformOp,
            "_philox_uniform_.Tensor": PhiloxUniformOp,
            "_philox_normal.default": PhiloxNormalOp,
            "_philox_normal.out": PhiloxNormalOp,
            "_philox_normal_.default": PhiloxNormalOp,
            "_philox_randint.default": PhiloxRandintOp,
            "_philox_randint.out": PhiloxRandintOp,
            "_philox_randint_.default": PhiloxRandintOp,
            "linalg_polar.default": LinalgPolarOp,
            "linalg_matrix_sqrth.default": MatrixSqrthOp,
            "geqrf.default": GeqrfOp,
            "linalg_householder_product.default": LinalgHouseholderProductOp,
            "ormqr.default": OrmqrOp,
            "linalg_qr.default": LinalgQrOp,
            "linalg_ldl_factor_ex.default": LinalgLdlFactorExOp,
            "linalg_ldl_solve.default": LinalgLdlSolveOp,
            "linalg_eig.default": LinalgEigOp,
            "linalg_eigvals.default": LinalgEigOp,
            "_upsample_inter_area2d.default": InterArea2dOp,
            "_upsample_inter_area2d.vec": InterArea2dOp,
            "_upsample_inter_area2d.out": InterArea2dOp,
            "_philox_key_split.default": PhiloxKeySplitOp,
            "neg.default": NegOp,
            "_neg_view_copy.default": NegOp,
            "cat.default": CatOp,
            "bmm.default": BatchMatmulOp,
            "triangular_solve.default": TriangularSolveOp,
            "linalg_solve_triangular.default": LinalgSolveTriangularOp,
            "linalg_cholesky_ex.default": LinalgCholeskyExOp,
            "cholesky_solve.default": CholeskySolveOp,
            "cholesky_inverse.default": CholeskyInverseOp,
            "linalg_inv_ex.default": LinalgInvExOp,
            "linalg_lu.default": LinalgLuOp,
            "linalg_lu_factor_ex.default": LinalgLuFactorExOp,
            "linalg_lu_solve.default": LinalgLuSolveOp,
            "lu_unpack.default": LuUnpackOp,
            "div.default": DivOp,
            "div.Tensor": DivOp,
            "div.Tensor_mode": DivTensorModeOp,
            "_softmax.default": SoftmaxOp,
            "_log_softmax.default": LogSoftmaxOp,
            "clone.default": CloneOp,
            "silu.default": SiluOp,
            "add.Tensor": AddOp,
            "addcdiv.default": AddCDivOp,
            "addcmul.default": AddCMulOp,
            "addmm.default": AddMMOp,
            "addbmm.default": AddbmmOp,
            "addbmm_.default": AddbmmOp,
            "permute.default": PermuteOp,
            "convert_element_type.default": ConvertElementTypeOp,
            "fma.default": FmaOp,
            "sum.dim_IntList": SumDimOp,
            "tanh.default": TanhOp,
            "sub.Tensor": SubOp,
            "var_mean.correction": VarMeanOp,
            "amax.default": AmaxOp,
            "select.int": SelectOp,
            "exp.default": ExpOp,
            "erf.default": ErfOp,
            "getitem": GetItemOp,
            "convolution.default": Conv2dOp,
            "max_pool2d_with_indices.default": MaxPool2dWithIndicesOp,
            "max_pool2d_with_indices.out": MaxPool2dWithIndicesOp,
            "_low_memory_max_pool_with_offsets.default": LowMemoryMaxPoolWithOffsetsOp,
            "_low_memory_max_pool_offsets_to_indices.default": LowMemoryMaxPoolOffsetsToIndicesOp,
            "max_pool1d.default": MaxPool1dOp,
            "max_pool1d_with_indices.default": MaxPool1dOp,
            "max_pool1d_with_indices.out": MaxPool1dOp,
            "max_pool3d.default": MaxPool3dOp,
            "max_pool3d_with_indices.default": MaxPool3dOp,
            "max_pool3d_with_indices.out": MaxPool3dOp,
            "fractional_max_pool2d.default": FractionalMaxPool2dOp,
            "fractional_max_pool2d.output": FractionalMaxPool2dOp,
            "fractional_max_pool3d.default": FractionalMaxPool3dOp,
            "fractional_max_pool3d.output": FractionalMaxPool3dOp,
            "avg_pool1d.default": AvgPool1dOp,
            "avg_pool1d.out": AvgPool1dOp,
            "avg_pool3d.default": AvgPool3dOp,
            "avg_pool3d.out": AvgPool3dOp,
            "adaptive_max_pool1d.default": AdaptiveMaxPool1dOp,
            "adaptive_max_pool1d.out": AdaptiveMaxPool1dOp,
            "adaptive_max_pool2d.default": AdaptiveMaxPool2dOp,
            "adaptive_max_pool2d.out": AdaptiveMaxPool2dOp,
            "adaptive_max_pool3d.default": AdaptiveMaxPool3dOp,
            "adaptive_max_pool3d.out": AdaptiveMaxPool3dOp,
            "adaptive_avg_pool1d.default": AdaptiveAvgPool1dOp,
            "_adaptive_avg_pool2d.default": AdaptiveAvgPool2dOp,
            "_adaptive_avg_pool2d.out": AdaptiveAvgPool2dOp,
            "adaptive_avg_pool2d.out": AdaptiveAvgPool2dOp,
            "_adaptive_avg_pool3d.default": AdaptiveAvgPool3dOp,
            "_adaptive_avg_pool3d.out": AdaptiveAvgPool3dOp,
            "_low_memory_max_pool2d_with_offsets.default": MaxPool2dWithIndicesOp,
            "relu.default": ReluOp,
            "iota.default": IotaOp,
            "range_logspace.default": RangeLogspaceOp,
            "sigmoid.default": SigmoidOp,
            "glu.default": GluOp,
            "glu.out": GluOp,
            "gru.input": GruOp,
            "scalar_tensor.default": ScalarTensorOp,
            "where.self": WhereOp,
            "sqrt.default": SqrtOp,
            "abs.default": AbsOp,
            "log.default": LogOp,
            "ceil.default": CeilOp,
            "floor.default": FloorOp,
            "maximum.default": MaximumOp,
            "minimum.default": MinimumOp,
            "bitwise_not.default": BitwiseNotOp,
            "logical_not.default": LogicalNotOp,
            "clamp.default": ClampOp,
            "logical_and.default": LogicalAndOp,
            "logical_or.default": LogicalOrOp,
            "bitwise_or.Tensor": BitwiseOrOp,
            "bitwise_xor.Tensor": BitwiseXorOp,
            "bitwise_or.Scalar_Tensor": BitwiseOrOp,
            "bitwise_xor.Scalar_Tensor": BitwiseXorOp,
            "bitwise_left_shift.Tensor": BitwiseLeftShiftOp,
            "bitwise_left_shift.Tensor_Scalar": BitwiseLeftShiftOp,
            "bitwise_left_shift.Scalar_Tensor": BitwiseLeftShiftOp,
            "bitwise_right_shift.Tensor": BitwiseRightShiftOp,
            "bitwise_right_shift.Tensor_Scalar": BitwiseRightShiftOp,
            "bitwise_right_shift.Scalar_Tensor": BitwiseRightShiftOp,
            "__lshift__.Tensor": BitwiseLeftShiftOp,
            "__lshift__.Scalar": BitwiseLeftShiftOp,
            "__rshift__.Tensor": BitwiseRightShiftOp,
            "__rshift__.Scalar": BitwiseRightShiftOp,
            "amin.default": AminOp,
            "min.default": AminOp,
            "min.unary_out": AminOp,
            "avg_pool2d.default": AvgPool2dOp,
            "avg_pool2d.out": AvgPool2dOp,
            "logical_xor.default": LogicalXorOp,
            "prod.default": ProdOp,
            "prod.dim_int": ProdOp,
            "eq.Tensor": EqTensorOp,
            "ne.Tensor": NeTensorOp,
            "gt.Tensor": GtTensorOp,
            "ge.Tensor": GeTensorOp,
            "lt.Tensor": LtTensorOp,
            "le.Tensor": LeTensorOp,
            "log10.default": Log10Op,
            "log2.default": Log2Op,
            "log1p.default": Log1pOp,
            "expm1.default": Expm1Op,
            "exponential.default": ExponentialOp,
            "exponential.out": ExponentialOp,
            "exponential_.default": ExponentialOp,
            "constant_pad_nd.default": ConstantPadNdOp,
            "reciprocal.default": ReciprocalOp,
            "clamp_min.default": ClampMinOp,
            "clamp_max.default": ClampMaxOp,
            "randint.low": RandIntLowOp,
            "cos.default": CosOp,
            "sin.default": SinOp,
            "argmax.default": ArgMaxOp,
            "split.Tensor": SplitOp,
            "max.default": MaxOp,
            "gt.Scalar": GtOp,
            "_scaled_dot_product_flash_attention_for_cpu.default": ScaledDotProductFlashAttentionForCpuOp,
            "ge.Scalar": GeOp,
            "gcd.default": GcdOp,
            "gcd.out": GcdOp,
            "gcd_.default": GcdOp,
            "kthvalue.default": KthValueOp,
            "kthvalue.values": KthValueOp,
            "_unsafe_index.Tensor": UnsafeIndexOp,
            "eq.Scalar": EqualOp,
            "copy.default": CopyOp,
            "slice_scatter.default": SliceScatterOp,
            "bitwise_and.Tensor": BitwiseAndTensorOp,
            "bitwise_and.Scalar_Tensor": BitwiseAndTensorOp,
            "bitwise_or.Scalar_Tensor_out": BitwiseOrOp,
            "bitwise_xor.Scalar_Tensor_out": BitwiseXorOp,
            "bitwise_left_shift.Tensor_out": BitwiseLeftShiftOp,
            "bitwise_left_shift.Tensor_Scalar_out": BitwiseLeftShiftOp,
            "bitwise_left_shift.Scalar_Tensor_out": BitwiseLeftShiftOp,
            "bitwise_right_shift.Tensor_out": BitwiseRightShiftOp,
            "bitwise_right_shift.Tensor_Scalar_out": BitwiseRightShiftOp,
            "bitwise_right_shift.Scalar_Tensor_out": BitwiseRightShiftOp,
            "index_put.default": IndexPutOp,
            "fill_cache.default": FillCacheOp,
            "update_cache.default": UpdateCacheOp,
            "ne.Scalar": NeScalarOp,
            "cumsum.default": CumsumOp,
            "cumprod.default": CumProdOp,
            "sort.default": SortOp,
            "sort.stable": SortOp,
            "sort.values_stable": SortOp,
            "searchsorted.Tensor": SearchSortedOp,
            "searchsorted.Tensor_out": SearchSortedOp,
            "searchsorted.Scalar": SearchSortedOp,
            "searchsorted.Scalar_out": SearchSortedOp,
            "bucketize.Tensor": BucketizeOp,
            "_tensor_constant": TensorConstantOp,
            "lift_fresh_copy.default": LiftFreshCopyOp,
            "repeat.default": RepeatOp,
            "repeat_interleave.Tensor": RepeatInterleaveOp,
            "repeat_interleave.Tensor_out": RepeatInterleaveOp,
            "repeat_interleave.self_Tensor": RepeatInterleaveOp,
            "repeat_interleave.self_int": RepeatInterleaveOp,
            "as_strided.default": AsStridedOp,
            "as_strided_copy.default": AsStridedOp,
            "as_strided_copy.out": AsStridedOp,
            "as_strided_scatter.default": AsStridedScatterOp,
            "as_strided_scatter.out": AsStridedScatterOp,
            "scatter.src": ScatterSrcOp,
            "scatter.value": ScatterValueOp,
            "scatter.reduce": ScatterReduceOp,
            "scatter.value_reduce": ScatterReduceOp,
            "scatter.reduce_out": ScatterReduceOp,
            "scatter.value_reduce_out": ScatterReduceOp,
            "scatter_.reduce": ScatterReduceOp,
            "scatter_.value_reduce": ScatterReduceOp,
            "scatter_reduce.two": ScatterReduceOp,
            "scatter_reduce.two_out": ScatterReduceOp,
            "scatter_reduce_.two": ScatterReduceOp,
            "index_reduce.default": ScatterReduceOp,
            "index_reduce.out": ScatterReduceOp,
            "index_reduce_.default": ScatterReduceOp,
            "hash_tensor.default": HashTensorOp,
            "hash_tensor.out": HashTensorOp,
            "gather.default": GatherOp,
            "native_layer_norm.default": NativeLayerNormOp,
            "native_group_norm.default": NativeGroupNormOp,
            "native_batch_norm.default": NativeBatchNormLegitOp,
            "_native_batch_norm_legit.default": NativeBatchNormLegitOp,
            "_native_batch_norm_legit.no_stats": NativeBatchNormLegitNoStatsOp,
            "_native_batch_norm_legit_no_training.default": NativeBatchNormLegitNoTrainingOp,
            "native_dropout.default": NativeDropoutOp,
            "native_dropout.out": NativeDropoutOp,
            "_upsample_bilinear2d_aa.default": UpsampleAntialias2dOp,
            "_upsample_bilinear2d_aa.vec": UpsampleAntialias2dOp,
            "_upsample_bilinear2d_aa.out": UpsampleAntialias2dOp,
            "_upsample_bicubic2d_aa.default": UpsampleAntialias2dOp,
            "_upsample_bicubic2d_aa.vec": UpsampleAntialias2dOp,
            "_upsample_bicubic2d_aa.out": UpsampleAntialias2dOp,
            "_upsample_lanczos2d_aa.default": UpsampleAntialias2dOp,
            "_upsample_lanczos2d_aa.vec": UpsampleAntialias2dOp,
            "_upsample_lanczos2d_aa.out": UpsampleAntialias2dOp,
            "_upsample_bilinear2d_aa_backward.default": UpsampleAntialias2dBackwardOp,
            "_upsample_bilinear2d_aa_backward.grad_input": UpsampleAntialias2dBackwardOp,
            "_upsample_bicubic2d_aa_backward.default": UpsampleAntialias2dBackwardOp,
            "_upsample_bicubic2d_aa_backward.grad_input": UpsampleAntialias2dBackwardOp,
            "_upsample_lanczos2d_aa_backward.default": UpsampleAntialias2dBackwardOp,
            "_upsample_lanczos2d_aa_backward.grad_input": UpsampleAntialias2dBackwardOp,
            "upsample_bilinear2d.vec": UpsampleBilinear2dVecOp,
            "upsample_bilinear2d.vec_out": UpsampleBilinear2dVecOp,
            "upsample_nearest2d.vec": UpsampleNearest2dVecOp,
            "upsample_nearest2d.vec_out": UpsampleNearest2dVecOp,
            "upsample_trilinear3d.default": UpsampleTrilinear3dOp,
            "upsample_trilinear3d.out": UpsampleTrilinear3dOp,
            "upsample_nearest1d_backward.default": UpsampleNearestBackwardOp,
            "upsample_nearest1d_backward.grad_input": UpsampleNearestBackwardOp,
            "upsample_nearest2d_backward.default": UpsampleNearestBackwardOp,
            "upsample_nearest2d_backward.grad_input": UpsampleNearestBackwardOp,
            "upsample_nearest3d_backward.default": UpsampleNearestBackwardOp,
            "upsample_nearest3d_backward.grad_input": UpsampleNearestBackwardOp,
            "_upsample_nearest_exact1d_backward.default": UpsampleNearestBackwardOp,
            "_upsample_nearest_exact1d_backward.grad_input": UpsampleNearestBackwardOp,
            "_upsample_nearest_exact2d_backward.default": UpsampleNearestBackwardOp,
            "_upsample_nearest_exact2d_backward.grad_input": UpsampleNearestBackwardOp,
            "_upsample_nearest_exact3d_backward.default": UpsampleNearestBackwardOp,
            "_upsample_nearest_exact3d_backward.grad_input": UpsampleNearestBackwardOp,
            "upsample_linear1d_backward.default": UpsampleInterpolatedBackwardOp,
            "upsample_linear1d_backward.grad_input": UpsampleInterpolatedBackwardOp,
            "upsample_bilinear2d_backward.default": UpsampleInterpolatedBackwardOp,
            "upsample_bilinear2d_backward.grad_input": UpsampleInterpolatedBackwardOp,
            "upsample_bicubic2d_backward.default": UpsampleInterpolatedBackwardOp,
            "upsample_bicubic2d_backward.grad_input": UpsampleInterpolatedBackwardOp,
            "upsample_trilinear3d_backward.default": UpsampleInterpolatedBackwardOp,
            "upsample_trilinear3d_backward.grad_input": UpsampleInterpolatedBackwardOp,
            "grid_sampler_2d.default": GridSampler2dOp,
            "grid_sampler_2d.out": GridSampler2dOp,
            "grid_sampler_3d.default": GridSampler3dOp,
            "grid_sampler_3d.out": GridSampler3dOp,
            "grid_sampler_2d_backward.default": GridSampler2dBackwardOp,
            "grid_sampler_2d_backward.out": GridSampler2dBackwardOp,
            "grid_sampler_3d_backward.default": GridSampler3dBackwardOp,
            "grid_sampler_3d_backward.out": GridSampler3dBackwardOp,
            "col2im.default": Col2imOp,
            "sym_size.int": SymSizeOp,
            "sym_stride.int": SymStrideOp,
            "sym_numel.default": SymNumelOp,
            "sym_storage_offset.default": SymStorageOffsetOp,
            "sym_is_contiguous.default": SymIsContiguousOp,
            "gelu.default": GeluOp,
            "flip.default": FlipOp,
            "leaky_relu.default": LeakyReluOp,
            "hardtanh.default": HardtanhOp,
            "elu.default": EluOp,
            "sign.default": SignOp,
            "signbit.default": SignbitOp,
            "signbit.out": SignbitOp,
            "round.default": RoundOp,
            "trunc.default": TruncOp,
            "sinh.default": SinhOp,
            "cosh.default": CoshOp,
            "tan.default": TanOp,
            "exp2.default": Exp2Op,
            "zeros.default": ZerosOp,
            "new_zeros.default": ZerosOp,
            "zero.default": ZerosLikeOp,
            "zeros_like.default": ZerosLikeOp,
            "ones_like.default": OnesLikeOp,
            "full_like.default": FullLikeOp,
            "all.default": AllOp,
            "all.dim": AllOp,
            "any.default": AnyOp,
            "any.dim": AnyOp,
            "isinf.default": IsInfOp,
            "isnan.default": IsNanOp,
            "floor_divide.default": FloorDivideOp,
            "fmod.Tensor": FmodOp,
            "fmod.Scalar": FmodOp,
            "remainder.Tensor": RemainderOp,
            "remainder.Scalar": RemainderOp,
            "remainder.Scalar_Tensor": RemainderOp,
            "remainder.Scalar_Tensor_out": RemainderOp,
            "pow.Tensor_Tensor": PowTensorTensorOp,
            "softplus.default": SoftplusOp,
            "hardswish.default": HardswishOp,
            "tile.default": TileOp,
            "stack.default": StackOp,
            "_stack.default": StackOp,
            "lerp.Tensor": LerpOp,
            "lerp.Scalar": LerpOp,
            "clamp.Tensor": ClampTensorOp,
            "le.Scalar": LeScalarOp,
            "lt.Scalar": LtScalarOp,
            "index_select.default": IndexSelectOp,
            "scatter_add.default": ScatterAddOp,
            "arange.start_step": ArangeStartStepOp,
            "range.default": RangeOp,
            "range.step": RangeOp,
            "min.dim": MinDimOp,
            "min.dim_min": MinDimOp,
            "argmin.default": ArgMinOp,
            "squeeze.default": SqueezeOp,
            "squeeze.dim": SqueezeDimOp,
            "squeeze.dims": SqueezeDimsOp,
            "unfold.default": UnfoldOp,
            "uniform.default": UniformOp,
            "uniform.out": UniformOp,
            "uniform_.default": UniformOp,
            "cauchy.default": CauchyOp,
            "cauchy.out": CauchyOp,
            "cauchy_.default": CauchyOp,
            "bernoulli.Tensor": BernoulliOp,
            "bernoulli.Tensor_out": BernoulliOp,
            "bernoulli.default": BernoulliOp,
            "bernoulli.out": BernoulliOp,
            "bernoulli.p": BernoulliOp,
            "bernoulli.float_out": BernoulliOp,
            "bernoulli_.Tensor": BernoulliOp,
            "bernoulli_.float": BernoulliOp,
            "_standard_gamma.default": StandardGammaOp,
            "_standard_gamma.out": StandardGammaOp,
            "_sample_dirichlet.default": SampleDirichletOp,
            "_sample_dirichlet.out": SampleDirichletOp,
            "binomial.default": BinomialOp,
            "binomial.out": BinomialOp,
            "topk.default": TopkOp,
            "moe_experts.default": MoEExpertsOp,
            "unbind.int": UnbindOp,
            # Batched matrix operations
            "baddbmm.default": BaddbmmOp,
            # Special math functions
            "ldexp.Tensor": LdexpOp,
            "ldexp.out": LdexpOp,
            "ldexp_.default": LdexpOp,
            "lgamma.default": LgammaOp,
            "digamma.default": DigammaOp,
            "logcumsumexp.default": LogCumsumExpOp,
            "_logcumsumexp.default": LogCumsumExpOp,
            "logcumsumexp.out": LogCumsumExpOp,
            "frexp.Tensor": FrexpOp,
            "frexp.Tensor_out": FrexpOp,
            "histogram_linspace.default": HistogramLinspaceOp,
            "histc.default": HistcOp,
            "histc.out": HistcOp,
            "igamma.default": IgammaOp,
            "igamma.out": IgammaOp,
            "igamma_.default": IgammaOp,
            "igammac.default": IgammacOp,
            "igammac.out": IgammacOp,
            "igammac_.default": IgammacOp,
            "median.default": MedianOp,
            "median.dim": MedianOp,
            "median.dim_values": MedianOp,
            "median.out": MedianOp,
            "nanmedian.default": NanMedianOp,
            "nanmedian.dim": NanMedianOp,
            "nanmedian.dim_values": NanMedianOp,
            "nanmedian.out": NanMedianOp,
            "mode.default": ModeOp,
            "mode.values": ModeOp,
            "new_empty_strided.default": NewEmptyStridedOp,
            "nonzero_static.default": NonzeroStaticOp,
            "min.other": MinimumOp,
            "min.out": MinimumOp,
            "i0.default": I0Op,
            "erfc.default": ErfcOp,
            "erfinv.default": ErfinvOp,
            "special_entr.default": SpecialEntrOp,
            "special_entr.out": SpecialEntrOp,
            "special_i0e.default": SpecialI0eOp,
            "special_i0e.out": SpecialI0eOp,
            "special_i1.default": SpecialI1Op,
            "special_i1.out": SpecialI1Op,
            "special_i1e.default": SpecialI1eOp,
            "special_i1e.out": SpecialI1eOp,
            "special_modified_bessel_i0.default": I0Op,
            "special_modified_bessel_i0.out": I0Op,
            "special_modified_bessel_i1.default": SpecialI1Op,
            "special_modified_bessel_i1.out": SpecialI1Op,
            "special_erfcx.default": SpecialErfcxOp,
            "special_erfcx.out": SpecialErfcxOp,
            "special_ndtr.default": SpecialNdtrOp,
            "special_ndtr.out": SpecialNdtrOp,
            "special_log_ndtr.default": SpecialLogNdtrOp,
            "special_log_ndtr.out": SpecialLogNdtrOp,
            "special_ndtri.default": SpecialNdtriOp,
            "special_ndtri.out": SpecialNdtriOp,
            "special_spherical_bessel_j0.default": SpecialSphericalBesselJ0Op,
            "special_spherical_bessel_j0.out": SpecialSphericalBesselJ0Op,
            "special_shifted_chebyshev_polynomial_t.default": SpecialShiftedChebyshevPolynomialTOp,
            "special_shifted_chebyshev_polynomial_t.out": SpecialShiftedChebyshevPolynomialTOp,
            "special_shifted_chebyshev_polynomial_t.n_scalar": SpecialShiftedChebyshevPolynomialTOp,
            "special_shifted_chebyshev_polynomial_t.n_scalar_out": SpecialShiftedChebyshevPolynomialTOp,
            "special_shifted_chebyshev_polynomial_t.x_scalar": SpecialShiftedChebyshevPolynomialTOp,
            "special_shifted_chebyshev_polynomial_t.x_scalar_out": SpecialShiftedChebyshevPolynomialTOp,
            "special_shifted_chebyshev_polynomial_u.default": SpecialShiftedChebyshevPolynomialUOp,
            "special_shifted_chebyshev_polynomial_u.out": SpecialShiftedChebyshevPolynomialUOp,
            "special_shifted_chebyshev_polynomial_u.n_scalar": SpecialShiftedChebyshevPolynomialUOp,
            "special_shifted_chebyshev_polynomial_u.n_scalar_out": SpecialShiftedChebyshevPolynomialUOp,
            "special_shifted_chebyshev_polynomial_u.x_scalar": SpecialShiftedChebyshevPolynomialUOp,
            "special_shifted_chebyshev_polynomial_u.x_scalar_out": SpecialShiftedChebyshevPolynomialUOp,
            "special_shifted_chebyshev_polynomial_v.default": SpecialShiftedChebyshevPolynomialVOp,
            "special_shifted_chebyshev_polynomial_v.out": SpecialShiftedChebyshevPolynomialVOp,
            "special_shifted_chebyshev_polynomial_v.n_scalar": SpecialShiftedChebyshevPolynomialVOp,
            "special_shifted_chebyshev_polynomial_v.n_scalar_out": SpecialShiftedChebyshevPolynomialVOp,
            "special_shifted_chebyshev_polynomial_v.x_scalar": SpecialShiftedChebyshevPolynomialVOp,
            "special_shifted_chebyshev_polynomial_v.x_scalar_out": SpecialShiftedChebyshevPolynomialVOp,
            "special_shifted_chebyshev_polynomial_w.default": SpecialShiftedChebyshevPolynomialWOp,
            "special_shifted_chebyshev_polynomial_w.out": SpecialShiftedChebyshevPolynomialWOp,
            "special_shifted_chebyshev_polynomial_w.n_scalar": SpecialShiftedChebyshevPolynomialWOp,
            "special_shifted_chebyshev_polynomial_w.n_scalar_out": SpecialShiftedChebyshevPolynomialWOp,
            "special_shifted_chebyshev_polynomial_w.x_scalar": SpecialShiftedChebyshevPolynomialWOp,
            "special_shifted_chebyshev_polynomial_w.x_scalar_out": SpecialShiftedChebyshevPolynomialWOp,
            "special_modified_bessel_k0.default": SpecialModifiedBesselK0Op,
            "special_modified_bessel_k0.out": SpecialModifiedBesselK0Op,
            "special_modified_bessel_k1.default": SpecialModifiedBesselK1Op,
            "special_modified_bessel_k1.out": SpecialModifiedBesselK1Op,
            "special_scaled_modified_bessel_k0.default": SpecialScaledModifiedBesselK0Op,
            "special_scaled_modified_bessel_k0.out": SpecialScaledModifiedBesselK0Op,
            "special_scaled_modified_bessel_k1.default": SpecialScaledModifiedBesselK1Op,
            "special_scaled_modified_bessel_k1.out": SpecialScaledModifiedBesselK1Op,
            "special_zeta.default": SpecialZetaOp,
            "special_zeta.out": SpecialZetaOp,
            "special_zeta.self_scalar": SpecialZetaOp,
            "special_zeta.other_scalar": SpecialZetaOp,
            "special_zeta.self_scalar_out": SpecialZetaOp,
            "special_zeta.other_scalar_out": SpecialZetaOp,
            "special_legendre_polynomial_p.default": SpecialLegendrePolynomialPOp,
            "special_legendre_polynomial_p.out": SpecialLegendrePolynomialPOp,
            "special_legendre_polynomial_p.n_scalar": SpecialLegendrePolynomialPOp,
            "special_legendre_polynomial_p.n_scalar_out": SpecialLegendrePolynomialPOp,
            "special_legendre_polynomial_p.x_scalar": SpecialLegendrePolynomialPOp,
            "special_legendre_polynomial_p.x_scalar_out": SpecialLegendrePolynomialPOp,
            "special_chebyshev_polynomial_t.default": SpecialChebyshevPolynomialTOp,
            "special_chebyshev_polynomial_t.out": SpecialChebyshevPolynomialTOp,
            "special_chebyshev_polynomial_t.n_scalar": SpecialChebyshevPolynomialTOp,
            "special_chebyshev_polynomial_t.n_scalar_out": SpecialChebyshevPolynomialTOp,
            "special_chebyshev_polynomial_t.x_scalar": SpecialChebyshevPolynomialTOp,
            "special_chebyshev_polynomial_t.x_scalar_out": SpecialChebyshevPolynomialTOp,
            "special_chebyshev_polynomial_u.default": SpecialChebyshevPolynomialUOp,
            "special_chebyshev_polynomial_u.out": SpecialChebyshevPolynomialUOp,
            "special_chebyshev_polynomial_u.n_scalar": SpecialChebyshevPolynomialUOp,
            "special_chebyshev_polynomial_u.n_scalar_out": SpecialChebyshevPolynomialUOp,
            "special_chebyshev_polynomial_u.x_scalar": SpecialChebyshevPolynomialUOp,
            "special_chebyshev_polynomial_u.x_scalar_out": SpecialChebyshevPolynomialUOp,
            "special_chebyshev_polynomial_v.default": SpecialChebyshevPolynomialVOp,
            "special_chebyshev_polynomial_v.out": SpecialChebyshevPolynomialVOp,
            "special_chebyshev_polynomial_v.n_scalar": SpecialChebyshevPolynomialVOp,
            "special_chebyshev_polynomial_v.n_scalar_out": SpecialChebyshevPolynomialVOp,
            "special_chebyshev_polynomial_v.x_scalar": SpecialChebyshevPolynomialVOp,
            "special_chebyshev_polynomial_v.x_scalar_out": SpecialChebyshevPolynomialVOp,
            "special_chebyshev_polynomial_w.default": SpecialChebyshevPolynomialWOp,
            "special_chebyshev_polynomial_w.out": SpecialChebyshevPolynomialWOp,
            "special_chebyshev_polynomial_w.n_scalar": SpecialChebyshevPolynomialWOp,
            "special_chebyshev_polynomial_w.n_scalar_out": SpecialChebyshevPolynomialWOp,
            "special_chebyshev_polynomial_w.x_scalar": SpecialChebyshevPolynomialWOp,
            "special_chebyshev_polynomial_w.x_scalar_out": SpecialChebyshevPolynomialWOp,
            "special_hermite_polynomial_h.default": SpecialHermitePolynomialHOp,
            "special_hermite_polynomial_h.out": SpecialHermitePolynomialHOp,
            "special_hermite_polynomial_h.n_scalar": SpecialHermitePolynomialHOp,
            "special_hermite_polynomial_h.n_scalar_out": SpecialHermitePolynomialHOp,
            "special_hermite_polynomial_h.x_scalar": SpecialHermitePolynomialHOp,
            "special_hermite_polynomial_h.x_scalar_out": SpecialHermitePolynomialHOp,
            "special_hermite_polynomial_he.default": SpecialHermitePolynomialHeOp,
            "special_hermite_polynomial_he.out": SpecialHermitePolynomialHeOp,
            "special_hermite_polynomial_he.n_scalar": SpecialHermitePolynomialHeOp,
            "special_hermite_polynomial_he.n_scalar_out": SpecialHermitePolynomialHeOp,
            "special_hermite_polynomial_he.x_scalar": SpecialHermitePolynomialHeOp,
            "special_hermite_polynomial_he.x_scalar_out": SpecialHermitePolynomialHeOp,
            "special_laguerre_polynomial_l.default": SpecialLaguerrePolynomialLOp,
            "special_laguerre_polynomial_l.out": SpecialLaguerrePolynomialLOp,
            "special_laguerre_polynomial_l.n_scalar": SpecialLaguerrePolynomialLOp,
            "special_laguerre_polynomial_l.n_scalar_out": SpecialLaguerrePolynomialLOp,
            "special_laguerre_polynomial_l.x_scalar": SpecialLaguerrePolynomialLOp,
            "special_laguerre_polynomial_l.x_scalar_out": SpecialLaguerrePolynomialLOp,
            "special_airy_ai.default": SpecialAiryAiOp,
            "special_airy_ai.out": SpecialAiryAiOp,
            "special_bessel_j0.default": SpecialBesselJ0Op,
            "special_bessel_j0.out": SpecialBesselJ0Op,
            "special_bessel_j1.default": SpecialBesselJ1Op,
            "special_bessel_j1.out": SpecialBesselJ1Op,
            "special_bessel_y0.default": SpecialBesselY0Op,
            "special_bessel_y0.out": SpecialBesselY0Op,
            "special_bessel_y1.default": SpecialBesselY1Op,
            "special_bessel_y1.out": SpecialBesselY1Op,
            # Cumulative operations
            "cummax.default": CummaxOp,
            "cummin.default": CumminOp,
            # Tensor clamp operations
            "clamp_min.Tensor": ClampMinTensorOp,
            "clamp_max.Tensor": ClampMaxTensorOp,
            # Additional elementwise operations
            "hypot.default": HypotOp,
            "copysign.Tensor": CopysignOp,
            "copysign.Scalar": CopysignOp,
            "copysign.Scalar_out": CopysignOp,
            "copysign_.Scalar": CopysignOp,
            "nextafter.default": NextafterOp,
            "masked_scatter.default": MaskedScatterOp,
            "rev.default": RevOp,
            # Scalar arithmetic operations
            "add.Scalar": AddScalarOp,
            "sub.Scalar": SubScalarOp,
            "div.Scalar": DivScalarOp,
            "div.Scalar_mode": DivScalarModeOp,
            "pow.Scalar": PowScalarOp,
            # Reduction operations
            "mean.default": MeanDefaultOp,
            "var.correction": VarCorrectionOp,
            "var.dim": VarDimOp,
            "any.dims": AnyDimsOp,
            # Trigonometric functions
            "acos.default": AcosOp,
            "asin.default": AsinOp,
            "atan.default": AtanOp,
            "atan2.default": Atan2Op,
            "acosh.default": AcoshOp,
            "asinh.default": AsinhOp,
            "atanh.default": AtanhOp,
            # Other operations
            "fill.Scalar": FillScalarOp,
            "diagonal.default": DiagonalOp,
            "diagonal_scatter.default": DiagonalScatterOp,
            "diagonal_scatter.out": DiagonalScatterOp,
            "alias.default": AliasOp,
            "detach.default": AliasOp,
            "empty.memory_format": EmptyOp,
            "rand.default": RandOp,
            "rand_like.default": RandLikeOp,
            "randint_like.default": RandintLikeOp,
            "randint_like.out": RandintLikeOp,
            "randint_like.Tensor": RandintLikeOp,
            "randint_like.Tensor_out": RandintLikeOp,
            "randint_like.low_dtype": RandintLikeOp,
            "randint_like.low_dtype_out": RandintLikeOp,
            "randn.default": RandnOp,
            "randn_like.default": RandnLikeOp,
            "normal.Tensor_float": NormalOp,
            "normal.Tensor_float_out": NormalOp,
            "normal.float_Tensor": NormalOp,
            "normal.float_Tensor_out": NormalOp,
            "normal.Tensor_Tensor": NormalOp,
            "normal.Tensor_Tensor_out": NormalOp,
            "normal.float_float": NormalOp,
            "normal.float_float_out": NormalOp,
            "normal.out": NormalOp,
            "normal_.default": NormalOp,
            "normal_functional.default": NormalOp,
            "poisson.default": PoissonOp,
            "poisson.out": PoissonOp,
            "multinomial.default": MultinomialOp,
            "multinomial.out": MultinomialOp,
            "log_normal.default": LogNormalOp,
            "log_normal.out": LogNormalOp,
            "log_normal_.default": LogNormalOp,
            "rrelu_with_noise.default": RreluWithNoiseOp,
            "rrelu_with_noise.out": RreluWithNoiseOp,
            "rrelu_with_noise_.default": RreluWithNoiseOp,
            "rrelu_with_noise_functional.default": RreluWithNoiseOp,
            "geometric.default": GeometricOp,
            "geometric.out": GeometricOp,
            "geometric_.default": GeometricOp,
            "select_scatter.default": SelectScatterOp,
            "select_scatter.out": SelectScatterOp,
            "split_with_sizes.default": SplitWithSizesOp,
            "max.dim": MaxDimOp,
            "nonzero.default": NonzeroOp,
            "nonzero.out": NonzeroOp,
            "argwhere.default": NonzeroOp,
            "masked_select.default": MaskedSelectOp,
            "masked_select.out": MaskedSelectOp,
            "_unique.default": UniqueOp,
            "_unique.out": UniqueOp,
            "_unique2.default": UniqueOp,
            "_unique2.out": UniqueOp,
            "unique_dim.default": UniqueOp,
            "unique_dim.out": UniqueOp,
            "unique_consecutive.default": UniqueOp,
            "unique_consecutive.out": UniqueOp,
            # Standard deviation operations
            "std.default": StdDefaultOp,
            "std.dim": StdDimOp,
            "std.correction": StdCorrectionOp,
            # Additional reduction operations
            "sum.default": SumDefaultOp,
            "all.dims": AllDimsOp,
            "var.default": VarDefaultOp,
            # Norm operations
            "norm.Scalar": NormScalarOp,
            "norm.ScalarOpt_dim": NormScalarOptDimOp,
            # Backward operations (Gradient Computation)
            "_adaptive_avg_pool2d_backward.default": AdaptiveAvgPool2dBackwardOp,
            "_adaptive_avg_pool2d_backward.out": AdaptiveAvgPool2dBackwardOp,
            "_adaptive_avg_pool3d_backward.default": AdaptiveAvgPool3dBackwardOp,
            "_adaptive_avg_pool3d_backward.out": AdaptiveAvgPool3dBackwardOp,
            "avg_pool2d_backward.default": AvgPool2dBackwardOp,
            "avg_pool2d_backward.grad_input": AvgPool2dBackwardOp,
            "avg_pool3d_backward.default": AvgPool3dBackwardOp,
            "avg_pool3d_backward.grad_input": AvgPool3dBackwardOp,
            "adaptive_max_pool2d_backward.default": IndexedMaxPoolBackwardOp,
            "adaptive_max_pool2d_backward.grad_input": IndexedMaxPoolBackwardOp,
            "adaptive_max_pool3d_backward.default": IndexedMaxPoolBackwardOp,
            "adaptive_max_pool3d_backward.grad_input": IndexedMaxPoolBackwardOp,
            "fractional_max_pool2d_backward.default": IndexedMaxPoolBackwardOp,
            "fractional_max_pool2d_backward.grad_input": IndexedMaxPoolBackwardOp,
            "fractional_max_pool3d_backward.default": IndexedMaxPoolBackwardOp,
            "fractional_max_pool3d_backward.grad_input": IndexedMaxPoolBackwardOp,
            "convolution_backward.default": ConvolutionBackwardOp,
            "convolution_backward.out": ConvolutionBackwardOp,
            "embedding_dense_backward.default": EmbeddingDenseBackwardOp,
            "max_pool2d_with_indices_backward.default": MaxPool2dWithIndicesBackwardOp,
            "max_pool2d_with_indices_backward.grad_input": MaxPool2dWithIndicesBackwardOp,
            "max_pool3d_with_indices_backward.default": IndexedMaxPoolBackwardOp,
            "max_pool3d_with_indices_backward.grad_input": IndexedMaxPoolBackwardOp,
            "native_group_norm_backward.default": NativeGroupNormBackwardOp,
            "native_layer_norm_backward.default": NativeLayerNormBackwardOp,
            # Bitwise scalar operations
            "bitwise_and.Scalar": BitwiseAndScalarOp,
            "bitwise_or.Scalar": BitwiseOrScalarOp,
            "bitwise_xor.Scalar": BitwiseXorScalarOp,
            "bitwise_and.Scalar_Tensor_out": BitwiseAndTensorOp,
            "bitwise_and_.Tensor": BitwiseAndTensorOp,
            "bitwise_and_.Scalar": BitwiseAndScalarOp,
            "bitwise_or_.Tensor": BitwiseOrOp,
            "bitwise_or_.Scalar": BitwiseOrScalarOp,
            "bitwise_xor_.Tensor": BitwiseXorOp,
            "bitwise_xor_.Scalar": BitwiseXorScalarOp,
            "bitwise_left_shift_.Tensor": BitwiseLeftShiftOp,
            "bitwise_left_shift_.Tensor_Scalar": BitwiseLeftShiftOp,
            "bitwise_right_shift_.Tensor": BitwiseRightShiftOp,
            "bitwise_right_shift_.Tensor_Scalar": BitwiseRightShiftOp,
            # Padding operations
            "reflection_pad1d.default": ReflectionPad1dOp,
            "reflection_pad1d.out": ReflectionPad1dOp,
            "reflection_pad2d.default": ReflectionPad2dOp,
            "reflection_pad2d.out": ReflectionPad2dOp,
            "reflection_pad3d.default": ReflectionPad3dOp,
            "reflection_pad3d.out": ReflectionPad3dOp,
            "replication_pad2d.default": ReplicationPad2dOp,
            "replication_pad2d.out": ReplicationPad2dOp,
            "replication_pad3d.default": ReplicationPad3dOp,
            "replication_pad3d.out": ReplicationPad3dOp,
            "reflection_pad1d_backward.default": PaddingBackwardOp,
            "reflection_pad1d_backward.grad_input": PaddingBackwardOp,
            "reflection_pad2d_backward.default": PaddingBackwardOp,
            "reflection_pad2d_backward.grad_input": PaddingBackwardOp,
            "reflection_pad3d_backward.default": PaddingBackwardOp,
            "reflection_pad3d_backward.grad_input": PaddingBackwardOp,
            "replication_pad1d_backward.default": PaddingBackwardOp,
            "replication_pad1d_backward.grad_input": PaddingBackwardOp,
            "replication_pad2d_backward.default": PaddingBackwardOp,
            "replication_pad2d_backward.grad_input": PaddingBackwardOp,
            "replication_pad3d_backward.default": PaddingBackwardOp,
            "replication_pad3d_backward.grad_input": PaddingBackwardOp,
            # Other missing core aten operations
            "empty_strided.default": EmptyStridedOp,
            "randperm.default": RandpermOp,
            # Core Aten remaining operations
            "_embedding_bag.default": EmbeddingBagOp,
            "_embedding_bag_forward_only.default": EmbeddingBagOp,
            "_cdist_forward.default": CdistForwardOp,
            "_pdist_forward.default": PdistForwardOp,
            "_pdist_backward.default": PdistBackwardOp,
            "_pdist_backward.out": PdistBackwardOp,
            "_cdist_backward.default": CdistBackwardOp,
            "_cdist_backward.out": CdistBackwardOp,
            "_fft_r2c.default": FftR2cOp,
            "_fft_r2c.out": FftR2cOp,
            "_fft_c2c.default": FftC2cOp,
            "_fft_c2c.out": FftC2cOp,
            "_fft_c2r.default": FftC2rOp,
            "_fft_c2r.out": FftC2rOp,
            "_local_scalar_dense.default": LocalScalarDenseOp,
            "resize_.default": ResizeOp,
            "resize.default": ResizeOp,
            "complex.default": ComplexOp,
            "complex.out": ComplexOp,
            "view_as_complex.default": ViewAsComplexOp,
            "view_as_complex_copy.default": ViewAsComplexOp,
            "view_as_real.default": ViewAsRealOp,
            "view_as_real_copy.default": ViewAsRealOp,
            "imag.default": ImagOp,
            "_conj.default": ConjOp,
            "_conj_copy.default": ConjOp,
            "_conj_physical.default": ConjOp,
            "polar.default": PolarOp,
            "polar.out": PolarOp,
        }

        # Named dimensions and cholesky were removed after PyTorch 2.10.
        # Keep the corresponding import paths while their schemas exist.
        for packet, overloads, op_class in (
            ("cholesky", ("default", "out"), CholeskyOp),
            ("kthvalue", ("dimname", "dimname_out"), KthValueOp),
            ("logcumsumexp", ("dimname", "dimname_out"), LogCumsumExpOp),
            ("median", ("names_dim", "names_dim_values"), MedianOp),
            ("nanmedian", ("names_dim", "names_dim_values"), NanMedianOp),
            ("mode", ("dimname", "dimname_out"), ModeOp),
        ):
            op = getattr(torch.ops.aten, packet, None)
            for overload in overloads:
                if hasattr(op, overload):
                    self._ops_map[f"{packet}.{overload}"] = op_class

    @property
    def imported_graphs(self):
        """Returns the imported buddy graphs after compilation."""
        return self._imported_graphs

    @property
    def imported_params(self):
        """Returns the imported model params after compilation."""
        return self._imported_params

    def _torch_dtype_translate(self, dtype):
        match dtype:
            case "torch.uint8":
                return TensorDType.UInt8
            case "torch.uint16":
                return TensorDType.UInt16
            case "torch.uint32":
                return TensorDType.UInt32
            case "torch.uint64":
                return TensorDType.UInt64
            case "torch.int64":
                return TensorDType.Int64
            case "torch.int32":
                return TensorDType.Int32
            case "torch.int16":
                return TensorDType.Int16
            case "torch.int8":
                return TensorDType.Int8
            case "torch.float16":
                return TensorDType.Float16
            case "torch.bfloat16":
                return TensorDType.BFloat16
            case "torch.float32":
                return TensorDType.Float32
            case "torch.float64":
                return TensorDType.Float64
            case "torch.complex32":
                return TensorDType.Complex32
            case "torch.complex64":
                return TensorDType.Complex64
            case "torch.complex128":
                return TensorDType.Complex128
            case "torch.bool":
                return TensorDType.Bool
            case _:
                raise NotImplementedError(f"Unsupported dtype: {dtype}")

    def _infer_meta_from_schema(self, schema):
        """Infer scalar metadata from op schema when runtime value is unavailable."""
        if schema is None or len(getattr(schema, "returns", ())) != 1:
            return None

        return_type = str(schema.returns[0].type)
        if "SymInt" in return_type or return_type == "int":
            return [], TensorDType.Int64
        if "SymBool" in return_type or return_type == "bool":
            return [], TensorDType.Bool
        return None

    def _infer_meta_from_call_function_target(self, gm_node):
        target_name = getattr(gm_node.target, "__name__", "")
        if target_name in {"ge", "gt", "le", "lt", "eq", "ne"}:
            return [], TensorDType.Bool
        return None

    def _infer_meta_from_value(self, value):
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            node_dtype = self._torch_dtype_translate(str(value.dtype))
            return value.shape, node_dtype
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, (torch.SymBool, bool)):
            return [], TensorDType.Bool
        if isinstance(value, (torch.SymInt, int)):
            return [], TensorDType.Int64
        if isinstance(value, (torch.SymFloat, float)):
            return [], TensorDType.Float32
        return None

    def _resolve_call_function_node_name(self, target):
        """Map Python call_function targets to Buddy op names."""
        node_name = str(target.__name__)
        scalar_candidate = f"{node_name}.Scalar"
        if scalar_candidate in self._ops_map:
            return scalar_candidate
        return node_name

    def _infer_unbind_output_meta(self, gm_node):
        input_node = gm_node.args[0]
        dim = gm_node.args[1] if len(gm_node.args) > 1 else 0
        input_meta = input_node.meta.get("tensor_meta")
        input_val = input_node.meta.get("val")
        if input_meta is None:
            if not isinstance(input_val, torch.Tensor):
                raise RuntimeError("Missing input meta for aten.unbind.int")
            input_shape = list(input_val.shape)
            input_dtype = input_val.dtype
        else:
            input_shape = list(input_meta.shape)
            input_dtype = input_meta.dtype
        if dim < 0:
            dim += len(input_shape)
        length = input_shape[dim]
        if length < 0:
            raise RuntimeError("Dynamic unbind dimension not supported")
        out_shape = tuple(input_shape[:dim] + input_shape[dim + 1 :])
        node_shape = tuple([out_shape] * length)
        node_dtype = tuple(
            [self._torch_dtype_translate(str(input_dtype))] * length
        )
        return node_shape, node_dtype

    def _resolve_single_output_meta(self, gm_node, tensor_meta, schema):
        # torch.fx shape propagation stores a TensorMetadata namedtuple, which
        # is a tuple of (shape, dtype, requires_grad); multi-output nodes store
        # a real list or tuple of metadata objects.
        if isinstance(tensor_meta, (list, tuple)) and not hasattr(
            tensor_meta, "dtype"
        ):
            tensor_meta = tensor_meta[0] if len(tensor_meta) == 1 else None
        if tensor_meta is not None:
            node_dtype = self._torch_dtype_translate(str(tensor_meta.dtype))
            return tensor_meta.shape, node_dtype
        if str(gm_node.target) == "aten.unbind.int":
            return self._infer_unbind_output_meta(gm_node)
        inferred = self._infer_meta_from_value(gm_node.meta.get("val"))
        if inferred is None:
            inferred = self._infer_meta_from_value(
                gm_node.meta.get("example_value")
            )
        if inferred is None:
            inferred = self._infer_meta_from_schema(schema)
        if inferred is None and gm_node.op == "call_function":
            inferred = self._infer_meta_from_call_function_target(gm_node)
        if inferred is None:
            raise RuntimeError(f"Missing tensor_meta for {gm_node.target}")
        return inferred

    def _extract_tensor_out_kwarg_names(self, target) -> list[str]:
        out_kwarg_names: list[str] = []
        schema = getattr(target, "_schema", None)
        if schema is None:
            return out_kwarg_names
        for arg in getattr(schema, "arguments", ()):
            if getattr(arg, "is_out", False):
                arg_type = str(getattr(arg, "type", "")).lower()
                if "tensor" in arg_type:
                    out_kwarg_names.append(arg.name)
        return out_kwarg_names

    def _create_node(
        self,
        gm_node_name: str,
        node_name: str,
        node_input: tuple,
        node_users: list[str],
        node_output_shape: list | None = None,
        node_output_dtype: TensorDType = None,
        node_kwargs: dict | None = None,
    ):
        """
        Create buddy op node from torch aten op.

        Args:
            gm_node_name: The op node class map to buddy op by _ops_map.
            node_name: The op node name to be used.
            node_input: The args input to op node.
            node_output_shape: The list of the op node's output shape.
            node_output_dtype: The TensorDType enum type of the op node's output
            data type.
            node_kwargs: The restful attributes for op node.
        """
        if node_output_shape is None:
            node_output_shape = []
        op_class = self._ops_map[gm_node_name]
        buddy_node = op_class()
        buddy_node._name = node_name
        if gm_node_name == "output":
            for input_arg in node_input[0]:
                if input_arg is None:
                    continue
                buddy_node.add_argument(str(input_arg))
            return buddy_node
        if (
            gm_node_name in ("new_ones.default", "new_zeros.default")
            and len(node_input) >= 2
        ):
            node_input = [node_input[1]]
        elif gm_node_name == "new_full.default" and len(node_input) >= 3:
            node_input = [node_input[1], node_input[2]]

        def _convert_operand(value, collect_parents):
            if isinstance(value, torch.fx.Node):
                name = str(value)
                if collect_parents:
                    buddy_node.add_parent(name)
                return name
            if isinstance(value, torch.dtype):
                return self._torch_dtype_translate(str(value))
            if isinstance(value, list):
                return [
                    _convert_operand(item, collect_parents) for item in value
                ]
            if isinstance(value, tuple):
                return tuple(
                    _convert_operand(item, collect_parents) for item in value
                )
            if isinstance(value, dict):
                return {
                    _convert_operand(key, collect_parents): _convert_operand(
                        item, collect_parents
                    )
                    for key, item in value.items()
                }
            return value

        for input_arg in node_input:
            buddy_node.add_argument(_convert_operand(input_arg, True))
        for user in node_users:
            buddy_node.add_children(user)
        if node_kwargs is None:
            node_kwargs = {}
        buddy_node._keyword_arguments.update(
            _convert_operand(node_kwargs, False)
        )
        buddy_node._tensor_meta["shape"] = node_output_shape
        buddy_node._tensor_meta["dtype"] = node_output_dtype
        return buddy_node

    def _compile_fx(
        self,
        gm: torch.fx.GraphModule,
        inputs: list[torch.Tensor],
        return_type: str = "eager",
    ) -> Any:
        """
        Compiles the provided FX Graph to Buddy Graph.

        Args:
            gm (torch.fx.GraphModule): The GraphModule to be compiled.
            inputs (list[torch.Tensor]): The input tensors.
            return_type (str): Controls the compiled callable that AOTAutograd
                receives from the Buddy compiler.
                - "eager": return the FX graph forward (legacy behavior).
                - "buddy": return a Buddy MLIR execution callable.

        Returns:
            dynamo_run: The function of the ahead-of-time compiled module,
            return for torchdynamo's call.
        """

        bce_out = compile_bce_out_fx(self, gm, inputs, return_type)
        if bce_out is not None:
            return bce_out
        gm = prepare_pre_aot_foreach_graph(gm)
        prepared = prepare_histogram_assertions(
            _prepare_builtin_graph(gm), self._aot_autograd_decomposition
        )
        dynamic_region = prepare_dynamic_tensor_results(prepared, inputs)
        if dynamic_region is not None:
            (
                dynamic_gm,
                scalar_slots,
                index_slots,
                out_copy_slots,
                out_kind,
                user_arity,
            ) = dynamic_region
            compiled = self._compile_prepared_fx(
                dynamic_gm, inputs, return_type, already_functional=True
            )
            if return_type == "eager":
                return compiled
            return restore_dynamic_tensor_results(
                compiled,
                scalar_slots,
                index_slots,
                out_copy_slots,
                out_kind,
                user_arity,
            )
        return self._compile_prepared_fx(prepared, inputs, return_type)

    def _compile_prepared_fx(
        self, gm, inputs, return_type, *, already_functional=False
    ):
        if return_type == "buddy" and not already_functional:
            partitioned = _split_at_runtime_assertions(gm)
            if partitioned is not None:
                self._compile_assertion_partitions(partitioned)
                return partitioned.forward

        gm = prepare_amp_graph(gm, self._aot_autograd_decomposition)
        gm = prepare_optimizer_graph(gm, self._aot_autograd_decomposition)
        restore_amp_layout = amp_functional_graph(gm)

        # params = {
        #     # **dict(gm.named_parameters(remove_duplicate=False)),
        #     **dict(gm.named_buffers(remove_duplicate=False)),
        # }
        # print(len(params))
        # params_flat, _ = pytree.tree_flatten(params)
        # ===--------------------------------------------------
        # 1. First traverse the graph
        # distinguish input, param, and buffer nodes, and assign
        # index to each node.
        # ===--------------------------------------------------
        inputs_pos = []
        params_pos = []
        buffers_pos = []
        for i, node in enumerate(gm.graph.nodes):
            if i >= len(inputs):
                break
            if not str(node).startswith("l_self"):
                inputs_pos.append(i)
            elif "buffer" in str(node):
                buffers_pos.append(i)
            else:
                params_pos.append(i)

        params_flat = [inputs[i] for i in params_pos + buffers_pos]

        if self._verbose:
            if self._verbose_path is None:
                print("Graph in tabular form:")
                gm.graph.print_tabular()
            else:
                self._verbose_path.parent.mkdir(parents=True, exist_ok=True)
                with (
                    self._verbose_path.open("w") as verbose_file,
                    contextlib.redirect_stdout(verbose_file),
                ):
                    print("Graph in tabular form:")
                    gm.graph.print_tabular()

        def _compiler(_gm: torch.fx.GraphModule, _inputs: list[torch.Tensor]):
            """Compile a FX graph in Aten/Prims IR to MLIR."""
            # The native memref ABI accepts tensors. Specialize backed symbolic
            # scalar inputs and let Dynamo invalidate the graph on a new value.
            from torch.fx.experimental.symbolic_shapes import (
                free_unbacked_symbols,
                guard_bool,
                guard_int,
            )

            _orig_gm = _gm
            token_placeholders = set()
            if any(
                n.op == "call_function"
                and getattr(n.target, "__name__", "") == "with_effects"
                for n in _gm.graph.nodes
            ):
                from torch.fx.passes.shape_prop import _extract_tensor_metadata

                work_graph = copy.deepcopy(_gm.graph)
                check_errors_op = getattr(
                    getattr(torch.ops.aten, "_linalg_check_errors", None),
                    "default",
                    None,
                )
                for node in list(work_graph.nodes):
                    if (
                        node.op != "call_function"
                        or getattr(node.target, "__name__", "")
                        != "with_effects"
                    ):
                        continue
                    if (
                        len(node.args) < 3
                        or check_errors_op is None
                        or node.args[1] is not check_errors_op
                    ):
                        op_arg = node.args[1] if len(node.args) > 1 else None
                        raise NotImplementedError(
                            f"Unsupported with_effects op: {op_arg}"
                        )
                    tok_in = node.args[0]
                    if (
                        isinstance(tok_in, torch.fx.Node)
                        and tok_in.op == "placeholder"
                    ):
                        token_placeholders.add(tok_in)
                    info_node = node.args[2]
                    prefix = (
                        str(node.args[3]) if len(node.args) > 3 else "linalg"
                    )
                    info_val = (
                        info_node.meta.get(
                            "val", info_node.meta.get("example_value")
                        )
                        if isinstance(info_node, torch.fx.Node)
                        else None
                    )
                    if isinstance(info_val, torch.Tensor):
                        eq_val = info_val.new_empty(
                            info_val.shape, dtype=torch.bool
                        )
                        all_val = info_val.new_empty((), dtype=torch.bool)
                    else:
                        info_tm = (
                            info_node.meta.get("tensor_meta")
                            if isinstance(info_node, torch.fx.Node)
                            else None
                        )
                        info_shape = (
                            tuple(info_tm.shape) if info_tm is not None else ()
                        )
                        eq_val = torch.empty(
                            info_shape, dtype=torch.bool, device="meta"
                        )
                        all_val = torch.empty(
                            (), dtype=torch.bool, device="meta"
                        )
                    with work_graph.inserting_before(node):
                        eq_node = work_graph.call_function(
                            torch.ops.aten.eq.Scalar, (info_node, 0)
                        )
                        eq_node.meta["val"] = eq_val
                        eq_node.meta["tensor_meta"] = _extract_tensor_metadata(
                            eq_val
                        )
                        all_node = work_graph.call_function(
                            torch.ops.aten.all.default, (eq_node,)
                        )
                        all_node.meta["val"] = all_val
                        all_node.meta["tensor_meta"] = _extract_tensor_metadata(
                            all_val
                        )
                        work_graph.call_function(
                            torch.ops.aten._assert_async.msg,
                            (
                                all_node,
                                f"{prefix}: The factorization could not be completed because the input is not invertible.",
                            ),
                        )
                    for user in list(node.users):
                        if (
                            user.op == "call_function"
                            and user.target is operator.getitem
                            and len(user.args) >= 2
                        ):
                            replacement = tok_in if user.args[1] == 0 else None
                            user.replace_all_uses_with(replacement)
                            work_graph.erase_node(user)
                    work_graph.erase_node(node)
                _gm = torch.fx.GraphModule(_orig_gm, work_graph)

            sym_metadata_inputs = {
                n.args[0]
                for n in _gm.graph.nodes
                if n.op == "call_function"
                and n.target in _SYM_METADATA_TARGETS
                and n.args
                and isinstance(n.args[0], torch.fx.Node)
            }

            def _try_concrete_int(val):
                if isinstance(val, torch.SymInt):
                    if free_unbacked_symbols(val):
                        return None
                    return guard_int(val)
                return int(val)

            def _populate_layout_meta(buddy_node, gm_node, runtime_val=None):
                if gm_node not in sym_metadata_inputs:
                    return
                val = (
                    runtime_val
                    if isinstance(runtime_val, torch.Tensor)
                    else gm_node.meta.get("val")
                )
                if not isinstance(val, torch.Tensor):
                    val = gm_node.meta.get("example_value")
                tm = gm_node.meta.get("tensor_meta")
                if isinstance(val, torch.Tensor):
                    strides = [_try_concrete_int(s) for s in val.stride()]
                    if all(s is not None for s in strides):
                        buddy_node._tensor_meta["stride"] = tuple(strides)
                    offset = _try_concrete_int(val.storage_offset())
                    if offset is not None:
                        buddy_node._tensor_meta["storage_offset"] = offset
                elif (
                    tm is not None
                    and hasattr(tm, "stride")
                    and tm.stride is not None
                ):
                    strides = [_try_concrete_int(s) for s in tm.stride]
                    if all(s is not None for s in strides):
                        buddy_node._tensor_meta["stride"] = tuple(strides)
                    buddy_node._tensor_meta.setdefault("storage_offset", 0)

            def _scalar_output_caster(gm_node):
                schema = getattr(gm_node.target, "_schema", None)
                if (
                    schema is not None
                    and len(getattr(schema, "returns", ())) == 1
                ):
                    ret_type = str(schema.returns[0].type)
                    if "SymBool" in ret_type or ret_type == "bool":
                        return bool
                    if "SymInt" in ret_type or ret_type == "int":
                        return int
                    return None
                val = gm_node.meta.get("val")
                if isinstance(val, (torch.SymBool, bool)):
                    return bool
                if isinstance(val, (torch.SymInt, int)):
                    return int
                return None

            placeholders = [n for n in _gm.graph.nodes if n.op == "placeholder"]
            placeholder_values = dict(zip(placeholders, _inputs))
            output = next(
                node for node in _gm.graph.nodes if node.op == "output"
            )
            output_items = tuple(output.args[0])
            output_node_set = {
                item for item in output_items if isinstance(item, torch.fx.Node)
            }
            scalar_positions = set()
            scalar_substitutions = {}
            elided_scalar_nodes = set()
            for i, (node, value) in enumerate(zip(placeholders, _inputs)):
                if node in token_placeholders:
                    scalar_positions.add(i)
                    elided_scalar_nodes.add(node)
                    scalar_substitutions[node] = None
                elif isinstance(value, torch.SymInt):
                    scalar_positions.add(i)
                    elided_scalar_nodes.add(node)
                    if node.users:
                        scalar_substitutions[node] = guard_int(value)
                elif isinstance(value, torch.SymBool):
                    scalar_positions.add(i)
                    elided_scalar_nodes.add(node)
                    if node.users:
                        scalar_substitutions[node] = guard_bool(value)
            for node in _gm.graph.nodes:
                if node.op != "call_function":
                    continue
                value = node.meta.get("val")
                is_sym_metadata_output = (
                    node.target in _SYM_METADATA_TARGETS
                    and node in output_node_set
                    and bool(node.args)
                    and isinstance(node.args[0], torch.fx.Node)
                    and node.args[0] not in elided_scalar_nodes
                )
                if isinstance(
                    value, torch.SymBool
                ) and not free_unbacked_symbols(value):
                    scalar_substitutions[node] = guard_bool(value)
                    if not is_sym_metadata_output:
                        elided_scalar_nodes.add(node)
                elif isinstance(
                    value, torch.SymInt
                ) and not free_unbacked_symbols(value):
                    scalar_substitutions[node] = guard_int(value)
                    if not is_sym_metadata_output:
                        elided_scalar_nodes.add(node)
                elif node.target in _SYM_METADATA_TARGETS and isinstance(
                    value, bool
                ):
                    scalar_substitutions[node] = bool(value)
                    if not is_sym_metadata_output:
                        elided_scalar_nodes.add(node)
                elif node.target in _SYM_METADATA_TARGETS and isinstance(
                    value, int
                ):
                    scalar_substitutions[node] = int(value)
                    if not is_sym_metadata_output:
                        elided_scalar_nodes.add(node)

            # Keep the AOT graph intact. Its forward may still be executed
            # when the caller only imports the graph.
            def substitute_scalar(arg):
                return scalar_substitutions.get(arg, arg)

            tensor_outputs = []
            non_tensor_outputs = {}
            for i, value in enumerate(output_items):
                if not isinstance(value, torch.fx.Node):
                    non_tensor_outputs[i] = value
                elif value in elided_scalar_nodes:
                    non_tensor_outputs[i] = scalar_substitutions[value]
                else:
                    tensor_outputs.append(value)
            graph = Graph(
                self._ops_registry,
                self._func_name,
                DeviceType.CPU,
                self._verbose,
                self._verbose_path,
                self._enable_external_calls,
            )
            non_token_ph_indices = [
                idx
                for idx, ph in enumerate(placeholders)
                if ph not in token_placeholders
            ]
            graph._params_ref = params_flat
            graph._runtime_inputs_ref = [
                inputs[i]
                for i in inputs_pos
                if (
                    non_token_ph_indices[i]
                    if i < len(non_token_ph_indices)
                    else i
                )
                not in scalar_positions
            ]
            param_nodes = []
            buffers_nodes = []
            input_nodes = []
            other_nodes = []
            all_nodes = list(_gm.graph.nodes)
            token_node_indices = {
                idx
                for idx, n in enumerate(all_nodes)
                if n in token_placeholders
            }
            # ===--------------------------------------------------
            # 2. Second traverse the graph
            # collect each type of nodes into the corresponding list.
            # ===--------------------------------------------------
            for i, node in enumerate(all_nodes):
                if node in elided_scalar_nodes or i in scalar_positions:
                    continue
                orig_i = (
                    i - sum(1 for ti in token_node_indices if ti < i)
                    if token_node_indices
                    else i
                )
                if orig_i in params_pos:
                    param_nodes.append(node)
                elif orig_i in buffers_pos:
                    buffers_nodes.append(node)
                elif orig_i in inputs_pos:
                    input_nodes.append(node)
                else:
                    other_nodes.append(node)
            gm_nodes = [
                (NodeType.FakeNode, param_nodes),
                (NodeType.FakeNode, buffers_nodes),
                (NodeType.InputNode, input_nodes),
                (NodeType.OtherNode, other_nodes),
            ]
            # ===--------------------------------------------------
            # 3. Third traverse the graph
            # turn FX graph into Buddy graph.
            # turn gm_nodes into buddy_nodes.
            # ===--------------------------------------------------
            for node_type, gm_nodes_sublist in gm_nodes:
                for gm_node in gm_nodes_sublist:
                    if _is_unsupported_get_attr(gm_node):
                        continue
                    source_meta = extract_source_meta(gm_node)
                    if (
                        gm_node in scalar_substitutions
                        and gm_node not in elided_scalar_nodes
                    ):
                        node_users = (
                            ["output"] if output in gm_node.users else []
                        )
                    else:
                        node_users = [
                            str(user)
                            for user in gm_node.users
                            if user not in elided_scalar_nodes
                        ]

                    if gm_node.op == "call_function":
                        schema = getattr(gm_node.target, "_schema", None)
                        resolved_name = self._resolve_call_function_node_name(
                            gm_node.target
                        )
                        if (
                            schema is not None
                            and len(getattr(schema, "returns", ())) == 0
                            and self._ops_map.get(resolved_name)
                            is not RuntimeAssertOp
                        ):
                            continue
                    if (
                        gm_node.op == "call_function"
                        and self._ops_map.get(
                            self._resolve_call_function_node_name(
                                gm_node.target
                            )
                        )
                        is RuntimeAssertOp
                    ):
                        buddy_node = self._create_node(
                            self._resolve_call_function_node_name(
                                gm_node.target
                            ),
                            gm_node.name,
                            tuple(
                                substitute_scalar(arg) for arg in gm_node.args
                            ),
                            node_users,
                            node_kwargs=gm_node.kwargs,
                        )
                    elif gm_node.op == "placeholder":
                        node_dtype = self._torch_dtype_translate(
                            str(gm_node.meta["tensor_meta"].dtype)
                        )
                        buddy_node = self._create_node(
                            gm_node.op,
                            gm_node.name,
                            gm_node.args,
                            node_users,
                            gm_node.meta["tensor_meta"].shape,
                            node_dtype,
                        )
                        _populate_layout_meta(
                            buddy_node,
                            gm_node,
                            placeholder_values.get(gm_node),
                        )

                    elif gm_node.op == "output":
                        buddy_node = self._create_node(
                            gm_node.op,
                            gm_node.name,
                            (tensor_outputs,),
                            node_users,
                        )

                    elif gm_node.target is operator.getitem:
                        node_dtype = self._torch_dtype_translate(
                            str(gm_node.meta["tensor_meta"].dtype)
                        )
                        buddy_node = self._create_node(
                            str(gm_node.target.__name__),
                            gm_node.name,
                            gm_node.args,
                            node_users,
                            gm_node.meta["tensor_meta"].shape,
                            node_dtype,
                        )
                        _populate_layout_meta(buddy_node, gm_node)
                    elif gm_node.op == "get_attr":
                        if "_tensor_constant" in gm_node.name:
                            val = _gm
                            for atom in str(gm_node.target).split("."):
                                val = getattr(val, atom)
                            value = None
                            if isinstance(val, FakeTensor):
                                raise NotImplementedError(
                                    "Tensor constant has no real payload"
                                )
                            with unset_fake_temporarily():
                                if isinstance(val, torch.Tensor):
                                    if val.numel() == 1:
                                        value = val.item()
                                    else:
                                        # Dense folded tensor constants appear
                                        # in LLM masks/positions. Preserve the
                                        # payload so TTIR lowering can emit a
                                        # real tensor constant instead of a
                                        # scalar-only placeholder.
                                        t = val.detach().cpu().contiguous()
                                        try:
                                            if t.dtype == torch.bfloat16:
                                                value = t.float().numpy()
                                            else:
                                                value = t.numpy()
                                        except (TypeError, RuntimeError):
                                            if t.dtype == torch.bfloat16:
                                                value = np.asarray(
                                                    t.tolist(),
                                                    dtype=np.float32,
                                                )
                                            else:
                                                value = np.asarray(t.tolist())
                                elif isinstance(val, (int, float)):
                                    value = val
                            if value is None:
                                raise NotImplementedError(
                                    "Unsupported _tensor_constant format"
                                )

                            gm_node.insert_arg(len(gm_node.args), value)
                            val = gm_node.meta.get("val")
                            node_shape = list(val.shape)
                            node_dtype = self._torch_dtype_translate(
                                str(val.dtype)
                            )
                            buddy_node = self._create_node(
                                "_tensor_constant",
                                gm_node.name,
                                gm_node.args,
                                node_users,
                                node_shape,
                                node_dtype,
                                node_kwargs=gm_node.kwargs,
                            )
                    else:
                        tensor_meta = gm_node.meta.get("tensor_meta")
                        val = gm_node.meta.get(
                            "val", gm_node.meta.get("example_value")
                        )
                        schema = getattr(gm_node.target, "_schema", None)
                        if isinstance(val, (list, tuple)):
                            if len(val) == 0:
                                raise RuntimeError(
                                    "Zero returns is not supported."
                                )
                            node_dtype = tuple(
                                [
                                    self._torch_dtype_translate(
                                        str(val_item.dtype)
                                    )
                                    if val_item is not None
                                    else None
                                    for val_item in val
                                ]
                            )
                            node_shape = tuple(
                                [
                                    val_item.shape
                                    if val_item is not None
                                    else None
                                    for val_item in val
                                ]
                            )
                        else:
                            num_returns = (
                                len(getattr(schema, "returns", ()))
                                if schema is not None
                                else 1
                            )
                            if num_returns <= 0:
                                raise RuntimeError(
                                    "Zero returns is not supported."
                                )
                            node_shape, node_dtype = (
                                self._resolve_single_output_meta(
                                    gm_node, tensor_meta, schema
                                )
                            )

                        gm_node_name = self._resolve_call_function_node_name(
                            gm_node.target
                        )
                        buddy_node = self._create_node(
                            gm_node_name,
                            gm_node.name,
                            torch.fx.map_arg(gm_node.args, substitute_scalar),
                            node_users,
                            node_shape,
                            node_dtype,
                            node_kwargs=torch.fx.map_arg(
                                gm_node.kwargs, substitute_scalar
                            ),
                        )
                        if isinstance(
                            buddy_node,
                            (
                                RandOp,
                                RandnOp,
                                RandpermOp,
                                StandardGammaOp,
                                SampleDirichletOp,
                                BinomialOp,
                                PoissonOp,
                                MultinomialOp,
                                BernoulliOp,
                            ),
                        ):
                            buddy_node._native_cpu_rng = return_type == "buddy"
                        buddy_node._torch_op = str(gm_node.target.__name__)
                        buddy_node._torch_out_kwarg_names = (
                            self._extract_tensor_out_kwarg_names(gm_node.target)
                        )
                        _populate_layout_meta(buddy_node, gm_node)
                    buddy_node._source_meta = source_meta
                    graph.add_node(node=buddy_node, node_type=node_type)
            # ===--------------------------------------------------
            # 5. Fifth traverse the graph
            # perform the graph transformation. This step is performed
            # by each frontend pass itself.
            # ===--------------------------------------------------
            transform_list = [
                maxpool2d_simplify,
            ]
            enabled_external_groups = []
            if self._enable_external_calls:
                for (
                    group_name,
                    group_transforms,
                ) in EXTERNAL_CALL_TRANSFORM_GROUPS.items():
                    transform_list.extend(group_transforms)
                    enabled_external_groups.append(group_name)
            if self._trace is not None:
                transform_list.append(trace_insertion(self._trace))
            graph._enabled_external_groups = enabled_external_groups
            graph.perform(transform_list)

            # These ATen ops promise a particular output layout. The
            # memref lowering can materialize a contiguous buffer, e.g.
            # for a transposed clone or a channels-last resize.
            output_strides = {}
            output_memory_formats = {}
            uninitialized = set()
            scalar_output_casters = {}
            dynamic_index_outputs = set()
            for index, node in enumerate(tensor_outputs):
                caster = _scalar_output_caster(node)
                if caster is not None:
                    scalar_output_casters[index] = caster
                if (
                    isinstance(node, torch.fx.Node)
                    and node.target in _PADDING_BACKWARD_LAYOUT_TARGETS
                    and len(node.args) > 1
                ):
                    src_node = node.args[1]
                    src_val = (
                        src_node.meta.get(
                            "example_value", src_node.meta.get("val")
                        )
                        if isinstance(src_node, torch.fx.Node)
                        else src_node
                    )
                    if isinstance(src_val, torch.Tensor):
                        from torch._prims_common import suggest_memory_format

                        output_memory_formats[index] = suggest_memory_format(
                            src_val
                        )
                schema = getattr(node.target, "_schema", None)
                if schema is not None and schema.name in (
                    "aten::nonzero",
                    "aten::argwhere",
                ):
                    dynamic_index_outputs.add(index)
                if schema is not None and schema.name in (
                    "aten::clone",
                    "aten::empty_strided",
                    "aten::_upsample_inter_area2d",
                    "aten::_upsample_bilinear2d_aa",
                    "aten::_upsample_bicubic2d_aa",
                    "aten::_upsample_lanczos2d_aa",
                    "aten::_philox_uniform",
                    "aten::_philox_normal",
                    "aten::_philox_randint",
                ):
                    if schema.name == "aten::empty_strided":
                        uninitialized.add(index)
                    tmeta = node.meta.get("tensor_meta")
                    raw_stride = (
                        tmeta.stride()
                        if isinstance(tmeta, torch.Tensor)
                        else getattr(tmeta, "stride", None)
                    )
                    if raw_stride is not None and not any(
                        free_unbacked_symbols(s) for s in raw_stride
                    ):
                        output_strides[index] = tuple(
                            int(stride) for stride in raw_stride
                        )

            graph._scalar_positions = scalar_positions
            graph._tensor_outputs_count = len(tensor_outputs)
            graph._has_runtime_assertions = any(
                isinstance(n, RuntimeAssertOp) for n in graph._body
            )
            graph._non_tensor_outputs = non_tensor_outputs
            graph._output_strides = output_strides
            graph._output_memory_formats = output_memory_formats
            graph._uninitialized_outputs = uninitialized
            graph._scalar_output_casters = scalar_output_casters
            graph._dynamic_index_outputs = dynamic_index_outputs
            self._imported_graphs.append(graph)
            self._imported_params[graph] = params_flat
            if return_type == "eager":
                return _orig_gm.forward
            if return_type == "buddy":
                exec_list = (
                    self._dynamo_run_for_graph(graph)
                    if (tensor_outputs or graph._has_runtime_assertions)
                    else None
                )
                amp_layouts = (
                    amp_output_strides(_gm) if restore_amp_layout else ()
                )

                def _exec(*args):
                    raw_outs = (
                        exec_list(
                            *(
                                arg
                                for i, arg in enumerate(args)
                                if i not in scalar_positions
                            )
                        )
                        if exec_list is not None
                        else []
                    )
                    raw_outs = restore_amp_output_strides(raw_outs, amp_layouts)
                    outs = self._assemble_graph_outputs(graph, raw_outs)
                    if len(outs) == 1 and not already_functional:
                        return outs[0]
                    return tuple(outs)

                return _exec
            raise ValueError(
                f"Unsupported return_type={return_type!r}; expected 'eager' or 'buddy'."
            )

        if already_functional:
            return _compiler(gm, inputs)

        gm_output = next(
            (n for n in gm.graph.nodes if n.op == "output"),
            None,
        )
        raw_output_arg = (
            gm_output.args[0]
            if gm_output is not None and gm_output.args
            else ()
        )
        output_was_tuple = isinstance(raw_output_arg, tuple)
        output_was_list = isinstance(raw_output_arg, list)
        raw_output_items = (
            tuple(raw_output_arg)
            if isinstance(raw_output_arg, (tuple, list))
            else (raw_output_arg,)
        )
        has_sym_metadata_output = any(
            isinstance(item, torch.fx.Node)
            and item.op == "call_function"
            and item.target in _SYM_METADATA_TARGETS
            for item in raw_output_items
        )
        if (
            has_sym_metadata_output
            and not any(
                isinstance(inp, torch.Tensor) and inp.requires_grad
                for inp in inputs
            )
            and all(
                n.op in ("placeholder", "call_function", "get_attr", "output")
                and (
                    n.op != "call_function"
                    or n.target is operator.getitem
                    or n.target in _SYM_METADATA_TARGETS
                    or (
                        self._resolve_call_function_node_name(n.target)
                        in self._ops_map
                        and n.target not in self._aot_autograd_decomposition
                    )
                )
                for n in gm.graph.nodes
            )
        ):
            from torch.fx.passes.shape_prop import ShapeProp

            class _ValShapeProp(ShapeProp):
                def run_node(self, n):
                    res = super().run_node(n)
                    n.meta["val"] = res
                    return res

            orig_output_args = gm_output.args
            try:
                if not (output_was_tuple or output_was_list):
                    gm_output.args = ((raw_output_arg,),)
                with FakeTensorMode(allow_non_fake_inputs=True) as fake_mode:
                    fake_inputs = [
                        fake_mode.from_tensor(inp)
                        if isinstance(inp, torch.Tensor)
                        and not isinstance(inp, FakeTensor)
                        else inp
                        for inp in inputs
                    ]
                    _ValShapeProp(gm, fake_mode=fake_mode).propagate(
                        *fake_inputs
                    )
                compiled = _compiler(gm, fake_inputs)
            finally:
                gm_output.args = orig_output_args

            if return_type == "eager":
                return gm.forward
            if output_was_tuple and len(raw_output_items) == 1:
                return lambda *args: (compiled(*args),)
            if output_was_list:
                if len(raw_output_items) == 1:
                    return lambda *args: [compiled(*args)]
                return lambda *args: list(compiled(*args))
            return compiled

        return aot_module_simplified(
            gm,
            inputs,
            fw_compiler=_compiler,
            decompositions=self._aot_autograd_decomposition,
        )

    def __call__(
        self, gm: torch.fx.GraphModule, inputs: list[torch.Tensor]
    ) -> Any:
        """
        A callable method that wraps around the `_compile_fx` method.

        Args:
            gm (torch.fx.GraphModule): The GraphModule to be compiled.
            inputs (list[torch.Tensor]): The input tensors.

        Returns:
            dynamo_run: The function of the ahead-of-time compiled module,
            return for torchdynamo's call.
        """
        return self._compile_fx(gm, inputs)

    def _compile_assertion_partitions(self, gm):
        for call in gm.graph.find_nodes(op="call_module"):
            partition = gm.get_submodule(call.target)
            examples = [
                _fx_example_value(node)
                for node in partition.graph.find_nodes(op="placeholder")
            ]
            output = next(iter(partition.graph.find_nodes(op="output")))
            single = isinstance(output.args[0], torch.fx.Node)
            if single:
                output.args = ((output.args[0],),)
                partition.recompile()
            compiled = self._compile_prepared_fx(partition, examples, "buddy")

            def run_partition(*args, compiled=compiled, single=single):
                result = compiled(*args)
                return result[0] if single else tuple(result)

            partition.forward = run_partition

    def importer(self, model, *args, **kwargs) -> list[Graph]:
        """
        Imports the provided model as MLIR module and flat parameters.

        Args:
            model: The model to be imported.
            args: Arguments for the model.
            kwargs: Keyword arguments for the model.

        Returns:
            imported_graphs: The imported buddy graphs.
        """
        if hasattr(model, "config") and model.config is not None:
            self._model_config = model.config.__class__.from_dict(
                model.config.to_dict()
            )
        if (
            "use_cache" in kwargs
            and kwargs["use_cache"]
            and "past_key_values" in kwargs
        ):
            self._model_config.decode_with_cache = True
        else:
            self._model_config.decode_with_cache = False
        try:
            model_opt = dynamo.optimize(self._compile_fx)(model)
            model_opt(*args, **kwargs)
            return self._imported_graphs
        except Exception as e:
            msg = str(e)
            if "list index out of range" not in msg:
                raise

            self._imported_graphs = []
            self._imported_params = {}

            tensor_positions = [
                i for i, arg in enumerate(args) if isinstance(arg, torch.Tensor)
            ]
            tensor_args = [args[i] for i in tensor_positions]
            if not tensor_args:
                raise

            def _fallback_model(*tensor_only_args):
                full_args = list(args)
                for idx, pos in enumerate(tensor_positions):
                    tensor_arg = tensor_only_args[idx]
                    full_args[pos] = (
                        tensor_arg.clone()
                        if isinstance(tensor_arg, torch.Tensor)
                        else tensor_arg
                    )
                out = model(*tuple(full_args), **kwargs)
                if isinstance(out, tuple):
                    return out
                return (out,)

            fx_gm = make_fx(
                _fallback_model,
                decomposition_table=self._aot_autograd_decomposition,
            )(*tensor_args)
            self._compile_fx(fx_gm, tensor_args)
            return self._imported_graphs

    def importer_by_export(
        self, module: torch.nn.Module, *args, **kwargs
    ) -> list[Graph]:
        """
        Imports the provided model as MLIR module and flat parameters by `torch.export.export`.
        The previous `importer` method use the dynamo API, which may cause the imported FX graph
        have input arguments in a different order from the original PyTorch model. See also:

        -  [PyTorch Export API](https://docs.pytorch.org/docs/stable/export.html)
        -  [PyTorch Issue #128334](https://github.com/pytorch/pytorch/issues/128334)

        Args:
            module: `torch.nn.Module` The model to be imported.
            args: Arguments for the model.
            kwargs: Keyword arguments for the model.

        Returns:
            imported_graphs: The imported buddy graphs.
        """
        exported_program = torch.export.export(module, args, kwargs)
        self._compile_fx(exported_program.graph_module, list(args))
        return self._imported_graphs

    def _dynamo_run_for_graph(self, graph):
        """
        Build an execution callable for a specific Buddy graph.
        """

        def get_lib_extension():
            if platform.system() == "Linux":
                return ".so"
            elif platform.system() == "Darwin":
                return ".dylib"
            else:
                raise RuntimeError("Unsupported platform")

        def get_openmp_runtime_path(lib_base_path, lib_extension):
            # Reuse an already loaded OpenMP runtime to avoid double-loading
            # a second libomp when PyTorch has initialized one in-process.
            if platform.system() == "Linux":
                try:
                    with open("/proc/self/maps", encoding="utf-8") as maps:
                        for line in maps:
                            path = line.strip().split()[-1]
                            if os.path.isabs(path) and os.path.basename(
                                path
                            ).startswith("libomp."):
                                return os.path.realpath(path)
                except OSError:
                    pass

            resolved = ctypes.util.find_library("omp")
            # On Linux, find_library often returns only a soname.
            # MLIR's JIT must load by path; a bare soname is resolved relative
            # to cwd and breaks under llvm-lit.
            # (e.g. examples/BuddyJIT/libomp.so.5 missing)
            if (
                resolved
                and os.path.isabs(resolved)
                and os.path.isfile(resolved)
            ):
                return resolved

            llvm_build_dir = os.path.abspath(
                os.path.join(lib_base_path, os.pardir)
            )
            candidate_dirs = [
                lib_base_path,
                # LLVM runtimes mode builds libomp here before install.
                os.path.join(
                    llvm_build_dir,
                    "runtimes",
                    "runtimes-bins",
                    "openmp",
                    "runtime",
                    "src",
                ),
            ]
            for candidate_dir in candidate_dirs:
                candidate = os.path.join(
                    candidate_dir, "libomp" + lib_extension
                )
                if os.path.isfile(candidate):
                    return candidate

            return os.path.join(lib_base_path, "libomp" + lib_extension)

        graph.compile(return_runtime_errors=True)

        # Collect dependency libraries.
        lib_extension = get_lib_extension()
        lib_names = ["libmlir_runner_utils", "libmlir_c_runner_utils"]
        path_prefix = os.path.dirname(os.path.abspath(__file__))

        LLVM_LIBS_DIR = os.getenv("LLVM_LIBS_DIR")
        if LLVM_LIBS_DIR:
            # Out-of-Tree LLVM
            lib_base_path = LLVM_LIBS_DIR
        else:
            # Local LLVM
            lib_base_path = os.path.join(
                path_prefix, "../../../../llvm/build/lib/"
            )
            lib_base_path = os.path.abspath(lib_base_path)

        shared_libs = [
            os.path.join(lib_base_path, lib_name + lib_extension)
            for lib_name in lib_names
        ]
        shared_libs.append(
            get_openmp_runtime_path(lib_base_path, lib_extension)
        )

        def external_library(name):
            # CMake places runtime libraries alongside python_packages; the
            # wheel stages the same files under the sibling buddy_tools package.
            filename = name + lib_extension
            env_dir = os.environ.get("BUDDY_EXTERNAL_LIB_DIR")
            if env_dir:
                env_library = Path(env_dir) / filename
                if env_library.is_file():
                    return str(env_library)
            root = Path(path_prefix).parents[1]
            build_library = root.parent / "lib" / filename
            wheel_library = root / "buddy_tools" / "lib" / filename
            return str(
                wheel_library if wheel_library.is_file() else build_library
            )

        read_lapack_status = None
        if any(
            isinstance(
                n,
                (
                    MatrixSqrthOp,
                    LinalgPolarOp,
                    LinalgLdlFactorExOp,
                    LinalgLdlSolveOp,
                    LinalgEigOp,
                ),
            )
            for n in graph.body
        ):
            library = external_library("libbuddy_external_lapack")
            if not os.path.isfile(library):
                raise RuntimeError(
                    "Build buddy_external_lapack with LP64 LAPACK for LAPACK ops"
                )
            shared_libs.append(library)
            read_lapack_status = ctypes.CDLL(library).buddy_take_lapack_info
            read_lapack_status.restype = ctypes.c_int
            read_lapack_status.argtypes = []
        enabled_external_groups = getattr(graph, "_enabled_external_groups", [])
        if self._enable_external_calls:
            for group_name in enabled_external_groups:
                lib_name = EXTERNAL_CALL_GROUP_LIBS[group_name]
                shared_libs.append(external_library(lib_name))

        # Define execution engine.
        ee = ExecutionEngine(
            graph._imported_module,
            opt_level=3,
            shared_libs=shared_libs,
            enable_pic=platform.machine().startswith("riscv"),
        )

        uses_cpu_rng = any(
            getattr(node, "_native_cpu_rng", False) for node in graph.body
        )
        if uses_cpu_rng:
            _cpu_random.register(ee)

        def exec_buddy_graph(*args):
            """
            Execute a graph using TorchDynamo with the provided input tensors.

            Args:
                *args: list[torch.Tensor]
                Input tensors to be passed to the graph's function.

            Returns:
            list[torch.Tensor]
                The result of executing the graph, represented as a list of
                output tensors.
            """

            def _tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
                # Clone onto contiguous CPU storage before calling .numpy() so
                # PyTorch never marks the caller's storage (including 0-element
                # out= buffers) permanently non-resizable.
                tensor = tensor.detach().to(device="cpu").contiguous().clone()
                if tensor.dtype == torch.bfloat16:
                    # NumPy transports BF16 memrefs as raw 16-bit words.
                    tensor = tensor.view(torch.uint16)
                elif (
                    hasattr(torch, "complex32")
                    and tensor.dtype == torch.complex32
                ):
                    # NumPy transports Complex32 (2 x f16) as raw 32-bit words.
                    tensor = tensor.view(torch.uint32)
                return tensor.numpy()

            input_arrays = []
            input_descs = []
            input_slots = []
            for tensor in args:
                npy = _tensor_to_numpy(tensor)
                input_arrays.append(npy)
                desc = rt.get_ranked_memref_descriptor(npy)
                input_descs.append(desc)
                input_slots.append(ctypes.pointer(ctypes.pointer(desc)))

            output_struct = graph._output_descriptor()
            output_ptr = ctypes.pointer(output_struct)
            output_slot = ctypes.pointer(output_ptr)

            ee.invoke(graph._func_name, output_slot, *input_slots)
            if uses_cpu_rng:
                _cpu_random.check_errors()
            if read_lapack_status is not None:
                info = read_lapack_status()
                if info == -10000:
                    raise RuntimeError(
                        "LAPACK workspace exceeds the LP64 size limit"
                    )
                if info == -10001:
                    raise MemoryError("could not allocate LAPACK workspace")
                if info:
                    raise RuntimeError(
                        f"LAPACK factorization failed with info={info}"
                    )

            result_count = len(graph._output_memref)
            if graph._runtime_assertion_messages:
                result_count -= 1
                status_desc = getattr(output_struct, str(result_count))
                diagnostic = np.asarray(
                    rt.ranked_memref_to_numpy(ctypes.pointer(status_desc))
                ).reshape(-1)
                status = int(diagnostic[0])
                if status:
                    message = graph._runtime_assertion_messages[status - 1]
                    if isinstance(message, tuple):
                        formatter, payload_type = message
                        payload = int(diagnostic[1])
                        if payload_type == "f64":
                            payload = struct.unpack(
                                "=d", struct.pack("=q", payload)
                            )[0]
                        message = formatter(payload)
                    raise RuntimeError(message)

            output_tensors = []
            for i in range(result_count):
                out_desc = getattr(output_struct, str(i))
                out = rt.ranked_memref_to_numpy(ctypes.pointer(out_desc))
                tensor = (
                    torch.from_numpy(out)
                    if isinstance(out, np.ndarray)
                    else torch.tensor(out)
                )
                if graph._output_element_types[i] == "bf16":
                    tensor = tensor.view(torch.bfloat16)
                elif graph._output_element_types[i] == "complex<f16>":
                    tensor = tensor.view(torch.complex32)
                output_tensors.append(tensor)
            return output_tensors

        return exec_buddy_graph

    def _assemble_graph_outputs(self, graph, raw_outs: list) -> list:
        outs = list(raw_outs)
        output_strides = getattr(graph, "_output_strides", {})
        output_memory_formats = getattr(graph, "_output_memory_formats", {})
        uninitialized = getattr(graph, "_uninitialized_outputs", set())
        scalar_casters = getattr(graph, "_scalar_output_casters", {})
        non_tensor_outputs = getattr(graph, "_non_tensor_outputs", {})
        dynamic_index_outputs = getattr(graph, "_dynamic_index_outputs", set())
        for index in dynamic_index_outputs:
            out = outs[index]
            stride = (1, 1 if out.shape == (1, 0) else out.shape[0])
            if out.stride() != stride:
                outs[index] = out.T.contiguous().as_strided(out.shape, stride)
        for index, stride in output_strides.items():
            out = outs[index]
            if out.stride() != stride:
                outs[index] = torch.empty_strided(
                    out.shape,
                    stride,
                    dtype=out.dtype,
                    device=out.device,
                )
                if index not in uninitialized:
                    outs[index].copy_(out)
        for index, memory_format in output_memory_formats.items():
            if memory_format is not None:
                outs[index] = outs[index].contiguous(
                    memory_format=memory_format
                )
        for index, caster in scalar_casters.items():
            out = outs[index]
            outs[index] = caster(
                out.item() if isinstance(out, torch.Tensor) else out
            )
        for i, value in sorted(non_tensor_outputs.items()):
            outs.insert(i, value)
        return outs

    def dynamo_run(self):
        """
        A callable method that wraps around the `exec_buddy_graph` method.

        Returns:
            exec_buddy_graph: The function of the ahead-of-time compiled module,
            return for torchdynamo's call.
        """
        # Dynamo's graph break may import more than one graph.
        graph = self._imported_graphs[-1]
        tensor_outputs_count = getattr(graph, "_tensor_outputs_count", None)
        exec_list = (
            self._dynamo_run_for_graph(graph)
            if (
                tensor_outputs_count != 0
                or getattr(graph, "_has_runtime_assertions", False)
                or getattr(graph, "_runtime_assertion_messages", None)
            )
            else None
        )
        scalar_positions = getattr(graph, "_scalar_positions", set())

        def _run(*args):
            raw_outs = (
                exec_list(
                    *(
                        arg
                        for i, arg in enumerate(args)
                        if i not in scalar_positions
                    )
                )
                if exec_list is not None
                else []
            )
            return self._assemble_graph_outputs(graph, raw_outs)

        return _run


class TorchCompileBackend:
    """
    TorchDynamo backend wrapper for `torch.compile(backend=...)`.

    The backend callable signature is:
        backend(gm, example_inputs) -> callable
    """

    _is_buddy_compiler_backend = True

    def __init__(self, compiler: DynamoCompiler) -> None:
        self._compiler = compiler

    def __call__(
        self, gm: torch.fx.GraphModule, example_inputs: list[torch.Tensor]
    ):
        # Keep per-compile state bounded; torch.compile caches the returned
        # callable per-graph, so this is safe for common use.
        self._compiler._imported_graphs = []
        self._compiler._imported_params = {}
        return self._compiler._compile_fx(
            gm, list(example_inputs), return_type="buddy"
        )


def make_default_torch_backend() -> TorchCompileBackend:
    with contextlib.suppress(Exception):
        # Some builds do not eagerly expose `torch._inductor.lowering` as an
        # attribute. Inductor decompositions may access it via
        # `torch._inductor.lowering`, so import the submodule explicitly to
        # avoid runtime AttributeError.
        import torch._inductor.lowering  # noqa: F401

    from torch._inductor.decomposition import decompositions as inductor_decomp

    compiler = DynamoCompiler(
        primary_registry=tosa_ops_registry,
        aot_autograd_decomposition=inductor_decomp,
    )
    return TorchCompileBackend(compiler)


# Public default backend instance for `torch.compile(backend=...)`.
dynamo_compiler = make_default_torch_backend()
