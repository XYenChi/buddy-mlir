# ===- amp_decompositions.py --------------------------------------------------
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
# CPU AMP list unscale through ordinary tensor operations and real mutation.
#
# ===---------------------------------------------------------------------------

import copy

import torch


def _check_buffers(gradients, found_inf, inv_scale):
    if not gradients:
        return
    if found_inf.device.type != "cpu" or inv_scale.device.type != "cpu":
        raise NotImplementedError(
            "Buddy AMP decomposition currently requires CPU"
        )
    if found_inf.numel() != 1 or inv_scale.numel() != 1:
        raise RuntimeError("AMP found_inf and inv_scale must have one element")
    if found_inf.dtype != torch.float32 or inv_scale.dtype != torch.float32:
        raise RuntimeError("AMP found_inf and inv_scale must be float tensors")
    for gradient in gradients:
        if gradient.device.type != "cpu" or gradient.layout != torch.strided:
            raise NotImplementedError(
                "AMP gradients must be strided CPU tensors"
            )
        if gradient.dtype not in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        ):
            raise RuntimeError("AMP gradients require a CPU floating dtype")


def _amp_unscale_inplace(self, found_inf, inv_scale):
    gradients = self
    _check_buffers(gradients, found_inf, inv_scale)
    for gradient in gradients:
        # CPU loops perform no work on an empty gradient.
        if gradient.numel() == 0:
            continue
        # Snapshot before changing found_inf; entries may alias each other.
        work = gradient.clone()
        if gradient.dtype in (torch.float16, torch.bfloat16):
            work = work.to(torch.float32)
        bad = torch.logical_not(torch.isfinite(work).all())
        found_inf.copy_(torch.where(bad, torch.ones_like(found_inf), found_inf))
        # Read scale after the flag update, as the CPU per-element kernel does.
        scale = inv_scale.reshape(())
        value = torch.where(scale == 1.0, work, work * scale)
        gradient.copy_(value.to(gradient.dtype))
    return None


def _amp_unscale(self, found_inf, inv_scale):
    gradients = self
    _check_buffers(gradients, found_inf, inv_scale)
    flag = found_inf.clone()
    result = []
    for gradient in gradients:
        if gradient.numel() == 0:
            result.append(gradient.clone())
            continue
        work = gradient
        if gradient.dtype in (torch.float16, torch.bfloat16):
            work = work.to(torch.float32)
        bad = torch.logical_not(torch.isfinite(work).all())
        flag = torch.where(bad, torch.ones_like(flag), flag)
        scale = inv_scale.reshape(())
        value = torch.where(scale == 1.0, work, work * scale)
        result.append(value.to(gradient.dtype))
    return result, flag


def _amp_update_scale(
    self,
    growth_tracker,
    found_inf,
    scale_growth_factor,
    scale_backoff_factor,
    growth_interval,
):
    has_inf = (found_inf != 0).reshape(self.shape)
    backoff_scale = self * scale_backoff_factor
    successful = growth_tracker + 1
    hit_interval = successful == growth_interval
    grown_candidate = self * scale_growth_factor
    grown_scale = torch.where(
        torch.isfinite(grown_candidate), grown_candidate, self
    )
    no_inf_scale = torch.where(
        hit_interval.reshape(self.shape), grown_scale, self
    )
    scale_out = torch.where(has_inf, backoff_scale, no_inf_scale)
    no_inf_tracker = torch.where(
        hit_interval, torch.zeros_like(growth_tracker), successful
    )
    tracker_out = torch.where(
        has_inf.reshape(growth_tracker.shape),
        torch.zeros_like(growth_tracker),
        no_inf_tracker,
    )
    return scale_out, tracker_out


def _amp_update_scale_inplace(
    self,
    growth_tracker,
    found_inf,
    scale_growth_factor,
    scale_backoff_factor,
    growth_interval,
):
    scale_out, tracker_out = _amp_update_scale(
        self,
        growth_tracker,
        found_inf,
        scale_growth_factor,
        scale_backoff_factor,
        growth_interval,
    )
    self.copy_(scale_out)
    growth_tracker.copy_(tracker_out)
    return self


def _amp_update_scale_out(
    self,
    growth_tracker,
    found_inf,
    scale_growth_factor,
    scale_backoff_factor,
    growth_interval,
    *,
    out,
):
    scale_out, tracker_out = _amp_update_scale(
        self,
        growth_tracker,
        found_inf,
        scale_growth_factor,
        scale_backoff_factor,
        growth_interval,
    )
    growth_tracker.copy_(tracker_out)
    out.copy_(scale_out)
    return out


def amp_decompositions(overrides=None):
    decompositions = {}
    for name, overload, implementation in (
        ("_amp_foreach_non_finite_check_and_unscale", "default", _amp_unscale),
        (
            "_amp_foreach_non_finite_check_and_unscale_",
            "default",
            _amp_unscale_inplace,
        ),
        ("_amp_update_scale", "default", _amp_update_scale),
        ("_amp_update_scale", "out", _amp_update_scale_out),
        ("_amp_update_scale_", "default", _amp_update_scale_inplace),
    ):
        packet = getattr(torch.ops.aten, name, None)
        target = getattr(packet, overload, None) if packet is not None else None
        if target is not None:
            decompositions[target] = implementation
    if overrides is not None:
        decompositions.update(overrides)
    return decompositions


def _example(value):
    if isinstance(value, torch.fx.Node):
        return value.meta.get("example_value", value.meta.get("val"))
    return value


def _validate_aliases(node):
    gradients = node.args[0] if node.args else node.kwargs["self"]
    found_inf = _example(
        node.args[1] if len(node.args) > 1 else node.kwargs["found_inf"]
    )
    inv_scale = _example(
        node.args[2] if len(node.args) > 2 else node.kwargs["inv_scale"]
    )
    gradients = [_example(value) for value in gradients]
    if not gradients:
        return
    scalars = (found_inf, inv_scale)
    if not all(
        isinstance(value, torch.Tensor) for value in (*gradients, *scalars)
    ):
        raise NotImplementedError(
            "AMP requires static TensorList example metadata"
        )
    if torch._C._is_alias_of(found_inf, inv_scale):
        raise NotImplementedError("AMP scalar buffers must not alias")
    for index, gradient in enumerate(gradients):
        if any(torch._C._is_alias_of(gradient, scalar) for scalar in scalars):
            raise NotImplementedError(
                "AMP scalar buffers must not alias gradients"
            )
        if any(
            previous is not gradient
            and torch._C._is_alias_of(previous, gradient)
            for previous in gradients[:index]
        ):
            raise NotImplementedError(
                "AMP supports repeated tensors, not overlapping views"
            )
        span = 1
        for stride, size in sorted(zip(gradient.stride(), gradient.shape)):
            if size > 1:
                if stride < span and gradient.numel():
                    raise NotImplementedError(
                        "AMP gradient cannot overlap internally"
                    )
                span = stride * size


def prepare_amp_graph(gm, decompositions):
    """Expand AMP mutation before ATen functionalization loses list aliases.

    Use the same default table identities to preserve explicit caller overrides.
    Return a new GraphModule; the caller's FX graph remains unchanged.
    """
    defaults = amp_decompositions()
    functional = getattr(
        getattr(
            torch.ops.aten, "_amp_foreach_non_finite_check_and_unscale", None
        ),
        "default",
        None,
    )
    if functional is None or decompositions.get(functional) is not _amp_unscale:
        return gm
    replacements = {}
    for node in gm.graph.nodes:
        if (
            node.op == "call_function"
            and node.target in defaults
            and decompositions.get(node.target) is defaults[node.target]
        ):
            _validate_aliases(node)
            replacements[node.name] = defaults[node.target]
    if not replacements:
        return gm
    graph = copy.deepcopy(gm.graph)
    for node in graph.nodes:
        if node.name in replacements:
            node.target = replacements[node.name]
    return torch.fx.GraphModule(gm, graph)


def amp_functional_graph(gm):
    """The pre-AOT graph still identifies the original functional operation."""
    return any(
        node.op == "call_function" and node.target is _amp_unscale
        for node in gm.graph.nodes
    )


def _non_overlapping_dense(value):
    sizes, strides = tuple(value.shape), tuple(value.stride())
    if not all(isinstance(item, int) for item in (*sizes, *strides)):
        return False
    if 0 in sizes:
        return True
    expected_stride = 1
    for stride, size in sorted(zip(strides, sizes)):
        if size > 1:
            if stride != expected_stride:
                return False
            expected_stride *= size
    return True


def amp_output_strides(gm, *, operation_names=None):
    """Read flat AOT output positions and their original FakeTensor layout."""
    output = next(iter(gm.graph.find_nodes(op="output")))
    raw_args = output.args[0]
    items = raw_args if isinstance(raw_args, (list, tuple)) else (raw_args,)
    layouts = []
    for node in items:
        if node is None:
            continue
        value = _example(node)
        operation = getattr(getattr(node, "target", None), "__name__", None)
        layout = None
        if (
            (operation_names is None or operation in operation_names)
            and isinstance(value, torch.Tensor)
            and _non_overlapping_dense(value)
        ):
            layout = tuple(value.stride())
        layouts.append(layout)
    return layouts


def restore_amp_output_strides(outputs, layouts):
    """Repack JIT values without changing arithmetic or aliasing inputs."""
    outputs = list(outputs)
    for index, strides in enumerate(layouts):
        if (
            strides is not None
            and index < len(outputs)
            and isinstance(outputs[index], torch.Tensor)
            and outputs[index].stride() != strides
        ):
            value = outputs[index]
            restored = torch.empty_strided(
                value.shape, strides, dtype=value.dtype, device=value.device
            )
            restored.copy_(value)
            outputs[index] = restored
    return outputs
