# ===- optimizer_decompositions.py --------------------------------------------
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
# Pure CPU functional and in-place fused-optimizer decompositions.
#
# The scalar state-step path retains the CPU kernel's float-to-double
# conversion. Low-precision parameters accumulate in float32 and round only at
# output stores.
#
# ===---------------------------------------------------------------------------

import copy

import torch
import torch._prims  # noqa: F401

_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _validate(params, grads, states, grad_scale, found_inf):
    if len(grads) != len(params):
        raise RuntimeError(
            "optimizer gradients must match parameter list length"
        )
    if any(len(state) != len(params) for state in states):
        raise RuntimeError("optimizer state lists must match parameters")
    for index, param in enumerate(params):
        if param.device.type != "cpu" or param.dtype not in _DTYPES:
            raise NotImplementedError(
                "fused optimizer requires CPU floating parameters"
            )
        for value in (param, grads[index], *(state[index] for state in states)):
            if (
                value.device.type != "cpu"
                or value.dtype != param.dtype
                or value.shape != param.shape
                or not value.is_contiguous()
            ):
                raise NotImplementedError(
                    "fused optimizer requires matching contiguous tensors"
                )
    for value in (grad_scale, found_inf):
        if value is not None and (
            value.device.type != "cpu"
            or value.dtype != torch.float32
            or value.numel() != 1
        ):
            raise NotImplementedError(
                "optimizer AMP scalar requires one CPU float32 element"
            )


def _check_learning_rate(value):
    if isinstance(value, torch.Tensor) and (
        value.device.type != "cpu" or value.numel() != 1 or value.is_complex()
    ):
        raise NotImplementedError(
            "optimizer learning rate requires a real CPU scalar"
        )


def _work(value):
    return (
        value.to(torch.float32)
        if value.dtype in (torch.float16, torch.bfloat16)
        else value
    )


def _scalar(value, like, dtype=None):
    dtype = dtype or like.dtype
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu" or value.numel() != 1:
            raise NotImplementedError(
                "optimizer learning rate requires a CPU scalar"
            )
        # Tensor-lr overloads call item<double>() before casting to opmath.
        # The intermediate double matters for large integral learning rates.
        return value.to(torch.float64).to(dtype).reshape(())
    return torch.scalar_tensor(value, dtype=dtype, device="cpu")


def _store(old, new, found_inf):
    new = new.to(old.dtype)
    return (
        torch.where(found_inf.reshape(()) == 1, old, new)
        if found_inf is not None
        else new
    )


def _fma(first, second, third):
    lhs = first.expand_as(third)
    rhs = second.expand_as(third)
    if hasattr(torch.ops.prims, "fma"):
        return torch.ops.prims.fma.default(lhs, rhs, third)
    return lhs * rhs + third


def fused_adagrad(
    self,
    grads,
    state_sums,
    state_steps,
    *,
    lr,
    lr_decay,
    weight_decay,
    eps,
    maximize,
    grad_scale=None,
    found_inf=None,
):
    params = self
    _check_learning_rate(lr)
    if not params and isinstance(lr, torch.Tensor):
        raise NotImplementedError(
            "empty Adagrad Tensor-lr has an inconsistent CPU return structure"
        )
    _validate(params, grads, [state_sums], grad_scale, found_inf)
    if len(state_steps) != len(params):
        raise RuntimeError("optimizer steps must match parameter list length")
    params_out, grads_out, sums_out = [], [], []
    for param, gradient, state_sum, step in zip(
        params, grads, state_sums, state_steps
    ):
        if step.device.type != "cpu" or step.numel() != 1 or step.is_complex():
            raise NotImplementedError(
                "Adagrad requires a CPU scalar state step"
            )
        if param.numel() == 0:
            params_out.append(param.clone())
            grads_out.append(gradient.clone())
            sums_out.append(state_sum.clone())
            continue
        work, grad, total = _work(param), _work(gradient), _work(state_sum)
        if grad_scale is not None:
            grad = grad / _scalar(grad_scale, work)
        grad_out = grad.to(param.dtype).clone()
        update_grad = -grad if maximize else grad
        if weight_decay != 0:
            update_grad = _fma(work, _scalar(weight_decay, work), update_grad)
        total = _fma(update_grad, update_grad, total)
        # Native uses step.item<float>() and computes clr in C++ double.
        step_double = step.to(torch.float32).to(torch.float64).reshape(())
        lr_double = _scalar(lr, work, torch.float64)
        clr = (lr_double / (1.0 + (step_double - 1.0) * lr_decay)).to(
            work.dtype
        )
        updated = work - clr * update_grad / (
            torch.sqrt(total) + _scalar(eps, work)
        )
        params_out.append(_store(param, updated, found_inf))
        grads_out.append(_store(gradient, grad_out, found_inf))
        sums_out.append(_store(state_sum, total, found_inf))
    return (
        params_out,
        grads_out,
        sums_out,
        [step.clone() for step in state_steps],
    )


def fused_sgd(
    self,
    grads,
    momentum_buffer_list,
    *,
    weight_decay,
    momentum,
    lr,
    dampening,
    nesterov,
    maximize,
    is_first_step,
    grad_scale=None,
    found_inf=None,
):
    params = self
    _check_learning_rate(lr)
    _validate(
        params,
        grads,
        [momentum_buffer_list] if momentum != 0 else [],
        grad_scale,
        found_inf,
    )
    params_out, grads_out = [], []
    buffers_out = [buffer.clone() for buffer in momentum_buffer_list]
    for index, (param, gradient) in enumerate(zip(params, grads)):
        if param.numel() == 0:
            params_out.append(param.clone())
            grads_out.append(gradient.clone())
            continue
        work, grad = _work(param), _work(gradient)
        if grad_scale is not None:
            grad = grad / _scalar(grad_scale, work)
        grad_out = grad.to(param.dtype).clone()
        update_grad = -grad if maximize else grad
        if weight_decay != 0:
            update_grad = _fma(work, _scalar(weight_decay, work), update_grad)
        if momentum != 0:
            old_buffer = momentum_buffer_list[index]
            buffer = (
                update_grad
                if is_first_step
                else _fma(
                    _work(old_buffer),
                    _scalar(momentum, work),
                    update_grad * _scalar(1.0 - dampening, work),
                )
            )
            buffers_out[index] = _store(old_buffer, buffer, found_inf)
            update_grad = (
                _fma(buffer, _scalar(momentum, work), update_grad)
                if nesterov
                else buffer
            )
        updated = _fma(update_grad, -_scalar(lr, work), work)
        params_out.append(_store(param, updated, found_inf))
        grads_out.append(_store(gradient, grad_out, found_inf))
    return params_out, grads_out, buffers_out


def _fused_adam(
    self,
    grads,
    exp_avgs,
    exp_avg_sqs,
    max_exp_avg_sqs,
    state_steps,
    *,
    lr,
    beta1,
    beta2,
    weight_decay,
    eps,
    amsgrad,
    maximize,
    decoupled_weight_decay,
    grad_scale=None,
    found_inf=None,
):
    params = self
    _check_learning_rate(lr)
    states = [exp_avgs, exp_avg_sqs]
    if amsgrad:
        states.append(max_exp_avg_sqs)
    elif max_exp_avg_sqs:
        raise RuntimeError(
            "Adam requires an empty max_exp_avg_sqs without AMSGrad"
        )
    if not params and not isinstance(lr, torch.Tensor):
        raise NotImplementedError(
            "Empty float-lr Adam has no CPU dispatch tensor"
        )
    _validate(params, grads, states, grad_scale, found_inf)
    if len(state_steps) != len(params):
        raise RuntimeError("optimizer steps must match parameter list length")

    params_out, grads_out, means_out, variances_out, maxima_out = (
        [],
        [],
        [],
        [],
        [],
    )
    for index, (param, gradient, mean, variance, step) in enumerate(
        zip(params, grads, exp_avgs, exp_avg_sqs, state_steps)
    ):
        if step.device.type != "cpu" or step.numel() != 1 or step.is_complex():
            raise NotImplementedError("Adam requires a CPU scalar state step")
        if param.numel() == 0:
            params_out.append(param.clone())
            grads_out.append(gradient.clone())
            means_out.append(mean.clone())
            variances_out.append(variance.clone())
            if amsgrad:
                maxima_out.append(max_exp_avg_sqs[index].clone())
            continue

        work, grad = _work(param), _work(gradient)
        mean_work, variance_work = _work(mean), _work(variance)
        if grad_scale is not None:
            grad = grad / _scalar(grad_scale, work)
        grad_out = grad.to(param.dtype).clone()
        if maximize:
            grad = -grad
        lr_double = _scalar(lr, work, torch.float64)
        if weight_decay != 0:
            if decoupled_weight_decay:
                decay = (1.0 - lr_double * weight_decay).to(work.dtype)
                work = work * decay
            else:
                grad = grad + work * _scalar(weight_decay, work)

        # Compute bias correction in double after the CPU step's f32 read.
        step_double = step.to(torch.float32).to(torch.float64).reshape(())
        beta1_double = _scalar(beta1, work, torch.float64)
        beta2_double = _scalar(beta2, work, torch.float64)
        correction1 = 1.0 - torch.pow(beta1_double, step_double)
        correction2 = 1.0 - torch.pow(beta2_double, step_double)
        step_size = (lr_double / correction1).to(work.dtype)
        sqrt_correction2 = torch.sqrt(correction2).to(work.dtype)

        weight = _scalar(1.0 - beta1, work)
        delta = grad - mean_work
        if abs(1.0 - beta1) < 0.5:
            mean_work = _fma(weight, delta, mean_work)
        else:
            mean_work = _fma(weight - 1.0, delta, grad)
        weighted_grad = _scalar(1.0 - beta2, work) * grad
        variance_work = _fma(
            weighted_grad, grad, variance_work * _scalar(beta2, work)
        )
        variance_for_denom = variance_work
        if amsgrad:
            previous_max = max_exp_avg_sqs[index]
            variance_for_denom = torch.maximum(
                _work(previous_max), variance_work
            )
            maxima_out.append(
                _store(previous_max, variance_for_denom, found_inf)
            )
        denominator = torch.sqrt(
            variance_for_denom
        ) / sqrt_correction2 + _scalar(eps, work)
        params_out.append(
            _store(param, work - step_size * mean_work / denominator, found_inf)
        )
        grads_out.append(_store(gradient, grad_out, found_inf))
        means_out.append(_store(mean, mean_work, found_inf))
        variances_out.append(_store(variance, variance_work, found_inf))

    return params_out, grads_out, means_out, variances_out, maxima_out


def fused_adam(*args, **kwargs):
    return _fused_adam(*args, decoupled_weight_decay=False, **kwargs)


def fused_adamw(*args, **kwargs):
    return _fused_adam(*args, decoupled_weight_decay=True, **kwargs)


def _make_inplace_optimizer(functional_fn, mutated_arg_positions):
    def _inplace(*args, **kwargs):
        outs = functional_fn(*args, **kwargs)
        for out_index, arg_index in enumerate(mutated_arg_positions):
            for dst, src in zip(args[arg_index], outs[out_index]):
                dst.copy_(src)
        return None

    return _inplace


def _make_out_optimizer(functional_fn, out_names):
    def _out_fn(*args, **kwargs):
        out_targets = kwargs.pop("out", None)
        named_outs = [kwargs.pop(name, None) for name in out_names]
        computed = functional_fn(*args, **kwargs)
        if out_targets is None:
            out_targets = tuple(named_outs)
        for dst_list, src_list in zip(out_targets, computed):
            if dst_list is not None:
                for dst, src in zip(dst_list, src_list):
                    dst.copy_(src)
        return tuple(
            dst_list if dst_list is not None else src_list
            for dst_list, src_list in zip(out_targets, computed)
        )

    return _out_fn


_OPTIMIZER_SPECS = (
    (
        "_fused_adagrad",
        fused_adagrad,
        (0, 1, 2, 3),
        ("self_out", "grads_out", "state_sums_out", "state_steps_out"),
    ),
    (
        "_fused_adam",
        fused_adam,
        (0, 1, 2, 3, 4),
        (
            "self_out",
            "grads_out",
            "exp_avgs_out",
            "exp_avg_sqs_out",
            "max_exp_avg_sqs_out",
        ),
    ),
    (
        "_fused_adamw",
        fused_adamw,
        (0, 1, 2, 3, 4),
        (
            "self_out",
            "grads_out",
            "exp_avgs_out",
            "exp_avg_sqs_out",
            "max_exp_avg_sqs_out",
        ),
    ),
    (
        "_fused_sgd",
        fused_sgd,
        (0, 1, 2),
        ("self_out", "grads_out", "momentum_buffer_list_out"),
    ),
)


def optimizer_decompositions():
    result = {}
    for name, implementation, _, _ in _OPTIMIZER_SPECS:
        packet = getattr(torch.ops.aten, name, None)
        for overload in ("default", "tensor_lr"):
            target = (
                getattr(packet, overload, None) if packet is not None else None
            )
            if target is not None:
                result[target] = implementation
    return result


def prepare_optimizer_graph(gm, decompositions):
    """Rewrite fused CPU optimizer nodes prior to AOT functionalization."""
    defaults = optimizer_decompositions()
    pre_aot_rewrites = {}
    for name, implementation, mutated_pos, out_names in _OPTIMIZER_SPECS:
        packet = getattr(torch.ops.aten, name, None)
        inplace_packet = getattr(torch.ops.aten, name + "_", None)
        for overload in ("default", "tensor_lr"):
            func_target = (
                getattr(packet, overload, None) if packet is not None else None
            )
            if func_target is not None and decompositions.get(
                func_target
            ) is defaults.get(func_target):
                pre_aot_rewrites[func_target] = implementation
                inplace_target = (
                    getattr(inplace_packet, overload, None)
                    if inplace_packet is not None
                    else None
                )
                if inplace_target is not None:
                    pre_aot_rewrites[inplace_target] = _make_inplace_optimizer(
                        implementation, mutated_pos
                    )
        for out_overload in ("out", "tensor_lr_out"):
            out_target = (
                getattr(packet, out_overload, None)
                if packet is not None
                else None
            )
            if out_target is not None:
                pre_aot_rewrites[out_target] = _make_out_optimizer(
                    implementation, out_names
                )

    replacements = {
        node.name: pre_aot_rewrites[node.target]
        for node in gm.graph.nodes
        if node.op == "call_function" and node.target in pre_aot_rewrites
    }
    if not replacements:
        return gm
    graph = copy.deepcopy(gm.graph)
    for node in graph.nodes:
        if node.name in replacements:
            node.target = replacements[node.name]
    return torch.fx.GraphModule(gm, graph)
