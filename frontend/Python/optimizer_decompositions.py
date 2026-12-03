"""Pure CPU functional fused-optimizer decompositions.

The scalar state-step path retains the CPU kernel's float-to-double conversion.
Low precision parameters accumulate in float and round only at output stores.
Only contiguous CPU inputs are supported: this matches the native kernel layout.
"""

import torch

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
    return torch.ops.prims.fma.default(
        first.expand_as(third), second.expand_as(third), third
    )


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


def optimizer_decompositions():
    result = {}
    for name, implementation in (
        ("_fused_adagrad", fused_adagrad),
        ("_fused_sgd", fused_sgd),
    ):
        packet = getattr(torch.ops.aten, name, None)
        for overload in ("default", "tensor_lr"):
            target = (
                getattr(packet, overload, None) if packet is not None else None
            )
            if target is not None:
                result[target] = implementation
    return result


def prepare_optimizer_graph(gm, decompositions):
    """Avoid CPU fused Tensor-lr functionalization before decomposition."""
    import copy

    defaults = optimizer_decompositions()
    replacements = {
        node.name: defaults[node.target]
        for node in gm.graph.nodes
        if node.op == "call_function"
        and node.target in defaults
        and decompositions.get(node.target) is defaults[node.target]
    }
    if not replacements:
        return gm
    graph = copy.deepcopy(gm.graph)
    for node in graph.nodes:
        if node.name in replacements:
            node.target = replacements[node.name]
    return torch.fx.GraphModule(gm, graph)
