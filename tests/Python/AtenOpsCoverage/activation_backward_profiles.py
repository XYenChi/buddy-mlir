"""CPU activation/loss gradient examples verified by real Buddy execution.

All factories call the exact schema named by their key. Out buffers are derived
from a real functional sibling and the requested mutable out operator is still
executed. No backend kernels or caller-supplied templates are replaced.
"""

import torch

VERIFIED_ACTIVATION_BACKWARD_OVERLOADS = frozenset(
    {
        "_log_softmax_backward_data.default",
        "_log_softmax_backward_data.out",
        "_prelu_kernel_backward.default",
        "_softmax_backward_data.default",
        "_softmax_backward_data.out",
        "gelu_backward.default",
        "gelu_backward.grad_input",
        "hardsigmoid_backward.default",
        "hardsigmoid_backward.grad_input",
        "hardswish_backward.default",
        "hardswish_backward.out",
        "huber_loss_backward.default",
        "huber_loss_backward.out",
        "infinitely_differentiable_gelu_backward.default",
        "logit_backward.default",
        "logit_backward.grad_input",
        "mish_backward.default",
        "mse_loss_backward.default",
        "mse_loss_backward.grad_input",
        "native_dropout_backward.default",
        "native_dropout_backward.out",
    }
)


def _values(base, dtype):
    def tensor(values):
        return torch.tensor(values, dtype=dtype)

    x = tensor([[-4.0, -3.0, -0.5], [0.5, 3.0, 4.0]])
    gradient = tensor([[-0.75, 0.5, 1.25], [0.25, -1.5, 0.875]])
    values = {
        "self": x,
        "grad": gradient,
        "grad_output": gradient,
        "grad_out": gradient,
        "approximate": "none",
    }
    if base == "logit_backward":
        values.update(
            self=tensor([[0.125, 0.25, 0.5], [0.75, 0.875, 0.5]]), eps=0.1
        )
    elif base in ("_softmax_backward_data", "_log_softmax_backward_data"):
        logits = tensor([[-0.75, 0.5, 1.25], [0.25, -1.5, 0.875]])
        output = (
            logits.softmax(1)
            if base == "_softmax_backward_data"
            else logits.log_softmax(1)
        )
        values.update(output=output, dim=1, input_dtype=dtype)
    elif base == "_prelu_kernel_backward":
        values["weight"] = tensor([0.125, 0.5, 1.25])
    elif base == "native_dropout_backward":
        values.update(
            mask=torch.tensor(
                [[True, False, True], [False, True, False]], dtype=torch.bool
            ),
            scale=2.0,
        )
    elif base in ("huber_loss_backward", "mse_loss_backward"):
        values.update(
            self=tensor([[-2.0, -0.5, 0.25], [0.5, 1.0, 3.0]]),
            target=tensor([[0.25, -0.25, 0.5], [-0.5, 0.75, 1.25]]),
            grad_output=tensor(0.7),
            reduction=1,
            delta=0.75,
        )
    return values


def _bind(schema, values):
    args, kwargs = [], {}
    for argument in schema.arguments:
        if argument.name in values:
            value = values[argument.name]
        elif argument.has_default_value():
            value = argument.default_value
        else:
            raise ValueError(
                f"Unknown activation-gradient argument: {argument.name}"
            )
        if argument.kwarg_only:
            kwargs[argument.name] = value
        else:
            args.append(value)
    return args, kwargs


def activation_backward_inputs(name, dtype=None):
    if name not in VERIFIED_ACTIVATION_BACKWARD_OVERLOADS:
        raise KeyError(name)
    dtype = torch.get_default_dtype() if dtype is None else dtype
    base, overload = name.split(".", 1)
    packet = getattr(torch.ops.aten, base)
    target = getattr(packet, overload)
    values = _values(base, dtype)
    outs = [
        argument for argument in target._schema.arguments if argument.is_out
    ]
    if outs:
        if len(outs) != 1:
            raise ValueError("Unexpected activation-gradient out schema")
        functional = packet.default
        args, kwargs = _bind(functional._schema, values)
        reference = functional(*args, **kwargs)
        if not isinstance(reference, torch.Tensor):
            raise ValueError("Expected one tensor from the functional sibling")
        values[outs[0].name] = torch.empty_like(reference)
    return _bind(target._schema, values)


def _factory(name):
    def provide():
        return activation_backward_inputs(name)

    return provide


def verified_activation_backward_templates():
    return {
        name: _factory(name) for name in VERIFIED_ACTIVATION_BACKWARD_OVERLOADS
    }
