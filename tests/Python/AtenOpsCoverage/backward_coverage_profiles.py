"""Additional CPU backward fixtures verified by graph lowering and strict JIT.

The operand factories below preserve the existing batch fixtures. Functional
variants share the input contract of their already-tested out counterpart;
gather/masked-select gradients use their existing curated forward operands.
No compiler policy or caller templates are mutated by this module.
"""

import torch
from activation_backward_profiles import verified_activation_backward_templates


# Existing fixture: test_aten_coverage_batch_001.py:435.
def _template_bce_backward_grad_input():
    inp = torch.tensor([0.5, 0.2], dtype=torch.float32)
    target = torch.tensor([1.0, 0.0], dtype=torch.float32)
    grad_output = torch.ones_like(inp)
    grad_input = torch.empty_like(inp)
    return [grad_output, inp, target], {"grad_input": grad_input}


# Existing fixture: test_aten_coverage_batch_003.py:110.
def _template_gather():
    x = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32)
    index = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
    return [x, 1, index], {}


# Existing fixture: test_aten_coverage_batch_005.py:723.
def _template_masked_select_default():
    x = torch.tensor([[0.0, 1.0, 0.0], [2.0, 0.0, 3.0]], dtype=torch.float32)
    mask = x > 0
    return [x, mask], {}


# Existing fixture: test_aten_coverage_batch_007.py:292.
def _loss_pair():
    inp = torch.tensor([0.2, -0.3], dtype=torch.float32)
    target = torch.tensor([0.1, 0.0], dtype=torch.float32)
    return inp, target


# Existing fixture: test_aten_coverage_batch_007.py:319.
def _template_silu_backward_grad_input():
    x = torch.tensor([0.5, -1.0], dtype=torch.float32)
    grad_output = torch.ones_like(x)
    grad_input = torch.empty_like(x)
    return [grad_output, x], {"grad_input": grad_input}


# Existing fixture: test_aten_coverage_batch_007.py:298.
def _template_smooth_l1_loss_backward_grad_input():
    inp, tgt = _loss_pair()
    grad_output = torch.ones_like(inp)
    grad_input = torch.empty_like(inp)
    return [grad_output, inp, tgt, 1, 1.0], {"grad_input": grad_input}


# Existing fixture: test_aten_coverage_batch_007.py:305.
def _template_soft_margin_loss_backward_grad_input():
    inp, tgt = _loss_pair()
    grad_output = torch.ones_like(inp)
    grad_input = torch.empty_like(inp)
    return [grad_output, inp, tgt, 1], {"grad_input": grad_input}


# Existing fixture: test_aten_coverage_batch_007.py:326.
def _template_softplus_backward_grad_input():
    x = torch.tensor([0.5, -0.5], dtype=torch.float32)
    grad_output = torch.ones_like(x)
    grad_input = torch.empty_like(x)
    return [grad_output, x, 1.0, 2.0], {"grad_input": grad_input}


# Existing fixture: test_aten_coverage_batch_007.py:312.
def _template_sigmoid_backward_grad_input():
    output = torch.sigmoid(torch.tensor([0.5, -0.5], dtype=torch.float32))
    grad_output = torch.ones_like(output)
    grad_input = torch.empty_like(output)
    return [grad_output, output], {"grad_input": grad_input}


# Existing fixture: test_aten_coverage_batch_008.py:277.
def _template_tanh_backward_grad_input():
    x = torch.tensor([[-1.0, 0.5], [2.0, -0.3]], dtype=torch.float32)
    output = torch.tanh(x)
    grad_output = torch.ones_like(output)
    grad_input = torch.empty_like(output)
    return [grad_output, output], {"grad_input": grad_input}


# Existing fixture: test_aten_coverage_batch_008.py:270.
def _template_threshold_backward_grad_input():
    x = torch.tensor([[-1.0, 0.5], [2.0, -0.3]], dtype=torch.float32)
    grad_output = torch.ones_like(x)
    grad_input = torch.empty_like(x)
    return [grad_output, x, 0.0], {"grad_input": grad_input}


def _functional_inputs(out_name, factory):
    def provide():
        packet, overload = out_name.split(".", 1)
        source = getattr(getattr(torch.ops.aten, packet), overload)
        output_names = {
            argument.name
            for argument in source._schema.arguments
            if argument.is_out
        }
        args, kwargs = factory()
        return args, {
            key: value
            for key, value in kwargs.items()
            if key not in output_names
        }

    return provide


def _gradient_like(value):
    return (
        (
            torch.arange(value.numel(), dtype=torch.float64)
            / max(value.numel(), 1)
            - 0.5
        )
        .to(value.dtype)
        .reshape(value.shape)
    )


def _gather_backward():
    args, kwargs = _template_gather()
    reference = torch.ops.aten.gather.default(*args, **kwargs)
    tensor, dim, index = args
    return [_gradient_like(reference), tensor, dim, index, False], {}


def _masked_select_backward():
    args, kwargs = _template_masked_select_default()
    reference = torch.ops.aten.masked_select.default(*args, **kwargs)
    tensor, mask = args
    return [_gradient_like(reference), tensor, mask], {}


def _fake_quant_cachemask_backward():
    gradient = torch.tensor([[-0.5, 0.75], [1.25, -2.0]])
    mask = torch.tensor([[True, False], [False, True]])
    return [gradient, mask], {}


def _masked_softmax_backward():
    logits = torch.tensor([[0.25, -1.0, 0.75], [1.25, 0.5, -2.0]])
    mask = torch.tensor([[True, False, False], [False, True, True]])
    output = torch.ops.aten._masked_softmax.default(logits, mask, 1, 2)
    return [_gradient_like(output), output, mask, 1], {}


def _masked_softmax_backward_out():
    args, _ = _masked_softmax_backward()
    return args, {"out": torch.empty_like(args[0])}


def _adaptive_avg_pool_backward(spatial_dims, out=False):
    source_shape, output_shape = (
        ((1, 2, 5, 7), (1, 2, 2, 3))
        if spatial_dims == 2
        else ((1, 2, 3, 5, 7), (1, 2, 2, 3, 4))
    )
    source = _gradient_like(torch.empty(source_shape))
    grad = _gradient_like(torch.empty(output_shape))
    return [grad, source], {"out": torch.empty_like(source)} if out else {}


def _embedding_dense_backward(composite=False):
    indices = torch.tensor([[1, 0, 1], [3, 1, 0]], dtype=torch.int64)
    grad = _gradient_like(torch.empty((2, 3, 4)))
    args = [grad, indices, 5, 0, True]
    if composite:
        args.append(False)
    return args, {}


def _antialias_backward_inputs():
    gradient = (
        torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4) - 7
    ) / 11
    return [gradient, [3, 4], [1, 2, 5, 7], False, None, None], {}


def _antialias_backward_out_inputs():
    args, _ = _antialias_backward_inputs()
    return args, {
        "grad_input": torch.full((1, 2, 5, 7), -17, dtype=args[0].dtype)
    }


def _nearest_backward_inputs(rank, out=False):
    shape = [1, 2, *([5, 7, 4][:rank])]
    output = [3, 4, 6][:rank]
    gradient = _gradient_like(torch.empty([*shape[:2], *output]))
    args = [gradient, output, shape, *([None] * rank)]
    return args, (
        {"grad_input": torch.full(shape, -17, dtype=gradient.dtype)}
        if out
        else {}
    )


def _interpolation_backward_inputs(rank, out=False):
    args, kwargs = _nearest_backward_inputs(rank, out)
    args.insert(3, False)
    return args, kwargs


def _padding_backward_inputs(family, rank, out=False):
    shape = (1, 2, 3, 5, 4)[0 : rank + 2]
    padding = [1, -1, -1, 2, 0, 1][: 2 * rank]
    source = _gradient_like(torch.empty(shape, dtype=torch.float32))
    forward = getattr(torch.ops.aten, f"{family}_pad{rank}d").default
    gradient = _gradient_like(forward(source, padding))
    args = [gradient, source, padding]
    return args, ({"grad_input": torch.full_like(source, -17)} if out else {})


def _indexed_pool_backward_inputs(family, rank, out=False):
    extent, winner = (6, 2) if family == "fractional_max_pool3d" else (5, 1)
    shape = [1, 2, *([extent] * rank)]
    source = torch.zeros(shape)
    source[(slice(None), slice(None), *([winner] * rank))] = 5
    forward = getattr(torch.ops.aten, family).default
    if family.startswith("adaptive"):
        pooled, indices = forward(source, [3] * rank)
        options = []
    elif family.startswith("fractional"):
        kernel = [3] * rank
        output = [3] * rank
        samples = torch.full((1, 2, rank), 0.5)
        pooled, indices = forward(source, kernel, output, samples)
        options = [kernel, output]
    else:
        options = [[3] * rank, [1] * rank, [1] * rank, [1] * rank, False]
        pooled, indices = forward(source, *options)
    gradient = _gradient_like(pooled)
    args = [gradient, source, *options, indices]
    return args, ({"grad_input": torch.full_like(source, -17)} if out else {})


def verified_backward_templates():
    """Return fresh factories; merge caller templates afterwards for priority."""
    return {
        **{
            f"{family}_backward.{overload}": (
                lambda family=family, rank=rank, out=overload == "grad_input": (
                    _indexed_pool_backward_inputs(family, rank, out)
                )
            )
            for family, rank in (
                ("adaptive_max_pool2d", 2),
                ("adaptive_max_pool3d", 3),
                ("fractional_max_pool2d", 2),
                ("fractional_max_pool3d", 3),
                ("max_pool2d_with_indices", 2),
                ("max_pool3d_with_indices", 3),
            )
            for overload in ("default", "grad_input")
        },
        **{
            f"{family}_pad{rank}d_backward.{overload}": (
                lambda family=family, rank=rank, out=overload == "grad_input": (
                    _padding_backward_inputs(family, rank, out)
                )
            )
            for family in ("reflection", "replication")
            for rank in (1, 2, 3)
            for overload in ("default", "grad_input")
        },
        **{
            f"{name}.{overload}": (
                lambda rank=rank, out=overload == "grad_input": (
                    _interpolation_backward_inputs(rank, out)
                )
            )
            for name, rank in {
                "upsample_linear1d_backward": 1,
                "upsample_bilinear2d_backward": 2,
                "upsample_trilinear3d_backward": 3,
                "upsample_bicubic2d_backward": 2,
            }.items()
            for overload in ("default", "grad_input")
        },
        **{
            f"{prefix}{rank}d_backward.{overload}": (
                lambda rank=rank, out=overload == "grad_input": (
                    _nearest_backward_inputs(rank, out)
                )
            )
            for prefix in ("upsample_nearest", "_upsample_nearest_exact")
            for rank in (1, 2, 3)
            for overload in ("default", "grad_input")
        },
        **{
            f"_upsample_{family}2d_aa_backward.default": _antialias_backward_inputs
            for family in ("bilinear", "bicubic", "lanczos")
        },
        **{
            f"_upsample_{family}2d_aa_backward.grad_input": _antialias_backward_out_inputs
            for family in ("bilinear", "bicubic", "lanczos")
        },
        **verified_activation_backward_templates(),
        "_adaptive_avg_pool2d_backward.default": lambda: (
            _adaptive_avg_pool_backward(2)
        ),
        "_adaptive_avg_pool2d_backward.out": lambda: (
            _adaptive_avg_pool_backward(2, out=True)
        ),
        "_adaptive_avg_pool3d_backward.default": lambda: (
            _adaptive_avg_pool_backward(3)
        ),
        "embedding_dense_backward.default": _embedding_dense_backward,
        "embedding_backward.default": lambda: _embedding_dense_backward(
            composite=True
        ),
        "_masked_softmax_backward.default": _masked_softmax_backward,
        "_masked_softmax_backward.out": _masked_softmax_backward_out,
        "fake_quantize_per_channel_affine_cachemask_backward.default": (
            _fake_quant_cachemask_backward
        ),
        "fake_quantize_per_tensor_affine_cachemask_backward.default": (
            _fake_quant_cachemask_backward
        ),
        "binary_cross_entropy_backward.default": _functional_inputs(
            "binary_cross_entropy_backward.grad_input",
            _template_bce_backward_grad_input,
        ),
        "gather_backward.default": _gather_backward,
        "masked_select_backward.default": _masked_select_backward,
        "sigmoid_backward.default": _functional_inputs(
            "sigmoid_backward.grad_input", _template_sigmoid_backward_grad_input
        ),
        "silu_backward.default": _functional_inputs(
            "silu_backward.grad_input", _template_silu_backward_grad_input
        ),
        "smooth_l1_loss_backward.default": _functional_inputs(
            "smooth_l1_loss_backward.grad_input",
            _template_smooth_l1_loss_backward_grad_input,
        ),
        "soft_margin_loss_backward.default": _functional_inputs(
            "soft_margin_loss_backward.grad_input",
            _template_soft_margin_loss_backward_grad_input,
        ),
        "softplus_backward.default": _functional_inputs(
            "softplus_backward.grad_input",
            _template_softplus_backward_grad_input,
        ),
        "tanh_backward.default": _functional_inputs(
            "tanh_backward.grad_input", _template_tanh_backward_grad_input
        ),
        "tanh_backward.grad_input": _template_tanh_backward_grad_input,
        "threshold_backward.default": _functional_inputs(
            "threshold_backward.grad_input",
            _template_threshold_backward_grad_input,
        ),
        "threshold_backward.grad_input": _template_threshold_backward_grad_input,
    }


VERIFIED_BACKWARD_OVERLOADS = frozenset(verified_backward_templates())
