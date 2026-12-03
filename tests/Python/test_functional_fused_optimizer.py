# RUN: %PYTHON %s | FileCheck %s
# CHECK: FUNCTIONAL_FUSED_OPTIMIZER_PASS kernels=96 calls=192
# CHECK: FUNCTIONAL_FUSED_OPTIMIZER_FMA_PASS kernels=40 calls=80

import argparse

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from buddy.compiler.ops import tosa

NAMES = [
    "_fused_adagrad.default",
    "_fused_adagrad.tensor_lr",
    "_fused_sgd.default",
    "_fused_sgd.tensor_lr",
]


def factory(name, dtype):
    params = [
        torch.tensor([0.4, -0.2, 0.9], dtype=dtype),
        torch.tensor([[1.0, -2.0], [0.5, 0.25]], dtype=dtype),
    ]
    grads = [
        torch.tensor([0.3, -0.4, 0.2], dtype=dtype),
        torch.tensor([[0.1, 0.2], [-0.3, 0.4]], dtype=dtype),
    ]
    if name.startswith("_fused_adagrad"):
        return [
            params,
            grads,
            [torch.full_like(x, 0.2) for x in params],
            [torch.tensor(3.0), torch.tensor(4.0)],
        ], {
            "lr": torch.tensor(0.03) if "tensor_lr" in name else 0.03,
            "lr_decay": 0.01,
            "weight_decay": 0.02,
            "eps": 1e-6,
            "maximize": False,
        }
    return [params, grads, [torch.full_like(x, 0.1) for x in params]], {
        "weight_decay": 0.02,
        "momentum": 0.9,
        "lr": torch.tensor(0.03) if "tensor_lr" in name else 0.03,
        "dampening": 0.0,
        "nesterov": True,
        "maximize": False,
        "is_first_step": False,
    }


def equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, equal_nan=True)
        assert actual.stride() == expected.stride()
    elif isinstance(expected, (list, tuple)):
        assert type(actual) is type(expected) and len(actual) == len(expected)
        for a, b in zip(actual, expected):
            equal(a, b)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            equal(actual[key], expected[key])
    else:
        assert actual == expected


def check(smoke=False):
    kernels = calls = 0
    for dtype in (
        [torch.float32]
        if smoke
        else [torch.float16, torch.bfloat16, torch.float32, torch.float64]
    ):
        for name in NAMES:
            for case in (
                ["finite"]
                if smoke
                else [
                    "finite",
                    "maximize",
                    "amp",
                    "skip",
                    "first",
                    "no_momentum",
                    "vector",
                ]
            ):
                if "adagrad" in name and case in ("first", "no_momentum"):
                    continue
                target = getattr(
                    getattr(torch.ops.aten, name.split(".")[0]),
                    name.split(".")[1],
                )

                def make(target):
                    def call(*args, **kwargs):
                        return target(*args, **kwargs)

                    return call

                torch._dynamo.reset()
                compiler = DynamoCompiler(primary_registry=tosa.ops_registry)
                compiled = torch.compile(
                    make(target),
                    backend=TorchCompileBackend(compiler),
                    fullgraph=True,
                )
                for profile in (0, 1):

                    def inputs(
                        name=name, dtype=dtype, profile=profile, case=case
                    ):
                        args, kwargs = factory(name, dtype)
                        if profile:
                            for tensor in [*args[0], *args[1]]:
                                tensor.mul_(-0.75).add_(0.125)
                            if isinstance(kwargs["lr"], torch.Tensor):
                                kwargs["lr"].mul_(0.7)
                        if case == "maximize":
                            kwargs["maximize"] = True
                        if case in ("amp", "skip"):
                            kwargs["grad_scale"] = torch.tensor(
                                3.3 if case == "amp" else 0.0
                            )
                            kwargs["found_inf"] = torch.tensor(
                                0.0 if case == "amp" else 1.0
                            )
                        if case == "first":
                            kwargs["is_first_step"] = True
                        if case == "no_momentum":
                            kwargs.update(momentum=0.0, nesterov=False)
                            args[2] = []
                        if case == "vector":
                            for i, values in enumerate(args):
                                if "adagrad" in name and i == 3:
                                    continue
                                args[i] = [
                                    torch.linspace(
                                        0.2 + profile * 0.1,
                                        0.8,
                                        65,
                                        dtype=dtype,
                                    )
                                    for _ in values
                                ]
                        return args, kwargs

                    reference_args, reference_kwargs = inputs()
                    actual_args, actual_kwargs = inputs()
                    expected = target(*reference_args, **reference_kwargs)
                    actual = compiled(*actual_args, **actual_kwargs)
                    equal(actual, expected)
                    equal(
                        (actual_args, actual_kwargs),
                        (reference_args, reference_kwargs),
                    )
                    assert len(compiler._imported_graphs) == 1
                    for output_list, input_list in zip(actual, actual_args):
                        for output, operand in zip(output_list, input_list):
                            if output.numel():
                                assert not torch._C._is_alias_of(
                                    output, operand
                                )
                    calls += 1
                kernels += 1
                print(
                    f"FUNCTIONAL_FUSED_OPTIMIZER_CASE_PASS {name} {dtype} {case} calls=2",
                    flush=True,
                )
    print(
        f"FUNCTIONAL_FUSED_OPTIMIZER_PASS kernels={kernels} calls={calls}",
        flush=True,
    )


def check_fma():
    kernels = calls = 0
    for dtype, base_power in [(torch.float32, 13), (torch.float64, 27)]:
        for name in NAMES:
            target = getattr(
                getattr(torch.ops.aten, name.split(".")[0]), name.split(".")[1]
            )
            cases = (
                ["weight", "sum"]
                if "adagrad" in name
                else ["weight", "momentum", "update"]
            )
            for case in cases:
                for size in [1, 65]:

                    def make(target):
                        def call(*args, **kwargs):
                            return target(*args, **kwargs)

                        return call

                    torch._dynamo.reset()
                    compiler = DynamoCompiler(
                        primary_registry=tosa.ops_registry
                    )
                    compiled = torch.compile(
                        make(target),
                        backend=TorchCompileBackend(compiler),
                        fullgraph=True,
                    )
                    for profile in [0, 1]:

                        def inputs(
                            name=name,
                            dtype=dtype,
                            base_power=base_power,
                            case=case,
                            profile=profile,
                            size=size,
                        ):
                            power = base_power + profile
                            a, b = 1.0 + 2.0**-power, 1.0 - 2.0**-power
                            param, grad = a, -1.0
                            if "adagrad" in name:
                                total, decay, lr, eps = 0.0, b, 1.0, 0.0
                                if case == "sum":
                                    power = base_power - 1
                                    grad = 1.0 + 2.0**-power
                                    total, decay, lr, eps = (
                                        2.0 ** (-2 * power - 1),
                                        0.0,
                                        0.03,
                                        1e-6,
                                    )
                                    param = 0.5 if profile else 1.0
                                kwargs = {
                                    "lr": torch.tensor(lr)
                                    if "tensor_lr" in name
                                    else lr,
                                    "lr_decay": 0.0,
                                    "weight_decay": decay,
                                    "eps": eps,
                                    "maximize": False,
                                }
                                return [
                                    [torch.full((size,), param, dtype=dtype)],
                                    [torch.full((size,), grad, dtype=dtype)],
                                    [torch.full((size,), total, dtype=dtype)],
                                    [torch.tensor(1.0)],
                                ], kwargs
                            momentum, decay, lr, buffer = (
                                0.0,
                                b,
                                2.0 ** (2 * power),
                                [],
                            )
                            if case == "momentum":
                                decay, momentum = 0.0, b
                                buffer = [torch.full((size,), a, dtype=dtype)]
                            if case == "update":
                                param, grad, decay, lr = 1.0, a, 0.0, b
                            kwargs = {
                                "weight_decay": decay,
                                "momentum": momentum,
                                "lr": torch.tensor(lr, dtype=dtype)
                                if "tensor_lr" in name
                                else lr,
                                "dampening": 0.0,
                                "nesterov": False,
                                "maximize": False,
                                "is_first_step": False,
                            }
                            return [
                                [torch.full((size,), param, dtype=dtype)],
                                [torch.full((size,), grad, dtype=dtype)],
                                buffer,
                            ], kwargs

                        actual_args, actual_kwargs = inputs()
                        reference_args, reference_kwargs = inputs()
                        expected = target(*reference_args, **reference_kwargs)
                        actual = compiled(*actual_args, **actual_kwargs)
                        equal(actual, expected)
                        equal(
                            (actual_args, actual_kwargs),
                            (reference_args, reference_kwargs),
                        )
                        index = 2 if case == "sum" else 0
                        for value, reference in zip(
                            actual[index], expected[index]
                        ):
                            torch.testing.assert_close(
                                value, reference, rtol=0, atol=0
                            )
                        assert len(compiler._imported_graphs) == 1
                        calls += 1
                    kernels += 1
                    print(
                        f"FUNCTIONAL_FUSED_FMA_CASE_PASS {name} {dtype} {case} {size=} calls=2",
                        flush=True,
                    )
    assert kernels == 40 and calls == 80
    print(
        f"FUNCTIONAL_FUSED_OPTIMIZER_FMA_PASS kernels={kernels} calls={calls}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--fma-only", action="store_true")
    args = parser.parse_args()
    if args.fma_only:
        check_fma()
    else:
        check(args.smoke)
        if not args.smoke:
            check_fma()
