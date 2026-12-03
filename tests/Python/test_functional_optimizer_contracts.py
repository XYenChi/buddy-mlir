# RUN: %PYTHON %s | FileCheck %s
# CHECK: FUNCTIONAL_OPTIMIZER_VALIDATION_PASS empty=3 unsupported_empty=1 rejected=5
# CHECK: FUNCTIONAL_OPTIMIZER_KEYWORD_PASS kernels=4 calls=8
# CHECK: SGD_TENSOR_LR_CAST_PASS kernels=1 calls=2
# CHECK: FUNCTIONAL_OPTIMIZER_TENSOR_LR_PASS kernels=64 calls=128
"""Real original optimizer schemas: validation, named args and double conversion."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from buddy.compiler.ops import tosa
from buddy.compiler.optimizer_decompositions import fused_adagrad, fused_sgd
from test_functional_fused_optimizer import NAMES, equal, factory


def target(name):
    packet, overload = name.split(".")
    return getattr(getattr(torch.ops.aten, packet), overload)


def check_validation():
    empty = rejected = unsupported_empty = 0
    for name in NAMES:
        args, kwargs = factory(name, torch.float32)
        args = [[] for value in args]
        kwargs["found_inf"] = torch.tensor(0.0)
        expected = target(name)(*args, **kwargs)
        helper = fused_adagrad if "adagrad" in name else fused_sgd
        if name == "_fused_adagrad.tensor_lr":
            assert expected == ([], [], [])
            try:
                helper(*args, **kwargs)
            except NotImplementedError as error:
                assert "inconsistent CPU return structure" in str(error)
            else:
                raise AssertionError(
                    "ambiguous empty return structure accepted"
                )
            unsupported_empty += 1
        else:
            equal(helper(*args, **kwargs), expected)
            empty += 1
    for name in ["_fused_adagrad.tensor_lr", "_fused_sgd.tensor_lr"]:
        cases = ["empty_bad_lr", "complex_lr"] + (
            ["complex_step"] if "adagrad" in name else []
        )
        for case in cases:

            def inputs(name=name, case=case):
                args, kwargs = factory(name, torch.float32)
                if case == "empty_bad_lr":
                    args = [[] for value in args]
                    kwargs["lr"] = torch.tensor([0.03, 0.04])
                if case == "complex_lr":
                    kwargs["lr"] = torch.tensor(0.03 + 0.02j)
                if case == "complex_step":
                    args[3] = [
                        torch.tensor(3.0 + 1.0j),
                        torch.tensor(4.0 + 1.0j),
                    ]
                return args, kwargs

            for function in [
                target(name),
                fused_adagrad if "adagrad" in name else fused_sgd,
            ]:
                args, kwargs = inputs()
                try:
                    function(*args, **kwargs)
                except RuntimeError:
                    pass
                else:
                    raise AssertionError(
                        (name, case, "invalid original schema input accepted")
                    )
            rejected += 1
    assert empty == 3 and unsupported_empty == 1 and rejected == 5
    print(
        f"FUNCTIONAL_OPTIMIZER_VALIDATION_PASS empty={empty} unsupported_empty={unsupported_empty} rejected={rejected}",
        flush=True,
    )


def keyword_call(operator, name):
    def call(*args, **kwargs):
        values = {"self": args[0], "grads": args[1], **kwargs}
        if "adagrad" in name:
            values.update(state_sums=args[2], state_steps=args[3])
        else:
            values["momentum_buffer_list"] = args[2]
        return operator(**values)

    return call


def check_keywords():
    calls = 0
    for name in NAMES:
        call = keyword_call(target(name), name)
        torch._dynamo.reset()
        compiler = DynamoCompiler(primary_registry=tosa.ops_registry)
        compiled = torch.compile(
            call, backend=TorchCompileBackend(compiler), fullgraph=True
        )
        for profile in [0, 1]:

            def inputs(name=name, profile=profile):
                args, kwargs = factory(name, torch.float32)
                if profile:
                    for value in [*args[0], *args[1]]:
                        value.mul_(-0.75).add_(0.125)
                return args, kwargs

            actual_args, actual_kwargs = inputs()
            reference_args, reference_kwargs = inputs()
            expected = call(*reference_args, **reference_kwargs)
            actual = compiled(*actual_args, **actual_kwargs)
            equal(actual, expected)
            equal(
                (actual_args, actual_kwargs), (reference_args, reference_kwargs)
            )
            assert len(compiler._imported_graphs) == 1
            calls += 1
    assert calls == 8
    print("FUNCTIONAL_OPTIMIZER_KEYWORD_PASS kernels=4 calls=8", flush=True)


def check_integral_lr():
    def call(params, grads, lr):
        return torch.ops.aten._fused_sgd.tensor_lr(
            params,
            grads,
            [],
            weight_decay=0.0,
            momentum=0.0,
            lr=lr,
            dampening=0.0,
            nesterov=False,
            maximize=False,
            is_first_step=False,
        )

    torch._dynamo.reset()
    compiler = DynamoCompiler(primary_registry=tosa.ops_registry)
    compiled = torch.compile(
        call, backend=TorchCompileBackend(compiler), fullgraph=True
    )
    for power in [62, 61]:

        def inputs(power=power):
            return (
                [torch.tensor([2.0**22])],
                [torch.tensor([2.0 ** (22 - power)])],
                torch.tensor(
                    2**power + 2 ** (power - 24) + 1, dtype=torch.int64
                ),
            )

        actual_args, reference_args = inputs(), inputs()
        expected = call(*reference_args)
        actual = compiled(*actual_args)
        equal(actual, expected)
        torch.testing.assert_close(actual[0][0], expected[0][0], rtol=0, atol=0)
        assert expected[0][0].item() == 0.0
        assert len(compiler._imported_graphs) == 1
    print("SGD_TENSOR_LR_CAST_PASS kernels=1 calls=2", flush=True)


def check_tensor_lr_dtypes():
    kernels = calls = 0
    for name in ["_fused_adagrad.tensor_lr", "_fused_sgd.tensor_lr"]:
        for param_dtype in [
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        ]:
            for lr_dtype in [
                torch.float16,
                torch.bfloat16,
                torch.float32,
                torch.float64,
                torch.int32,
                torch.int64,
                torch.uint8,
                torch.bool,
            ]:

                def make(operator):
                    def invoke(*args, **kwargs):
                        return operator(*args, **kwargs)

                    return invoke

                call = make(target(name))
                torch._dynamo.reset()
                compiler = DynamoCompiler(primary_registry=tosa.ops_registry)
                compiled = torch.compile(
                    call, backend=TorchCompileBackend(compiler), fullgraph=True
                )
                for profile in [0, 1]:

                    def inputs(
                        name=name,
                        param_dtype=param_dtype,
                        lr_dtype=lr_dtype,
                        profile=profile,
                    ):
                        args, kwargs = factory(name, param_dtype)
                        if profile:
                            for value in [*args[0], *args[1]]:
                                value.mul_(-0.75).add_(0.125)
                        value = (
                            bool(profile)
                            if lr_dtype == torch.bool
                            else 200 + profile
                            if lr_dtype == torch.uint8
                            else 1 + profile
                            if lr_dtype in (torch.int32, torch.int64)
                            else 0.03 + 0.04 * profile
                        )
                        kwargs["lr"] = torch.tensor(value, dtype=lr_dtype)
                        return args, kwargs

                    actual_args, actual_kwargs = inputs()
                    reference_args, reference_kwargs = inputs()
                    expected = call(*reference_args, **reference_kwargs)
                    actual = compiled(*actual_args, **actual_kwargs)
                    equal(actual, expected)
                    equal(
                        (actual_args, actual_kwargs),
                        (reference_args, reference_kwargs),
                    )
                    for output_list, input_list in zip(actual, actual_args):
                        for value, operand in zip(output_list, input_list):
                            if value.numel():
                                assert not torch._C._is_alias_of(value, operand)
                    assert len(compiler._imported_graphs) == 1
                    calls += 1
                kernels += 1
                print(
                    f"FUNCTIONAL_OPTIMIZER_LR_CASE_PASS {name} params={param_dtype} lr={lr_dtype} calls=2",
                    flush=True,
                )
    assert kernels == 64 and calls == 128
    print(
        f"FUNCTIONAL_OPTIMIZER_TENSOR_LR_PASS kernels={kernels} calls={calls}",
        flush=True,
    )


if __name__ == "__main__":
    check_validation()
    check_keywords()
    check_integral_lr()
    check_tensor_lr_dtypes()
