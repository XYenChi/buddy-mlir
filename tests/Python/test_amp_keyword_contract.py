# RUN: %PYTHON %s | FileCheck %s
# CHECK: AMP_UNSCALE_GRAPH_CONTRACT_PASS cases=8
# CHECK: AMP_UNSCALE_LAYOUT_METADATA_PASS cases=7
# CHECK: AMP_UNSCALE_KEYWORD_PASS kernels=24 calls=48
"""Original AMP schemas: positional, self=, mixed kwargs and dense layout."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from buddy.compiler.ops import tosa
from test_amp_unscale_contracts import (
    OPS,
    check_graph_contracts,
    check_layout_metadata,
    equal,
)


def call_operator(target, style):
    if style == "keyword":

        def call(gradients, found_inf, inv_scale):
            return target(
                self=gradients, found_inf=found_inf, inv_scale=inv_scale
            )
    elif style == "mixed":

        def call(gradients, found_inf, inv_scale):
            return target(gradients, inv_scale=inv_scale, found_inf=found_inf)
    else:

        def call(gradients, found_inf, inv_scale):
            return target(gradients, found_inf, inv_scale)

    return call


def inputs(dtype, profile):
    value = torch.arange(6, dtype=dtype).reshape(2, 3).t()
    value = value * (-0.25 if profile else 0.125) + (
        0.125 if profile else -0.25
    )
    if profile:
        value[1, 0] = float("nan")
        value[2, 1] = float("inf")
    assert value.stride() == (1, 3)
    return [value], torch.tensor(7.0 if profile else 0.0), torch.tensor(0.37)


def check_keywords():
    kernels = calls = 0
    for dtype in [torch.float16, torch.bfloat16, torch.float32, torch.float64]:
        for variant, target in OPS.items():
            for style in ["positional", "keyword", "mixed"]:
                call = call_operator(target, style)
                torch._dynamo.reset()
                compiler = DynamoCompiler(primary_registry=tosa.ops_registry)
                compiled = torch.compile(
                    call, backend=TorchCompileBackend(compiler), fullgraph=True
                )
                for profile in [0, 1]:
                    reference_args, actual_args = (
                        inputs(dtype, profile),
                        inputs(dtype, profile),
                    )
                    expected = call(*reference_args)
                    actual = compiled(*actual_args)
                    equal(actual, expected)
                    equal(actual_args, reference_args)
                    assert len(compiler._imported_graphs) == 1
                    if variant == "functional":
                        assert not torch._C._is_alias_of(
                            actual[0][0], actual_args[0][0]
                        )
                        assert actual[0][0].stride() == (1, 3)
                    assert actual_args[0][0].stride() == (1, 3)
                    calls += 1
                kernels += 1
                print(
                    f"AMP_KEYWORD_CASE_PASS {dtype} {variant} {style} calls=2",
                    flush=True,
                )
    assert kernels == 24 and calls == 48
    print(
        f"AMP_UNSCALE_KEYWORD_PASS kernels={kernels} calls={calls}", flush=True
    )


if __name__ == "__main__":
    check_graph_contracts()
    check_layout_metadata()
    check_keywords()
