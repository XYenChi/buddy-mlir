# RUN: %PYTHON %s
"""Check additional curated backward fixtures through real graph and JIT paths."""

from types import SimpleNamespace
from unittest.mock import patch

import aten_coverage_runner as runner
import backward_coverage_profiles as profiles_module
import torch
from backward_coverage_profiles import (
    VERIFIED_BACKWARD_OVERLOADS,
    _functional_inputs,
    _template_tanh_backward_grad_input,
    verified_backward_templates,
)
from coverage_reporting import apply_comparison_policy


def check_factories():
    missing_runtime = SimpleNamespace(
        ops=SimpleNamespace(aten=SimpleNamespace())
    )
    with patch.object(profiles_module, "torch", missing_runtime):
        profiles = verified_backward_templates()
        assert set(profiles) == VERIFIED_BACKWARD_OVERLOADS
        try:
            profiles["silu_backward.default"]()
        except AttributeError:
            pass
        else:
            raise AssertionError(
                "missing schema must be resolved lazily per case"
            )
    factory = _functional_inputs(
        "tanh_backward.grad_input", _template_tanh_backward_grad_input
    )
    args, kwargs = factory()
    assert len(args) == 2 and args[1].shape == (2, 2)
    assert (
        not kwargs
    )  # Read-only output input was retained; only grad_input removed.
    torch.testing.assert_close(
        args[1], torch.tanh(torch.tensor([[-1.0, 0.5], [2.0, -0.3]]))
    )


def _call_operator(target):
    def function(*inputs, **keywords):
        return target(*inputs, **keywords)

    return function


def check_graph_and_jit():
    apply_comparison_policy("strict")
    templates = verified_backward_templates()
    assert set(templates) == VERIFIED_BACKWARD_OVERLOADS
    count = 0
    for name, factory in templates.items():
        packet, overload = name.split(".", 1)
        target = getattr(getattr(torch.ops.aten, packet), overload)
        args, kwargs = factory()
        expected = target(
            *runner.clone_inputs(args), **runner.clone_inputs(kwargs)
        )
        valid, reason, expected_items = runner._flatten_outputs(expected)
        assert valid, reason
        assert expected_items and all(
            isinstance(value, torch.Tensor) and value.numel() > 0
            for _, value in expected_items
        )
        compiler = runner._reset_dynamo_and_compiler()

        graphs = compiler.importer(_call_operator(target), *args, **kwargs)
        assert len(graphs) == 1
        for graph in graphs:
            graph.lower_to_top_level_ir()
        result = runner._run_numeric_check(
            name,
            target,
            target._schema,
            args,
            kwargs,
            target,
            args,
            kwargs,
            runner._reset_dynamo_and_compiler(),
            metadata_only=False,
        )
        assert result.status == "pass", (name, result.reason)
        assert result.evidence_kind == "jit_reference_value_comparison", result
        count += 1
        print(f"BACKWARD_STRICT_JIT_PASS {name}", flush=True)
    print(f"BACKWARD_CURATED_JIT_PASS cases={count}")


if __name__ == "__main__":
    check_factories()
    check_graph_and_jit()
