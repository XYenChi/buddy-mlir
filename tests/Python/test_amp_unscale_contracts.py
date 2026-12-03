# RUN: %PYTHON %s | FileCheck %s
# CHECK: AMP_UNSCALE_GRAPH_CONTRACT_PASS cases=8
# CHECK: AMP_UNSCALE_LAYOUT_METADATA_PASS cases=7
# CHECK: AMP_UNSCALE_NATIVE_PASS targets=2 dtypes=4 kernels=96 calls=192
# CHECK: AMP_UNSCALE_LAYOUT_PASS kernels=32 calls=64
"""Original CPU AMP operations, dynamic values, list mutation and aliases."""

import torch
from buddy.compiler.amp_decompositions import (
    _amp_unscale,
    amp_decompositions,
    amp_output_strides,
    prepare_amp_graph,
    restore_amp_output_strides,
)
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from buddy.compiler.ops import tosa

PACKET = torch.ops.aten._amp_foreach_non_finite_check_and_unscale
OPS = {
    "functional": PACKET.default,
    "inplace": torch.ops.aten._amp_foreach_non_finite_check_and_unscale_.default,
}


def factory(dtype, case, profile):
    first = torch.tensor([0.4, -0.2, 0.9], dtype=dtype)
    second = torch.tensor([[1.0, -2.0], [0.5, 0.25]], dtype=dtype)
    if case == "strided":
        base = torch.full((6,), -13.0, dtype=dtype)
        base[::2].copy_(first)
        first = base[::2]
    grads = [first, second]
    found = torch.tensor(0.0, dtype=torch.float32)
    scale = torch.tensor(0.37, dtype=torch.float32)
    if profile:
        grads = [x * (-0.75) + 0.125 for x in grads]
    if case == "nonfinite":
        grads[0][1] = float("nan")
        grads[1][0, 1] = float("inf")
    if case == "one":
        scale.fill_(1.0)
    if case == "nan_scale":
        scale.fill_(float("nan"))
    if case == "inf_scale":
        scale.fill_(float("inf"))
    if case == "existing_flag":
        found.fill_(7.0)
    if case == "nan_flag":
        found.fill_(float("nan"))
    if case == "signed_zero":
        grads = [torch.tensor([0.0, -0.0, 0.125, -0.125], dtype=dtype)]
    if case == "empty_list":
        grads = []
    if case == "empty_tensor":
        grads = [torch.empty((0, 2), dtype=dtype)]
    if case == "repeated":
        grads = [grads[0], grads[0]]
    outs = [torch.full_like(x, -17) for x in grads]
    return grads, found, scale, outs


def equal(actual, expected):
    if expected is None:
        assert actual is None
        return
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor)
        torch.testing.assert_close(
            actual, expected, rtol=0, atol=0, equal_nan=True
        )
        assert actual.stride() == expected.stride()
        zeros = expected == 0
        assert torch.equal(
            torch.signbit(actual[zeros]), torch.signbit(expected[zeros])
        )
    elif isinstance(expected, (list, tuple)):
        assert type(actual) is type(expected) and len(actual) == len(
            expected
        ), (type(actual), type(expected))
        for a, b in zip(actual, expected):
            equal(a, b)
    else:
        assert actual == expected


def call_op(operator, variant):
    if variant == "out":

        def call(grads, found, scale, outs):
            return operator(grads, found, scale, out=outs)
    else:

        def call(grads, found, scale):
            return operator(grads, found, scale)

    return call


def make_graph(target=PACKET.default, gradients=None, scalars=None):
    gradients = gradients or [torch.ones(3), torch.ones(2, 2)]
    scalars = scalars or (torch.tensor(0.0), torch.tensor(0.37))
    graph = torch.fx.Graph()
    inputs = []
    for index, value in enumerate([*gradients, *scalars]):
        node = graph.placeholder(f"arg{index}")
        node.meta["example_value"] = value
        inputs.append(node)
    result = graph.call_function(target, (inputs[:-2], *inputs[-2:]))
    graph.output((result,))
    return torch.fx.GraphModule({}, graph)


def check_graph_contracts():
    original = make_graph()
    original_code = original.code
    defaults = amp_decompositions()
    prepared = prepare_amp_graph(original, defaults)
    assert prepared is not original and original.code == original_code
    assert any(n.target is _amp_unscale for n in prepared.graph.nodes)
    assert any(n.target is PACKET.default for n in original.graph.nodes)
    calls = 1

    def custom(*args, **kwargs):
        return None

    for overridden in OPS.values():
        overrides = amp_decompositions({overridden: custom})
        graph = make_graph(overridden)
        assert prepare_amp_graph(graph, overrides) is graph
        calls += 1
    inplace = make_graph(OPS["inplace"])
    assert (
        prepare_amp_graph(inplace, amp_decompositions({PACKET.default: custom}))
        is inplace
    )
    calls += 1
    base = torch.ones(5)
    shared = torch.tensor(0.5)
    contracts = [
        ([torch.ones(3)], (shared, shared)),
        ([base[:3]], (base[0], torch.tensor(0.5))),
        ([base[:3], base[1:4]], None),
        ([base[:1].expand(3)], None),
    ]
    for gradients, scalars in contracts:
        graph = make_graph(OPS["inplace"], gradients, scalars)
        try:
            prepare_amp_graph(graph, defaults)
        except NotImplementedError:
            calls += 1
        else:
            raise AssertionError(
                "unverified overlapping AMP buffers were accepted"
            )
    assert calls == 8
    print("AMP_UNSCALE_GRAPH_CONTRACT_PASS cases=8", flush=True)


def check_native():
    kernels = calls = 0
    cases = [
        "finite",
        "nonfinite",
        "one",
        "nan_scale",
        "inf_scale",
        "existing_flag",
        "nan_flag",
        "signed_zero",
        "empty_list",
        "empty_tensor",
        "strided",
        "repeated",
    ]
    for dtype in [torch.float16, torch.bfloat16, torch.float32, torch.float64]:
        for case in cases:
            for variant, operator in OPS.items():
                torch._dynamo.reset()
                compiler = DynamoCompiler(primary_registry=tosa.ops_registry)
                compiled = torch.compile(
                    call_op(operator, variant),
                    backend=TorchCompileBackend(compiler),
                    fullgraph=True,
                )
                for profile in (0, 1):
                    actual_args = factory(dtype, case, profile)
                    reference_args = factory(dtype, case, profile)
                    expected = operator(*reference_args[:3])
                    actual = compiled(*actual_args[:3])
                    equal(actual, expected)
                    equal(actual_args, reference_args)
                    assert len(compiler._imported_graphs) == 1
                    if variant == "functional":
                        for value, operand in zip(actual[0], actual_args[0]):
                            if value.numel():
                                assert not torch._C._is_alias_of(value, operand)
                        assert not torch._C._is_alias_of(
                            actual[1], actual_args[1]
                        )
                        if case == "repeated":
                            assert not torch._C._is_alias_of(
                                actual[0][0], actual[0][1]
                            )
                    calls += 1
                kernels += 1
                print(
                    f"AMP_UNSCALE_CASE_PASS {dtype} {case} {variant} calls=2",
                    flush=True,
                )
    assert kernels == 96 and calls == 192
    print(
        f"AMP_UNSCALE_NATIVE_PASS targets=2 dtypes=4 kernels={kernels} calls={calls}",
        flush=True,
    )


def check_layout_metadata():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        values = [
            torch.empty(2, 3),
            torch.empty(2, 3).t(),
            torch.empty(2, 3, 4).permute(2, 0, 1),
            torch.empty(2, 3, 4, 5).contiguous(
                memory_format=torch.channels_last
            ),
            torch.empty(2, 3, 2, 4, 5).contiguous(
                memory_format=torch.channels_last_3d
            ),
            torch.empty(6)[::2],
        ]
    graph = torch.fx.Graph()
    nodes = []
    for index, value in enumerate(values):
        node = graph.placeholder(f"arg{index}")
        node.meta["val"] = value
        nodes.append(node)
    graph.output((nodes[0], None, *nodes[1:]))
    module = torch.fx.GraphModule({}, graph)
    expected = [tuple(value.stride()) for value in values[:-1]] + [None]
    assert amp_output_strides(module) == expected
    source = torch.arange(6.0).reshape(3, 2)
    outputs = restore_amp_output_strides([source], [(1, 3)])
    assert outputs[0].stride() == (1, 3)
    assert torch.equal(outputs[0], source)
    assert not torch._C._is_alias_of(outputs[0], source)
    print("AMP_UNSCALE_LAYOUT_METADATA_PASS cases=7", flush=True)


def check_layouts():
    kernels = calls = 0
    for dtype in [torch.float16, torch.bfloat16, torch.float32, torch.float64]:
        for layout in [
            "transpose",
            "permute",
            "channels_last",
            "channels_last_3d",
        ]:
            for variant, operator in OPS.items():
                torch._dynamo.reset()
                compiler = DynamoCompiler(primary_registry=tosa.ops_registry)
                compiled = torch.compile(
                    call_op(operator, variant),
                    backend=TorchCompileBackend(compiler),
                    fullgraph=True,
                )
                for profile in [0, 1]:

                    def inputs(layout=layout, dtype=dtype, profile=profile):
                        shapes = {
                            "transpose": (2, 3),
                            "permute": (2, 3, 4),
                            "channels_last": (2, 3, 4, 5),
                            "channels_last_3d": (2, 3, 2, 4, 5),
                        }
                        shape = shapes[layout]
                        gradient = torch.arange(
                            torch.Size(shape).numel(), dtype=dtype
                        ).reshape(shape)
                        gradient = gradient * (-0.25 if profile else 0.125) + (
                            0.125 if profile else -0.25
                        )
                        if layout == "transpose":
                            gradient = gradient.t()
                        elif layout == "permute":
                            gradient = gradient.permute(2, 0, 1)
                        else:
                            gradient = gradient.contiguous(
                                memory_format=getattr(torch, layout)
                            )
                        return [gradient], torch.tensor(0.0), torch.tensor(0.37)

                    actual_args, reference_args = inputs(), inputs()
                    expected = operator(*reference_args)
                    actual = compiled(*actual_args)
                    equal(actual, expected)
                    equal(actual_args, reference_args)
                    if variant == "functional":
                        assert not torch._C._is_alias_of(
                            actual[0][0], actual_args[0][0]
                        )
                    assert len(compiler._imported_graphs) == 1
                    calls += 1
                kernels += 1
                print(
                    f"AMP_UNSCALE_LAYOUT_CASE_PASS {dtype} {layout} {variant} calls=2",
                    flush=True,
                )
    assert kernels == 32 and calls == 64
    print(
        f"AMP_UNSCALE_LAYOUT_PASS kernels={kernels} calls={calls}", flush=True
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--layout-only", action="store_true")
    args = parser.parse_args()
    if not args.layout_only:
        check_graph_contracts()
    check_layout_metadata()
    if not args.layout_only:
        check_native()
    check_layouts()
