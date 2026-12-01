# RUN: %PYTHON %s
"""Numerical regressions for indexed views and fold, using real JIT outputs."""

import json
import sys

import torch
import torch._inductor.lowering  # Make decomposition dependencies explicit.
from buddy.compiler.frontend import DynamoCompiler
from buddy.compiler.ops import tosa
from torch._inductor.decomposition import decompositions


def compile_function(function, examples, decompose):
    torch._dynamo.reset()
    compiler = DynamoCompiler(
        primary_registry=tosa.ops_registry,
        aot_autograd_decomposition=dict(decompositions) if decompose else {},
    )
    captured = []
    original = compiler._compile_fx

    def capture(gm, inputs):
        captured[:] = inputs
        return original(gm, inputs)

    compiler._compile_fx = capture
    graphs = compiler.importer(function, *examples)
    assert len(graphs) == 1 and len(captured) >= len(examples)
    order = []
    for value in captured:
        matches = [
            i
            for i, example in enumerate(examples)
            if value.data_ptr() == example.data_ptr()
            and value.shape == example.shape
        ]
        assert len(matches) <= 1, "ambiguous importer input order"
        order.append(matches[0] if matches else None)
    execute = compiler.dynamo_run()

    def run(*values):
        outputs = execute(
            *(
                values[i] if i is not None else captured[k]
                for k, i in enumerate(order)
            )
        )
        assert len(outputs) == 1
        return outputs[0]

    return run


def check(name, function, inputs, decompose):
    execute = compile_function(function, inputs, decompose)
    for iteration in range(2):
        values = [value * (iteration + 1.25) - 0.375 for value in inputs]
        # Keep the sample positions fixed while changing both the image and
        # the grid on the second invocation, without recompilation.
        if name.startswith("grid"):
            values[1] = inputs[1] + iteration * 0.125
        snapshots = [value.clone() for value in values]
        expected = function(*values)
        actual = execute(*values)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        for value, snapshot in zip(values, snapshots):
            torch.testing.assert_close(value, snapshot, rtol=0, atol=0)
    print(json.dumps({"case": name, "status": "pass", "calls": 2}), flush=True)


def col_values(output, kernel, dilation, padding, stride, batch):
    h = (
        output[0] + 2 * padding[0] - dilation[0] * (kernel[0] - 1) - 1
    ) // stride[0] + 1
    w = (
        output[1] + 2 * padding[1] - dilation[1] * (kernel[1] - 1) - 1
    ) // stride[1] + 1
    shape = ([batch] if batch else []) + [2 * kernel[0] * kernel[1], h * w]
    count = 1
    for size in shape:
        count *= size
    return torch.arange(count, dtype=torch.float32).reshape(shape) / 17


def cases():
    # Both FP element sizes, rank-zero complex outputs, and a strided input.
    for dtype in (torch.float32, torch.float64):
        for scalar in (False, True):
            shape = (2,) if scalar else (2, 3, 2)
            value = torch.arange(2 if scalar else 12, dtype=dtype).reshape(
                shape
            )
            if not scalar:
                value = value.transpose(0, 1)
            yield (
                f"complex-{dtype}-{scalar}",
                torch.view_as_complex,
                [value],
                True,
            )

    # Half-way pixels distinguish ties-to-even from floor(x + 0.5).
    image = torch.arange(1.0, 13.0).reshape(1, 1, 3, 4)
    grid = torch.tensor(
        [
            [
                [[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]],
                [[-1.5, 0.5], [-0.5, 0.0], [0.5, 0.0]],
            ]
        ]
    )
    for decompose in (False, True):
        for nearest in (False, True):

            def sample(x, g, mode=int(nearest)):
                return torch.ops.aten.grid_sampler_2d.default(
                    x, g, mode, 0, False
                )

            yield (
                f"grid-{decompose}-{nearest}",
                sample,
                [image, grid],
                decompose,
            )

    # Batched overlap with padding, and unbatched dilation/unequal strides.
    for decompose in (False, True):
        for batch in (2, 0):
            output, kernel, dilation, padding, stride = (
                ([4, 5], [2, 2], [1, 1], [1, 1], [1, 1])
                if batch
                else ([6, 7], [2, 3], [2, 2], [1, 2], [2, 1])
            )

            def fold(
                x,
                output=output,
                kernel=kernel,
                dilation=dilation,
                padding=padding,
                stride=stride,
            ):
                return torch.ops.aten.col2im.default(
                    x, output, kernel, dilation, padding, stride
                )

            yield (
                f"col2im-{decompose}-{batch}",
                fold,
                [col_values(output, kernel, dilation, padding, stride, batch)],
                decompose,
            )

    # Adjacent and separated advanced dimensions use different axis ordering.
    for separated in (False, True):
        base = torch.zeros(2, 3, 4)
        i = torch.tensor([0, -1])
        j = torch.tensor([0, -1])
        if separated:
            indices = [i, None, j]
            values = torch.arange(6.0).reshape(2, 3)
        else:
            indices = [None, i, j]
            values = torch.arange(4.0).reshape(2, 2)

        def update(x, values, indices=indices):
            return torch.ops.aten.index_put.default(x, indices, values, True)

        yield (f"index-put-{separated}", update, [base, values], False)


def main():
    selected = sys.argv[1:]
    errors = []
    for name, function, inputs, decompose in cases():
        if selected and name not in selected:
            continue
        try:
            check(name, function, inputs, decompose)
        except Exception as error:
            errors.append(name)
            print(
                json.dumps(
                    {"case": name, "status": "fail", "error": str(error)}
                ),
                flush=True,
            )
    assert not errors, errors


if __name__ == "__main__":
    main()
