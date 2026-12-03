# RUN: %PYTHON %s | FileCheck %s
# CHECK: BESSEL_AIRY_NATIVE_PASS kernels=30 calls=60

"""Exercise exact ATen Bessel/Airy schemas over their domain boundaries."""

import torch
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend

_NAMES = (
    ("special_bessel_j0", "SpecialBesselJ0Op"),
    ("special_bessel_j1", "SpecialBesselJ1Op"),
    ("special_bessel_y0", "SpecialBesselY0Op"),
    ("special_bessel_y1", "SpecialBesselY1Op"),
    ("special_airy_ai", "SpecialAiryAiOp"),
)
_VALUES = (
    [
        -100.0,
        -32.0,
        -8.0,
        -5.001,
        -5.0,
        -2.091,
        -2.09,
        -1.5,
        -1e-9,
        -0.0,
        0.0,
        1e-9,
        0.25,
        2.089,
        2.09,
        2.091,
        4.999,
        5.0,
        5.001,
        8.0,
        25.0,
        float("-inf"),
        float("inf"),
        float("nan"),
    ],
    [
        -300.0,
        -75.0,
        -11.0,
        -6.0,
        -3.0,
        -2.089,
        -1.0,
        -0.5,
        -1e-6,
        0.0,
        1e-6,
        0.5,
        1.75,
        2.25,
        3.75,
        4.25,
        5.125,
        7.0,
        9.0,
        32.0,
        45.0,
        103.892,
        105.0,
        1000.0,
    ],
)


def _compile(function):
    torch._dynamo.reset()
    compiler = DynamoCompiler()
    return torch.compile(
        function, backend=TorchCompileBackend(compiler), fullgraph=True
    ), compiler


def _native_op(compiler, class_name):
    assert len(compiler.imported_graphs) == 1
    names = {type(op).__name__ for op in compiler.imported_graphs[0].body}
    assert class_name in names, (class_name, names)


def _out_call(packet):
    def original(source, destination):
        return packet.out(source, out=destination)

    return original


def _assert_float(actual, expected):
    torch.testing.assert_close(
        actual, expected, rtol=1e-4, atol=1e-5, equal_nan=True
    )
    zero = (actual == 0) & (expected == 0)
    torch.testing.assert_close(
        torch.signbit(actual[zero]), torch.signbit(expected[zero])
    )


def main():
    kernels = 0
    for name, class_name in _NAMES:
        packet = getattr(torch.ops.aten, name)
        for dtype in (torch.float32, torch.float64):
            original = packet.default
            compiled, compiler = _compile(
                lambda source, original=original: original(source)
            )
            for values in _VALUES:
                source = torch.tensor(values, dtype=dtype).reshape(4, 6)
                _assert_float(compiled(source), original(source))
            _native_op(compiler, class_name)
            kernels += 1

            for transpose in (False, True):
                reference = _out_call(packet)
                compiled, compiler = _compile(reference)
                for values in _VALUES:
                    source = torch.tensor(values, dtype=dtype)
                    source = (
                        source.reshape(6, 4).t()
                        if transpose
                        else source.reshape(4, 6)
                    )
                    actual = torch.full(source.shape, -123, dtype=source.dtype)
                    expected = torch.full_like(actual, -123)
                    assert reference(source, expected) is expected
                    assert compiled(source, actual) is actual
                    assert actual.stride() == expected.stride()
                    _assert_float(actual, expected)
                _native_op(compiler, class_name)
                kernels += 1
        print("BESSEL_AIRY_CASE_PASS", name, flush=True)
    print(
        f"BESSEL_AIRY_NATIVE_PASS kernels={kernels} calls={2 * kernels}",
        flush=True,
    )


if __name__ == "__main__":
    main()
