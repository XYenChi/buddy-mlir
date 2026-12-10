# ===----------------------------------------------------------------------=== #
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# ===----------------------------------------------------------------------=== #
#
# Helpers shared by the native ATen execution tests.
#
# ===----------------------------------------------------------------------=== #

import torch
import torch._dynamo as dynamo
from buddy.compiler.frontend import DynamoCompiler, TorchCompileBackend
from torch._inductor.decomposition import decompositions as inductor_decomp
from torch.fx.experimental.proxy_tensor import make_fx


def compile_native(fn, *, use_inductor=True, dynamic_outputs=False):
    """Compile fn through the Buddy backend with full-graph Dynamo capture."""
    dynamo.reset()
    kwargs = {}
    if dynamic_outputs:
        kwargs["capture_dynamic_output_shape_ops"] = True
    compiler = DynamoCompiler(
        aot_autograd_decomposition=inductor_decomp if use_inductor else None,
        **kwargs,
    )
    compiled = torch.compile(
        fn,
        backend=TorchCompileBackend(compiler),
        fullgraph=True,
        dynamic=False,
    )
    return compiled, compiler


def compile_native_fx(fn, *example_args):
    """Import a make_fx trace directly, bypassing TorchDynamo."""
    dynamo.reset()
    gm = make_fx(fn)(*example_args)
    compiler = DynamoCompiler(aot_autograd_decomposition=inductor_decomp)
    backend = TorchCompileBackend(compiler)
    return backend(gm, list(example_args)), compiler


def assert_match(actual, expected, dtype=None):
    """Compare an eager result with the native result that replaces it."""
    if isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for a, e in zip(actual, expected):
            assert_match(a, e, dtype=dtype)
        return
    if expected is None:
        assert actual is None
        return
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    dt = dtype or expected.dtype
    if dt in (torch.float16, torch.bfloat16):
        torch.testing.assert_close(
            actual, expected, rtol=2e-2, atol=2e-2, equal_nan=True
        )
    elif dt in (torch.int64, torch.uint8):
        assert torch.equal(actual, expected)
    else:
        torch.testing.assert_close(
            actual, expected, rtol=1e-5, atol=1e-5, equal_nan=True
        )


def assert_close_any(actual, expected, *, atol=1e-4, rtol=1e-4):
    """Compare eager results of any container shape, dtype and value."""
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor)
        assert actual.dtype == expected.dtype, (actual.dtype, expected.dtype)
        assert actual.shape == expected.shape, (actual.shape, expected.shape)
        if expected.is_floating_point() or expected.is_complex():
            torch.testing.assert_close(
                actual, expected, atol=atol, rtol=rtol, equal_nan=True
            )
        else:
            assert torch.equal(actual, expected), (actual, expected)
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)
        for a, e in zip(actual, expected):
            assert_close_any(a, e, atol=atol, rtol=rtol)
    else:
        assert actual == expected, (actual, expected)


def check_native(fn, *args, atol=1e-4, rtol=1e-4, require_graphs=True):
    """Compare the native graph against eager, including in-place updates."""
    eager_args = [a.clone() if isinstance(a, torch.Tensor) else a for a in args]
    comp_args = [a.clone() if isinstance(a, torch.Tensor) else a for a in args]
    expected = fn(*eager_args)
    compiled, compiler = compile_native(fn, use_inductor=False)
    actual = compiled(*comp_args)
    if require_graphs:
        assert len(compiler.imported_graphs) >= 1
    assert_close_any(actual, expected, atol=atol, rtol=rtol)
    for ea, ca in zip(eager_args, comp_args):
        if isinstance(ea, torch.Tensor):
            assert_close_any(ca, ea, atol=atol, rtol=rtol)


def has_cpu_kernel(overload):
    """Report whether the running torch build has a CPU kernel for an op.

    Releases between 2.11 and 2.16 register some ATen schemas without a CPU
    implementation, so `hasattr(torch.ops.aten, name)` alone is not enough to
    decide whether an overload can run eagerly.
    """
    packet_name, _, overload_name = overload.partition(".")
    packet = getattr(torch.ops.aten, packet_name, None)
    op = getattr(packet, overload_name, None) if packet is not None else None
    if op is None:
        return False
    try:
        return bool(
            torch._C._dispatch_has_computed_kernel_for_dispatch_key(
                op.name(), "CPU"
            )
        )
    except RuntimeError:
        return False


def require_cpu_kernels(*overloads, feature):
    """Skip this test file when the torch build lacks an expected kernel."""
    missing = sorted(o for o in overloads if not has_cpu_kernel(o))
    if missing:
        print(f"SKIP {feature}: no CPU kernel for {', '.join(missing)}")
        raise SystemExit(0)


def compile_native_callable(fn, *, use_inductor=True, dynamic_outputs=False):
    """Compile fn and return only the callable that replaces it."""
    return compile_native(
        fn, use_inductor=use_inductor, dynamic_outputs=dynamic_outputs
    )[0]


def assert_runtime_error(fn, *args):
    """Assert that fn(*args) raises a RuntimeError."""
    try:
        fn(*args)
    except RuntimeError:
        return
    raise AssertionError("Expected RuntimeError was not raised")
