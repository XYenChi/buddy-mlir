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
# aten._assert_async and quantile/nanquantile range assertions.
#
# RUN: %PYTHON %s

import torch
from Inputs.aten_test_utils import (
    check_native,
    compile_native,
)
from torch._subclasses.fake_tensor import DataDependentOutputException


def _compile_fn(fn):
    return compile_native(fn, use_inductor=False)


def test_assertions():
    # _assert_async.default and _assert_async.msg (pass + fail + post-mutation split)
    def assert_default_fn(x):
        torch._assert_async(x > 0)
        return x + 1.0

    compiled, compiler = _compile_fn(assert_default_fn)
    out = compiled(torch.tensor(2.0))
    assert len(compiler.imported_graphs) >= 1
    torch.testing.assert_close(out, torch.tensor(3.0))
    try:
        compiled(torch.tensor(-1.0))
        raise AssertionError("expected RuntimeError from _assert_async.default")
    except RuntimeError as exc:
        assert "nonzero" in str(exc)

    def assert_after_mutation(buf, cond):
        buf.add_(5.0)
        torch.ops.aten._assert_async.msg(cond, "custom guard tripped")
        return buf * 2.0

    compiled_mut, _ = _compile_fn(assert_after_mutation)
    b_ok = torch.tensor([1.0, 2.0])
    res_ok = compiled_mut(b_ok, torch.tensor(True))
    torch.testing.assert_close(b_ok, torch.tensor([6.0, 7.0]))
    torch.testing.assert_close(res_ok, torch.tensor([12.0, 14.0]))

    b_fail = torch.tensor([1.0, 2.0])
    try:
        compiled_mut(b_fail, torch.tensor(False))
        raise AssertionError("expected RuntimeError after mutation")
    except RuntimeError as exc:
        assert "custom guard tripped" in str(exc)
    # Preceding mutation must have committed before the assertion tripped.
    torch.testing.assert_close(b_fail, torch.tensor([6.0, 7.0]))

    # quantile / nanquantile range guard
    x_q = torch.tensor([1.0, 2.0, 4.0, 8.0])
    try:
        check_native(
            lambda t, q: torch.quantile(t, q), x_q, torch.tensor([0.25, 0.75])
        )
        check_native(
            lambda t, q: torch.nanquantile(t, q),
            torch.tensor([1.0, float("nan"), 5.0]),
            torch.tensor([0.0, 0.5, 1.0]),
        )
        compiled_q, _ = _compile_fn(lambda t, q: torch.quantile(t, q))
        try:
            compiled_q(x_q, torch.tensor([0.5, 1.2]))
            raise AssertionError("expected quantile range RuntimeError")
        except RuntimeError as exc:
            assert "quantile() q values must be in the range [0, 1]" in str(exc)
    except (DataDependentOutputException, torch._dynamo.exc.Unsupported):
        # PyTorch 2.11-2.14 lower quantile through aten.equal.default, which has
        # no fake-tensor kernel, so Dynamo cannot trace it in fullgraph mode.
        print("SKIP quantile guards: aten.equal has no fake-tensor kernel")


if __name__ == "__main__":
    test_assertions()
    print("PASS: test_runtime_assertions")
