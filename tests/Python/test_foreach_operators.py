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
# aten._foreach_addcmul and aten._foreach_addcdiv.Tensor lowerings plus
# single-element sequence outputs.
#
# RUN: %PYTHON %s

import torch
from Inputs.aten_test_utils import (
    compile_native_callable,
)


def _tensor_scalar_foreach_supported():
    """Report whether FakeTensors accept tensor scalars for foreach ops."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        t = torch.empty(3)
        s = torch.empty(1)
        try:
            torch.ops.aten._foreach_addcmul.Tensor([t], [t], [t], s)
        except RuntimeError:
            return False
    return True


def _check_foreach_and_sequences():
    # PyTorch < 2.15 has no fake-tensor kernel for tensor-scalar foreach ops.
    tensor_scalars = _tensor_scalar_foreach_supported()
    if tensor_scalars:
        for dtype, atol, rtol in (
            (torch.float32, 1e-6, 1e-5),
            (torch.float16, 1e-3, 1e-3),
            (torch.bfloat16, 1e-2, 1e-2),
        ):
            a0 = torch.tensor([1.0, -2.0, 3.5], dtype=dtype)
            a1 = torch.tensor([[0.5, 1.5], [-1.0, 2.0]], dtype=dtype)
            b0 = torch.tensor([0.25, 0.5, -1.0], dtype=dtype)
            b1 = torch.tensor([[2.0, -0.5], [1.5, 0.25]], dtype=dtype)
            c0 = torch.tensor([2.0, 4.0, 0.5], dtype=dtype)
            c1 = torch.tensor([[1.0, 2.0], [0.5, 4.0]], dtype=dtype)
            scalars = torch.tensor([0.5, -1.25], dtype=torch.float32)

            def run_foreach_cmul(x0, x1, y0, y1, z0, z1, sc):
                return torch.ops.aten._foreach_addcmul.Tensor(
                    [x0, x1], [y0, y1], [z0, z1], sc
                )

            def run_foreach_cdiv(x0, x1, y0, y1, z0, z1, sc):
                return torch.ops.aten._foreach_addcdiv.Tensor(
                    [x0, x1], [y0, y1], [z0, z1], sc
                )

            for fn in (run_foreach_cmul, run_foreach_cdiv):
                compiled = compile_native_callable(fn)
                ref = fn(a0, a1, b0, b1, c0, c1, scalars)
                got = compiled(a0, a1, b0, b1, c0, c1, scalars)
                for g_item, r_item in zip(got, ref):
                    torch.testing.assert_close(
                        g_item, r_item, atol=atol, rtol=rtol
                    )

    a0 = torch.tensor([1.0, -2.0, 3.5], dtype=torch.float32)
    b0 = torch.tensor([0.25, 0.5, -1.0], dtype=torch.float32)
    c0 = torch.tensor([2.0, 4.0, 0.5], dtype=torch.float32)
    sc1 = torch.tensor([0.75], dtype=torch.float32)

    if tensor_scalars:
        # Rewritten in-place tensor-scalar cmul/cdiv before AOTAutograd.
        def run_inplace_foreach(x, y, z, sc):
            x_cmul = x.clone()
            x_cdiv = x.clone()
            torch.ops.aten._foreach_addcmul_.Tensor([x_cmul], [y], [z], sc)
            torch.ops.aten._foreach_addcdiv_.Tensor([x_cdiv], [y], [z], sc)
            return x_cmul, x_cdiv

        compiled_inplace_foreach = compile_native_callable(run_inplace_foreach)
        ref_t = run_inplace_foreach(a0, b0, c0, sc1)
        got_t = compiled_inplace_foreach(a0, b0, c0, sc1)
        for g_item, r_item in zip(got_t, ref_t):
            torch.testing.assert_close(g_item, r_item)
    else:
        print("SKIP tensor-scalar foreach: no fake-tensor kernel in this torch")

    def run_scalar_foreach(x, y, z):
        return torch.ops.aten._foreach_addcdiv.Scalar([x], [y], [z], 0.5)[0]

    compiled_scalar_foreach = compile_native_callable(run_scalar_foreach)
    torch.testing.assert_close(
        compiled_scalar_foreach(a0, b0, c0), run_scalar_foreach(a0, b0, c0)
    )

    # Length-1 sequence outputs and aten.lift.out
    def run_len1_and_lift(x, u):
        sp = torch.ops.aten.split_with_sizes.default(x, [4])
        ub = torch.ops.aten.unbind.int(u, 0)
        out_buf = torch.empty_like(x)
        lifted = torch.ops.aten.lift.out(x, out=out_buf)
        return sp[0], ub[0], lifted

    x4 = torch.tensor([1.0, 2.0, 3.0, 4.0])
    u1 = torch.tensor([[5.0, 6.0, 7.0]])
    compiled_seq = compile_native_callable(run_len1_and_lift)
    for g_item, r_item in zip(compiled_seq(x4, u1), run_len1_and_lift(x4, u1)):
        torch.testing.assert_close(g_item, r_item)


if __name__ == "__main__":
    _check_foreach_and_sequences()
    print("PASS: test_foreach_operators")
