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
# int16, uint16, uint32 and complex32 support at the native ABI.
#
# RUN: %PYTHON %s

import warnings

import torch
from Inputs.aten_test_utils import (
    compile_native_callable,
)


def _check_extended_dtypes():
    def run_casts(x_f32, x_i16, x_u16, x_u32):
        to_i16 = x_f32.to(torch.int16)
        to_u16 = x_f32.abs().to(torch.uint16)
        to_u32 = x_f32.abs().to(torch.uint32)
        from_i16 = x_i16.to(torch.float32)
        from_u16 = x_u16.to(torch.float32)
        from_u32 = x_u32.to(torch.float64)
        f16_bf16 = x_f32.to(torch.float16).to(torch.bfloat16).to(torch.float32)
        return to_i16, to_u16, to_u32, from_i16, from_u16, from_u32, f16_bf16

    xf = torch.tensor([-12.5, 0.0, 42.75, 1024.0], dtype=torch.float32)
    xi16 = torch.tensor([-300, 0, 512, 32767], dtype=torch.int16)
    xu16 = torch.tensor([0, 17, 4096, 65535], dtype=torch.uint16)
    xu32 = torch.tensor([0, 99, 70000, 1000000], dtype=torch.uint32)
    for g_item, r_item in zip(
        compile_native_callable(run_casts)(xf, xi16, xu16, xu32),
        run_casts(xf, xi16, xu16, xu32),
    ):
        assert g_item.dtype == r_item.dtype
        assert torch.equal(g_item, r_item)

    if hasattr(torch, "complex32"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            def run_chalf(xc, xr):
                ch1 = torch.ops.aten.chalf.default(xc)
                ch2 = torch.ops.aten.chalf.default(xr)
                back = ch1.to(torch.complex64)
                return ch1, ch2, back

            xc = torch.tensor([1.25 - 2.5j, -0.5 + 3.0j], dtype=torch.complex64)
            xr = torch.tensor([1.5, -2.25], dtype=torch.float32)
            g_ch1, g_ch2, g_back = compile_native_callable(run_chalf)(xc, xr)
            r_ch1, r_ch2, r_back = run_chalf(xc, xr)
            assert g_ch1.dtype == torch.complex32
            assert g_ch2.dtype == torch.complex32
            torch.testing.assert_close(
                g_ch1.to(torch.complex64), r_ch1.to(torch.complex64)
            )
            torch.testing.assert_close(
                g_ch2.to(torch.complex64), r_ch2.to(torch.complex64)
            )
            torch.testing.assert_close(g_back, r_back)


if __name__ == "__main__":
    _check_extended_dtypes()
    print("PASS: test_extended_dtypes")
