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
# Fake quantization lowerings, including fused moving average observers.
#
# RUN: %PYTHON %s

import torch
from Inputs.aten_test_utils import (
    check_native,
)


def test_fake_quant():
    # Fake quantization (per-tensor, per-channel, learnable, fused moving avg)
    fq_x = torch.tensor([[-1.2, -0.35, 0.0, 0.45], [0.8, 1.7, -2.5, 0.15]])
    check_native(
        lambda x: torch.fake_quantize_per_tensor_affine(x, 0.25, 2, -4, 7),
        fq_x,
    )
    check_native(
        lambda dy, x: (
            torch.ops.aten.fake_quantize_per_tensor_affine_cachemask_backward(
                dy,
                torch.ops.aten._fake_quantize_per_tensor_affine_cachemask_tensor_qparams(
                    x,
                    torch.tensor([0.25]),
                    torch.tensor([2], dtype=torch.int32),
                    torch.tensor([1], dtype=torch.int64),
                    -4,
                    7,
                )[1],
            )
        ),
        torch.ones_like(fq_x),
        fq_x,
    )

    ch_scales = torch.tensor([0.2, 0.5])
    ch_zp = torch.tensor([0, 1], dtype=torch.int32)
    check_native(
        lambda x, s, z: torch.fake_quantize_per_channel_affine(
            x, s, z, 0, -8, 7
        ),
        fq_x,
        ch_scales,
        ch_zp,
    )

    check_native(
        lambda x, s, z: (
            torch.ops.aten._fake_quantize_learnable_per_tensor_affine(
                x, s, z, -8, 7, 1.0
            )
        ),
        fq_x,
        torch.tensor([0.25]),
        torch.tensor([1.0]),
    )
    check_native(
        lambda dy, x, s, z: (
            torch.ops.aten._fake_quantize_learnable_per_channel_affine_backward(
                dy, x, s, z, 0, -8, 7, 0.5
            )
        ),
        torch.full_like(fq_x, 0.3),
        fq_x,
        torch.tensor([0.25, 0.4]),
        torch.tensor([0.0, 1.0]),
    )

    check_native(
        lambda x, obs, fq, rmin, rmax, sc, zp: (
            torch.fused_moving_avg_obs_fake_quant(
                x,
                obs,
                fq,
                rmin,
                rmax,
                sc,
                zp,
                0.1,
                0,
                255,
                0,
                False,
                False,
            )
        ),
        fq_x,
        torch.tensor([1], dtype=torch.int64),
        torch.tensor([1], dtype=torch.int64),
        torch.tensor([-0.5]),
        torch.tensor([1.0]),
        torch.tensor([0.1]),
        torch.tensor([0], dtype=torch.int32),
    )
    print("amp_fake_quant: OK")


if __name__ == "__main__":
    test_fake_quant()
    print("PASS: test_fake_quant_decompositions")
