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
# AMP non-finite check/unscale and scale update lowerings.
#
# RUN: %PYTHON %s

import torch
from Inputs.aten_test_utils import (
    check_native,
)


def test_amp():
    # AMP non-finite check & unscale + scale update
    def amp_unscale(t0, t1, found_inf, inv_scale):
        torch.ops.aten._amp_foreach_non_finite_check_and_unscale_(
            [t0, t1], found_inf, inv_scale
        )
        return t0 + t1, found_inf

    check_native(
        amp_unscale,
        torch.tensor([2.0, 4.0]),
        torch.tensor([6.0, -8.0]),
        torch.tensor([0.0]),
        torch.tensor([0.5]),
    )
    check_native(
        amp_unscale,
        torch.tensor([2.0, float("inf")]),
        torch.tensor([6.0, -8.0]),
        torch.tensor([0.0]),
        torch.tensor([0.5]),
    )

    def amp_scale(scale, tracker, found_inf):
        return torch.ops.aten._amp_update_scale_(
            scale, tracker, found_inf, 2.0, 0.5, 2
        )

    check_native(
        amp_scale,
        torch.tensor([4.0]),
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([0.0]),
    )
    check_native(
        amp_scale,
        torch.tensor([4.0]),
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([1.0]),
    )


if __name__ == "__main__":
    test_amp()
    print("PASS: test_amp_decompositions")
